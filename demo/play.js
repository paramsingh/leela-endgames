import { Chess } from "./vendor/chess.js";
import * as ort from "./vendor/ort.wasm.bundle.min.mjs";
import { Leela } from "./leela.mjs?v=4";

const $ = (id) => document.getElementById(id);
const ALPHAS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6];
const GLYPH = { k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F" };
const WGLYPH = { k: "\u2654", q: "\u2655", r: "\u2656", b: "\u2657", n: "\u2658", p: "\u2659" };
const CACHE = "doomer-leela-model";

const S = {
  leela: null, chess: new Chess(), startFen: null, you: "b", flipped: false, a: 8, rand: false,
  sel: null, thinking: false, evals: [], tb: new Map(), preset: "rook",
};

// ---------------- model loading ----------------
async function fetchWithProgress(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const reader = r.body.getReader();
  const chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); onBytes(value.length);
  }
  return new Blob(chunks);
}

async function loadModel() {
  const manifest = await (await fetch("live/manifest.json")).json();
  const total = manifest.total_bytes;
  let got = 0;
  const bar = (n) => {
    got += n;
    $("load-bar").style.width = Math.min(100, (100 * got) / total) + "%";
    $("load-text").textContent = `Downloading Leela's network: ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB (once; your browser keeps it)`;
  };
  let blobs = [];
  const cache = "caches" in self ? await caches.open(CACHE) : null;
  const key = `live/model-${manifest.sha256 || total}`;
  const hit = cache && (await cache.match(key));
  if (hit) {
    blobs = [await hit.blob()];
    bar(total);
  } else {
    for (const p of manifest.parts) blobs.push(await fetchWithProgress("live/" + p.file, bar));
    if (cache) {
      try {
        for (const k of await cache.keys()) await cache.delete(k);
        await cache.put(key, new Response(new Blob(blobs)));
      } catch { /* storage full or private mode: fine */ }
    }
  }
  const bytes = new Uint8Array(await new Blob(blobs).arrayBuffer());
  const dirs = new Float32Array(await (await fetch("live/dirs.bin")).arrayBuffer());
  $("load-text").textContent = "Starting Leela's network…";
  ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
  ort.env.wasm.numThreads = 1;
  return Leela.create(ort, bytes, manifest, dirs);
}

// ---------------- positions ----------------
let ROOK_FENS = [];
function randomQueenFen() {
  for (;;) {
    const sq = [...Array(64).keys()].sort(() => Math.random() - 0.5).slice(0, 3);
    const strong = Math.random() < 0.5 ? "w" : "b";
    const k1 = sq[0], k2 = sq[2];
    if (Math.abs((k1 % 8) - (k2 % 8)) <= 1 && Math.abs((k1 >> 3) - (k2 >> 3)) <= 1) continue;
    const cell = {};
    const up = (c) => (strong === "w" ? c.toUpperCase() : c);
    const down = (c) => (strong === "w" ? c : c.toUpperCase());
    cell[sq[0]] = up("k"); cell[sq[1]] = up("q"); cell[sq[2]] = down("k");
    const rows = [];
    for (let r = 7; r >= 0; r--) {
      let row = "", gap = 0;
      for (let f = 0; f < 8; f++) {
        const p = cell[r * 8 + f];
        if (p) { if (gap) row += gap; gap = 0; row += p; } else gap++;
      }
      rows.push(row + (gap || ""));
    }
    const place = rows.join("/");
    const weak = strong === "w" ? "b" : "w";
    try {
      // the defending king must not already be in check (it isn't its move)
      if (new Chess(`${place} ${weak} - - 0 1`, { skipValidation: true }).inCheck()) continue;
      const c = new Chess(`${place} ${strong} - - 0 1`);
      if (c.isGameOver()) continue;
      return c.fen();
    } catch { /* illegal, try again */ }
  }
}

// ---------------- rendering ----------------
function leelaColor() { return S.you === "w" ? "b" : "w"; }
function renderBoard() {
  const b = $("board");
  b.innerHTML = "";
  const board = S.chess.board();
  const hist = S.chess.history({ verbose: true });
  const last = hist[hist.length - 1];
  const targets = S.sel ? S.chess.moves({ square: S.sel, verbose: true }).map((m) => m.to) : [];
  const ranks = S.flipped ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
  const files = S.flipped ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
  for (const r of ranks) for (const f of files) {
    const name = "abcdefgh"[f] + (r + 1);
    const d = document.createElement("div");
    d.className = "sq " + ((r + f) % 2 ? "l" : "d");
    if (last && (last.from === name || last.to === name)) d.classList.add("hl");
    if (S.sel === name) d.classList.add("sel");
    const p = board[7 - r][f];
    if (p) {
      const s = document.createElement("span");
      s.className = "pc " + p.color;
      s.textContent = (p.color === "w" ? WGLYPH : GLYPH)[p.type] + "\uFE0E";
      d.appendChild(s);
    }
    if (targets.includes(name)) d.insertAdjacentHTML("beforeend", `<span class="dot${p ? " cap" : ""}"></span>`);
    if (f === files[7]) d.insertAdjacentHTML("beforeend", `<span class="coord r">${r + 1}</span>`);
    if (r === ranks[7]) d.insertAdjacentHTML("beforeend", `<span class="coord f">${"abcdefgh"[f]}</span>`);
    d.onclick = () => clickSquare(name);
    b.appendChild(d);
  }
  const lc = leelaColor();
  const label = (c) => (c === lc ? `Leela (${c === "w" ? "White" : "Black"})` : `You (${c === "w" ? "White" : "Black"})`);
  $("who-top").textContent = label(S.flipped ? "w" : "b");
  $("who-bottom").textContent = label(S.flipped ? "b" : "w");
}

function setBar(el, w, d, l) {
  const [a, b, c] = el.querySelectorAll("span");
  a.style.width = w * 100 + "%"; b.style.width = d * 100 + "%"; c.style.width = l * 100 + "%";
}
const pct = (x) => Math.round(x * 100) + "%";
function say(wdl, n) {
  const [w, d, l] = wdl;
  if (w >= 0.7) return ["Winning. Easy.", "I've got this.", "Comfortable."][n % 3];
  if (l >= 0.7) return ["It's over.", "I'm lost. Why even try.", "gg.", "Nothing I do matters.", "Doesn't matter what I play."][n % 5];
  if (d >= 0.5) return "It's a draw anyway.";
  if (l > w) return "This feels bad.";
  return "Hmm. Not so sure anymore.";
}
function mood(a) {
  if (a === 0) return "Normal Leela";
  if (a <= 1) return "A little shaken";
  if (a <= 3) return "Doomer: sure it's lost, shuffles";
  if (a <= 4) return "Rage-quit: gives material away";
  return "Off the charts (untested)";
}

function renderSide() {
  const ev = S.evals[S.evals.length - 1];
  if (ev) {
    const [w, d, l] = ev.wdl;
    setBar($("belief"), w, d, l);
    $("belief-legend").textContent = `win ${pct(w)} · draw ${pct(d)} · loss ${pct(l)} (when it last moved)`;
    const tops = ev.moves.slice(0, 3).map((m) => `${m.san} ${pct(m.p)}`).join(" · ");
    $("bubble").innerHTML = `<div class="say">Leela: "${say(ev.wdl, S.evals.length)}"</div><div class="tops">Liked: ${tops}</div>`;
  } else {
    setBar($("belief"), 0, 0, 0);
    $("belief-legend").textContent = "Leela hasn't moved yet.";
    $("bubble").innerHTML = S.leela ? `<div class="say muted">Your move.</div>` : "";
  }
  if (S.thinking) $("bubble").innerHTML = `<div class="say muted">Leela is thinking…</div>`;

  const ol = $("moves");
  ol.innerHTML = "";
  S.chess.history().forEach((m, i) => {
    const li = document.createElement("li");
    li.textContent = (i % 2 === 0 ? `${Math.floor(i / 2) + 1}. ` : "") + m;
    ol.appendChild(li);
  });
  ol.scrollTop = ol.scrollHeight;

  const ban = $("banner");
  ban.className = "banner";
  const c = S.chess;
  if (c.isGameOver()) {
    let txt;
    if (c.isCheckmate()) txt = c.turn() === leelaColor() ? ["good", "Checkmate. You beat Leela."] : ["bad", "Checkmate. Leela won anyway."];
    else if (c.isStalemate()) txt = ["meh", "Stalemate. Draw."];
    else if (c.isThreefoldRepetition()) txt = ["meh", "Draw by threefold repetition."];
    else if (c.isInsufficientMaterial()) txt = ["meh", "Not enough pieces left to mate. Draw."];
    else txt = ["meh", "Draw by the 50-move rule."];
    ban.classList.add("show", txt[0]);
    ban.textContent = txt[1];
  }
}

function renderControls() {
  const a = ALPHAS[S.a];
  $("alpha").value = S.a;
  $("mood").textContent = mood(a);
  $("alpha-val").textContent = a === 0 ? "(no push)" : `(push × ${a})`;
  $("btn-real").classList.toggle("on", !S.rand);
  $("btn-rand").classList.toggle("on", S.rand);
  $("side-wrap").hidden = S.preset === "rook" || S.preset === "queen";
  $("fen").hidden = S.preset !== "fen";
}

function render() { renderBoard(); renderSide(); renderControls(); }

async function updateTruth() {
  const fen = S.chess.fen();
  const pieces = fen.split(" ")[0].replace(/[^a-zA-Z]/g, "").length;
  const lc = leelaColor();
  if (pieces > 7) {
    setBar($("truth"), 0, 0, 0);
    $("truth-legend").textContent = "No tablebase for more than 7 pieces.";
    return;
  }
  let cat = S.tb.get(fen);
  if (!cat) {
    try {
      const r = await fetch("https://tablebase.lichess.ovh/standard?fen=" + encodeURIComponent(fen));
      cat = (await r.json()).category;
      S.tb.set(fen, cat);
    } catch { $("truth-legend").textContent = "Couldn't reach the tablebase."; return; }
  }
  if (fen !== S.chess.fen()) return;
  // category is for the side to move; turn it into Leela's view
  let res = /win/.test(cat) && !/cursed|maybe/.test(cat) ? "win" : /loss/.test(cat) && !/blessed|maybe/.test(cat) ? "loss" : "draw";
  if (cat === "unknown") res = null;
  if (res && S.chess.turn() !== lc) res = res === "win" ? "loss" : res === "loss" ? "win" : "draw";
  if (!res) { $("truth-legend").textContent = "Tablebase doesn't know."; return; }
  setBar($("truth"), res === "win" ? 1 : 0, res === "draw" ? 1 : 0, res === "loss" ? 1 : 0);
  $("truth-legend").textContent = { win: "Leela is winning", draw: "Draw with best play", loss: "Leela is losing" }[res];
}

// ---------------- play ----------------
async function leelaMove() {
  if (!S.leela || S.chess.isGameOver() || S.chess.turn() !== leelaColor()) return;
  S.thinking = true; renderSide();
  const ev = await S.leela.evaluate(S.chess, ALPHAS[S.a], S.rand);
  await new Promise((r) => setTimeout(r, 250));
  const best = ev.moves[0];
  S.chess.move({ from: best.from, to: best.to, promotion: best.promotion });
  S.evals.push(ev);
  S.thinking = false;
  render(); syncUrl(); updateTruth();
}

function clickSquare(name) {
  if (S.thinking || !S.leela || S.chess.isGameOver() || S.chess.turn() !== S.you) return;
  const p = S.chess.get(name);
  if (S.sel) {
    const mv = S.chess.moves({ square: S.sel, verbose: true }).find((m) => m.to === name);
    if (mv) {
      S.chess.move({ from: S.sel, to: name, promotion: mv.promotion ? "q" : undefined });
      S.sel = null; render(); syncUrl(); updateTruth();
      leelaMove();
      return;
    }
  }
  S.sel = p && p.color === S.you && S.sel !== name ? name : null;
  renderBoard();
}

function newGame(fen, you, moves = []) {
  S.chess = new Chess(fen);
  S.startFen = fen; S.you = you; S.flipped = you === "b"; S.evals = []; S.sel = null;
  for (const u of moves) { try { S.chess.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }); } catch { break; } }
  render(); syncUrl(); updateTruth();
  leelaMove();
}

function startFromPreset() {
  const pr = $("preset").value;
  S.preset = pr;
  if (pr === "rook") {
    const fen = ROOK_FENS[Math.floor(Math.random() * ROOK_FENS.length)];
    newGame(fen, fen.split(" ")[1] === "w" ? "b" : "w");
  } else if (pr === "queen") {
    const fen = randomQueenFen();
    newGame(fen, fen.split(" ")[1] === "w" ? "b" : "w");
  } else if (pr === "start") {
    newGame(new Chess().fen(), $("side").value);
  } else {
    const f = $("fen").value.trim();
    try { new Chess(f); } catch (e) { $("banner").className = "banner show bad"; $("banner").textContent = "That FEN doesn't look legal: " + e.message; return; }
    newGame(f, $("side").value);
  }
}

function syncUrl() {
  const u = new URL(location.href);
  u.search = "";
  u.searchParams.set("fen", S.startFen);
  u.searchParams.set("you", S.you);
  u.searchParams.set("a", ALPHAS[S.a]);
  if (S.rand) u.searchParams.set("r", "1");
  const mv = S.chess.history({ verbose: true }).map((m) => m.from + m.to + (m.promotion || "")).join(",");
  if (mv) u.searchParams.set("m", mv);
  history.replaceState(null, "", u);
}

function wire() {
  $("ticks").innerHTML = ALPHAS.filter((_, i) => i % 2 === 0).map((a) => `<span>${a}</span>`).join("");
  $("alpha").oninput = (e) => { S.a = +e.target.value; renderControls(); syncUrl(); };
  $("btn-real").onclick = () => { S.rand = false; renderControls(); syncUrl(); };
  $("btn-rand").onclick = () => { S.rand = true; renderControls(); syncUrl(); };
  $("preset").onchange = () => { S.preset = $("preset").value; renderControls(); if (S.preset !== "fen") startFromPreset(); };
  $("side").onchange = () => { if (S.preset === "start" || S.preset === "fen") startFromPreset(); };
  $("new").onclick = startFromPreset;
  $("flip").onclick = () => { S.flipped = !S.flipped; renderBoard(); };
  $("undo").onclick = () => {
    if (S.thinking) return;
    do { if (!S.chess.undo()) break; if (S.chess.turn() === leelaColor()) S.evals.pop(); } while (S.chess.turn() !== S.you);
    S.sel = null; render(); syncUrl(); updateTruth();
  };
  $("share").onclick = async () => {
    syncUrl();
    try { await navigator.clipboard.writeText(location.href); $("share").textContent = "Link copied"; }
    catch { $("share").textContent = "Copy the address bar"; }
    setTimeout(() => ($("share").textContent = "Copy link to this game"), 2500);
  };
}

async function main() {
  wire();
  ROOK_FENS = await (await fetch("data/rook_fens.json")).json();
  const q = new URLSearchParams(location.search);
  if (q.has("a")) { const i = ALPHAS.indexOf(+q.get("a")); if (i >= 0) S.a = i; }
  S.rand = q.get("r") === "1";
  let fen = ROOK_FENS[Math.floor(Math.random() * ROOK_FENS.length)];
  let you = null, moves = [];
  if (q.has("fen")) {
    try { new Chess(q.get("fen")); fen = q.get("fen"); S.preset = "fen"; $("preset").value = "fen"; $("fen").value = fen; } catch { /* keep default */ }
    you = q.get("you") === "w" ? "w" : "b";
    moves = (q.get("m") || "").split(",").filter(Boolean);
  }
  if (!you) you = fen.split(" ")[1] === "w" ? "b" : "w";
  S.chess = new Chess(fen); S.startFen = fen; S.you = you; S.flipped = you === "b";
  render();
  try {
    S.leela = await loadModel();
    $("loading").hidden = true;
  } catch (e) {
    $("load-text").textContent = "Couldn't load Leela's network: " + e.message;
    return;
  }
  newGame(fen, you, moves);
}

main();
