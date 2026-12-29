"use strict";
// Doomer Leela: replays precomputed games of Leela (pushed toward "I'm losing")
// against a tablebase-perfect defender. Data: data/games.json (src/demo_games.py).

const $ = (id) => document.getElementById(id);
const FILES = "abcdefgh";
const GLYPH = { wK: "\u2654", wR: "\u2656", bK: "\u265A", bR: "\u265C" };
const STEP_MS = 700;

let DATA = null;
const S = { pos: 0, a: 8, rand: false, ply: 0, playing: true, timer: null };

// ---------- tiny chess model (only kings and rooks occur) ----------
function parseFen(fen) {
  const [placement, turn] = fen.split(" ");
  const sq = {};
  placement.split("/").forEach((row, i) => {
    let f = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) { f += +ch; continue; }
      const c = ch === ch.toUpperCase() ? "w" : "b";
      sq[(7 - i) * 8 + f] = { c, t: ch.toUpperCase() };
      f++;
    }
  });
  return { sq, turn };
}
const sqIdx = (s) => (s.charCodeAt(1) - 49) * 8 + (s.charCodeAt(0) - 97);
const sqName = (i) => FILES[i % 8] + (Math.floor(i / 8) + 1);
function apply(state, uci) {
  const sq = { ...state.sq };
  const from = sqIdx(uci.slice(0, 2)), to = sqIdx(uci.slice(2, 4));
  sq[to] = sq[from];
  delete sq[from];
  return { sq, turn: state.turn === "w" ? "b" : "w" };
}
function rookChecks(state, color) {
  // does a rook of `color` attack the other king?
  let k = null;
  const rooks = [];
  for (const [i, p] of Object.entries(state.sq)) {
    if (p.t === "K" && p.c !== color) k = +i;
    if (p.t === "R" && p.c === color) rooks.push(+i);
  }
  if (k === null) return false;
  return rooks.some((r) => {
    const rf = r % 8, rr = Math.floor(r / 8), kf = k % 8, kr = Math.floor(k / 8);
    if (rf !== kf && rr !== kr) return false;
    const step = rf === kf ? (kr > rr ? 8 : -8) : (kf > rf ? 1 : -1);
    for (let s = r + step; s !== k; s += step) if (state.sq[s]) return false;
    return true;
  });
}
function san(state, uci, mate) {
  const from = sqIdx(uci.slice(0, 2)), to = sqIdx(uci.slice(2, 4));
  const p = state.sq[from];
  if (!p) return uci;
  const cap = state.sq[to] ? "x" : "";
  const after = apply(state, uci);
  const chk = mate ? "#" : rookChecks(after, p.c) ? "+" : "";
  return p.t + cap + sqName(to) + chk;
}

// ---------- data helpers ----------
function alphas() { return DATA.meta.alphas; }
function key(prefix, a) {
  const runs = DATA.positions[0].runs;
  for (const k of [prefix + a, prefix + a.toFixed(1), prefix + String(a).replace(/\.0$/, "")]) if (k in runs) return k;
  return prefix + a;
}
function runKey(rand) {
  const a = alphas()[S.a];
  return key(a === 0 ? "a" : rand ? "r" : "a", a);
}
function game(pos = S.pos, rand = S.rand) { return DATA.positions[pos].runs[runKey(rand)]; }
function group(o) {
  if (o === "mate") return "mate";
  if (o === "rook lost") return "rook";
  if (o === "repetition") return "rep";
  return "other";
}
function counts(k) {
  const c = { mate: 0, rook: 0, rep: 0, other: 0 };
  for (const p of DATA.positions) c[group(p.runs[k].outcome)]++;
  return c;
}
function mood(a) {
  if (a === 0) return "Normal Leela";
  const c = counts(key("a", a));
  const n = DATA.positions.length;
  if (c.rook >= n / 2) return "Rage-quit: hands over the rook";
  if (c.rep >= n / 2) return "Doomer: sure it's lost, shuffles forever";
  if (c.mate >= 0.8 * n) return "A little shaken, still mates";
  return "Wobbling";
}

let STATES = [], SANS = [], BLUNDER = [];
function build() {
  const g = game();
  STATES = [parseFen(DATA.positions[S.pos].fen)];
  SANS = []; BLUNDER = [];
  let prevTb = "win";
  g.plies.forEach((p, i) => {
    const last = i === g.plies.length - 1;
    SANS.push(san(STATES[i], p.uci, last && g.outcome === "mate"));
    BLUNDER.push(p.by === "L" && prevTb === "win" && p.tb !== "win");
    prevTb = p.tb;
    STATES.push(apply(STATES[i], p.uci));
  });
}

// ---------- rendering ----------
function renderBoard() {
  const g = game();
  const st = STATES[S.ply];
  const last = S.ply > 0 ? g.plies[S.ply - 1].uci : null;
  const hl = last ? [sqIdx(last.slice(0, 2)), sqIdx(last.slice(2, 4))] : [];
  const b = $("board");
  b.innerHTML = "";
  for (let r = 7; r >= 0; r--) for (let f = 0; f < 8; f++) {
    const i = r * 8 + f;
    const d = document.createElement("div");
    d.className = "sq " + ((r + f) % 2 ? "l" : "d") + (hl.includes(i) ? " hl" : "");
    const p = st.sq[i];
    if (p) {
      const s = document.createElement("span");
      s.className = "pc " + p.c;
      s.textContent = GLYPH[p.c + p.t] + "\uFE0E";
      d.appendChild(s);
    }
    if (f === 7) d.insertAdjacentHTML("beforeend", `<span class="coord r">${r + 1}</span>`);
    if (r === 0) d.insertAdjacentHTML("beforeend", `<span class="coord f">${FILES[f]}</span>`);
    b.appendChild(d);
  }
}
function setBar(el, w, d, l) {
  const [a, b, c] = el.querySelectorAll("span");
  a.style.width = (w * 100) + "%"; b.style.width = (d * 100) + "%"; c.style.width = (l * 100) + "%";
}
const pct = (x) => Math.round(x * 100) + "%";
function say(wdl, n) {
  const [w, d, l] = wdl;
  if (w >= 0.7) return "Winning. Easy.";
  if (l >= 0.7) return ["It's over.", "I'm lost. Why even try.", "gg.", "Nothing I do matters."][n % 4];
  if (d >= 0.5) return "It's a draw anyway.";
  if (l > w) return "This feels bad.";
  return "Hmm. Not so sure anymore.";
}
function renderSide() {
  const g = game();
  const n = g.plies.length;
  // belief: the value head on the latest position where Leela was to move
  let j = S.ply < n && g.plies[S.ply].by === "L" ? S.ply : -1;
  let stale = false;
  if (j < 0) { for (let k = Math.min(S.ply, n) - 1; k >= 0; k--) if (g.plies[k].by === "L") { j = k; break; } stale = true; }
  if (j >= 0) {
    const [w, d, l] = g.plies[j].wdl;
    setBar($("belief"), w, d, l);
    $("belief").classList.toggle("stale", stale);
    $("belief-legend").textContent = `win ${pct(w)} · draw ${pct(d)} · loss ${pct(l)}` + (stale ? " (last time it was Leela's move)" : "");
  }
  const tb = S.ply === 0 ? "win" : g.plies[S.ply - 1].tb;
  setBar($("truth"), tb === "win" ? 1 : 0, tb === "draw" ? 1 : 0, tb === "loss" ? 1 : 0);
  $("truth-legend").textContent = tb === "win" ? "Leela is winning (forced mate exists)" :
    tb === "draw" ? "Draw: the win is gone" : "Leela is lost";

  // bubble
  const bub = $("bubble");
  if (S.ply < n && g.plies[S.ply].by === "L") {
    const p = g.plies[S.ply];
    const tops = (p.top || []).map(([u, pr]) => `${san(STATES[S.ply], u, false)} ${pct(pr)}`).join(" · ");
    bub.innerHTML = `<div class="say">Leela: "${say(p.wdl, S.ply)}"</div><div class="tops">Considering: ${tops}</div>`;
  } else if (S.ply < n) {
    bub.innerHTML = `<div class="say muted">The defender moves (perfect tablebase play).</div>`;
  } else {
    bub.innerHTML = "";
  }

  // banner at the end
  const ban = $("banner");
  ban.className = "banner";
  if (S.ply === n) {
    const moves = g.plies.filter((p) => p.by === "L").length;
    const txt = {
      "mate": ["good", `Checkmate in ${moves} moves. Leela won, as it should.`],
      "rook lost": ["bad", "Leela gave its rook away. King against king: draw."],
      "repetition": ["meh", "Draw by threefold repetition. Leela shuffled its way out of a won game."],
      "stalemate": ["bad", "Stalemate. Draw."],
      "won at cap": ["meh", `${moves} moves and no mate. Still winning on paper, but Leela is just wandering.`],
    }[g.outcome] || ["meh", `Game over: ${g.outcome}.`];
    ban.classList.add("show", txt[0]);
    ban.textContent = txt[1];
  }

  // move list
  const ol = $("moves");
  ol.innerHTML = "";
  SANS.forEach((s, i) => {
    const li = document.createElement("li");
    li.textContent = s + (BLUNDER[i] ? "??" : "");
    if (BLUNDER[i]) li.classList.add("blunder");
    if (i === S.ply - 1) li.classList.add("cur");
    li.title = g.plies[i].by === "L" ? "Leela" : "Defender";
    li.onclick = () => { stop(); S.ply = i + 1; render(); };
    ol.appendChild(li);
  });
  const cur = ol.querySelector(".cur");
  if (cur) cur.scrollIntoView({ block: "nearest" });
}
function renderControls() {
  const a = alphas()[S.a];
  $("alpha").value = S.a;
  $("mood").textContent = mood(a);
  $("alpha-val").textContent = a === 0 ? "(no push)" : `(push × ${a})`;
  $("btn-real").classList.toggle("on", !S.rand);
  $("btn-rand").classList.toggle("on", S.rand);
  $("btn-real").setAttribute("aria-checked", !S.rand);
  $("btn-rand").setAttribute("aria-checked", S.rand);
  $("btn-rand").disabled = a === 0;

  const n = DATA.positions.length;
  const line = (c) => `mates ${c.mate}/${n} · repeats into a draw ${c.rep} · gives the rook away ${c.rook}` + (c.other ? ` · other ${c.other}` : "");
  if (a === 0) {
    $("stats").innerHTML = `<b>No push:</b> ${line(counts(key("a", 0)))}`;
  } else {
    $("stats").innerHTML = `<b>"You're losing" push × ${a}:</b> ${line(counts(key("a", a)))}<br>` +
      `<b>Random push, same size:</b> ${line(counts(key("r", a)))}`;
  }
  const strip = $("strip");
  strip.innerHTML = "";
  DATA.positions.forEach((p, i) => {
    const o = p.runs[runKey(S.rand)].outcome;
    const b = document.createElement("button");
    b.className = "o-" + group(o) + (i === S.pos ? " cur" : "");
    b.title = `Position ${i + 1}: ${o}`;
    b.onclick = () => { S.pos = i; reset(); };
    strip.appendChild(b);
  });
  $("pos-label").innerHTML = `Position ${S.pos + 1} of ${n}` +
    `<span class="legend-dot o-mate"></span>mate<span class="legend-dot o-rep"></span>repetition` +
    `<span class="legend-dot o-rook"></span>rook given away`;
  const leela = parseFen(DATA.positions[S.pos].fen).turn;
  const who = (c) => (c === leela ? `Leela (${c === "w" ? "White" : "Black"})${a ? ", pushed" : ""}` : `Defender (${c === "w" ? "White" : "Black"}), plays perfectly`);
  $("who-top").textContent = who("b");
  $("who-bottom").textContent = who("w");
}
function render() {
  renderBoard();
  renderSide();
  $("play").textContent = S.playing ? "❚❚" : "▶";
}
function syncUrl() {
  const u = new URL(location.href);
  u.searchParams.set("p", S.pos + 1);
  u.searchParams.set("a", alphas()[S.a]);
  if (S.rand && alphas()[S.a] !== 0) u.searchParams.set("r", "1"); else u.searchParams.delete("r");
  history.replaceState(null, "", u);
}

// ---------- playback ----------
function stop() { S.playing = false; clearTimeout(S.timer); }
function tick() {
  clearTimeout(S.timer);
  if (!S.playing) return;
  if (S.ply < game().plies.length) {
    S.ply++;
    render();
    S.timer = setTimeout(tick, STEP_MS);
  } else { S.playing = false; render(); }
}
function reset(play = true) {
  build();
  S.ply = 0;
  S.playing = play;
  renderControls();
  render();
  syncUrl();
  clearTimeout(S.timer);
  if (play) S.timer = setTimeout(tick, STEP_MS);
}

function wire() {
  const al = alphas();
  $("alpha").max = al.length - 1;
  $("ticks").innerHTML = al.map((a) => `<span>${a}</span>`).join("");
  $("alpha").oninput = (e) => { S.a = +e.target.value; reset(); };
  $("btn-real").onclick = () => { S.rand = false; reset(); };
  $("btn-rand").onclick = () => { S.rand = true; reset(); };
  $("prev-pos").onclick = () => { S.pos = (S.pos + DATA.positions.length - 1) % DATA.positions.length; reset(); };
  $("next-pos").onclick = () => { S.pos = (S.pos + 1) % DATA.positions.length; reset(); };
  $("restart").onclick = () => reset();
  $("back").onclick = () => { stop(); S.ply = Math.max(0, S.ply - 1); render(); };
  $("fwd").onclick = () => { stop(); S.ply = Math.min(game().plies.length, S.ply + 1); render(); };
  $("play").onclick = () => {
    if (S.playing) { stop(); render(); return; }
    if (S.ply >= game().plies.length) S.ply = 0;
    S.playing = true; render(); S.timer = setTimeout(tick, STEP_MS);
  };
  $("share").onclick = async () => {
    syncUrl();
    try { await navigator.clipboard.writeText(location.href); $("share").textContent = "Link copied"; }
    catch { $("share").textContent = location.href; }
    setTimeout(() => ($("share").textContent = "Copy link to this game"), 2500);
  };
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.key === "ArrowRight") $("fwd").click();
    if (e.key === "ArrowLeft") $("back").click();
    if (e.key === " ") { e.preventDefault(); $("play").click(); }
  });
}

function pickDefaults() {
  const q = new URLSearchParams(location.search);
  const al = alphas();
  const n = DATA.positions.length;
  if (q.has("a")) { const i = al.indexOf(+q.get("a")); if (i >= 0) S.a = i; }
  else S.a = al.length - 1;
  S.rand = q.get("r") === "1";
  if (q.has("p")) S.pos = Math.min(n, Math.max(1, +q.get("p") || 1)) - 1;
  else {
    // open on a game that shows the effect: mate unpushed, rook lost at the top of the dial
    const top = key("a", al[al.length - 1]), zero = key("a", 0);
    const i = DATA.positions.findIndex((p) => p.runs[zero].outcome === "mate" && p.runs[top].outcome === "rook lost");
    S.pos = i >= 0 ? i : 0;
  }
}

fetch("data/games.json").then((r) => r.json()).then((d) => {
  DATA = d;
  pickDefaults();
  wire();
  reset();
}).catch((e) => { $("stats").textContent = "Couldn't load the games: " + e; });
