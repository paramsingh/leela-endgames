// Leela Chess Zero's network (T82) in the browser, with a steering input.
// Ports net.encode and policy.py from the Python repo. Works with chess.js boards.

const PIECES = "pnbrqk";

export function sqIndex(name) { return (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97); }
export function sqName(i) { return "abcdefgh"[i % 8] + (Math.floor(i / 8) + 1); }
const mirror = (i) => i ^ 56; // flip ranks

// 112 input planes, lc0 INPUT_CLASSICAL_112_PLANE with HistoryFill=fen_only.
export function encode(chess) {
  const x = new Float32Array(112 * 64);
  const us = chess.turn();
  const cur = new Float32Array(13 * 64);
  for (const row of chess.board()) for (const p of row) {
    if (!p) continue;
    let s = sqIndex(p.square);
    if (us === "b") s = mirror(s);
    const off = p.color === us ? 0 : 6;
    cur[(off + PIECES.indexOf(p.type)) * 64 + s] = 1;
  }
  for (let slot = 0; slot < 8; slot++) x.set(cur, slot * 13 * 64);
  const them = us === "w" ? "b" : "w";
  const cr = (c) => chess.getCastlingRights(c);
  const fill = (plane, v) => { if (v) x.fill(v, plane * 64, plane * 64 + 64); };
  fill(104, cr(us).q ? 1 : 0);
  fill(105, cr(us).k ? 1 : 0);
  fill(106, cr(them).q ? 1 : 0);
  fill(107, cr(them).k ? 1 : 0);
  fill(108, us === "b" ? 1 : 0);
  fill(109, +chess.fen().split(" ")[4]);
  fill(111, 1);
  return x;
}

// lc0's 1858-move policy table (side-to-move frame).
export const MOVES = (() => {
  const out = [];
  for (let f = 0; f < 64; f++) {
    const fr = f >> 3, ff = f & 7;
    for (let t = 0; t < 64; t++) {
      const dr = (t >> 3) - fr, df = (t & 7) - ff;
      if (!dr && !df) continue;
      const a = Math.abs(dr), b = Math.abs(df);
      if (!dr || !df || a === b || (a === 1 && b === 2) || (a === 2 && b === 1)) out.push(sqName(f) + sqName(t));
    }
  }
  for (let ff = 0; ff < 8; ff++) for (const df of [-1, 0, 1]) {
    if (ff + df < 0 || ff + df > 7) continue;
    for (const p of "qrb") out.push(sqName(48 + ff) + sqName(56 + ff + df) + p);
  }
  return out;
})();
const INDEX = new Map(MOVES.map((m, i) => [m, i]));

export function moveIndex(turn, m) { // m: chess.js verbose move
  let to = m.to;
  // lc0 encodes castling as the king moving onto its own rook (e1h1, e1a1)
  if (m.flags && m.flags.includes("k")) to = "h" + m.to[1];
  if (m.flags && m.flags.includes("q")) to = "a" + m.to[1];
  let uci = m.from + to + (m.promotion && m.promotion !== "n" ? m.promotion : "");
  if (turn === "b") uci = sqName(mirror(sqIndex(uci.slice(0, 2)))) + sqName(mirror(sqIndex(uci.slice(2, 4)))) + uci.slice(4);
  return INDEX.get(uci);
}

export class Leela {
  constructor(ort, session, manifest, dirs) {
    this.ort = ort; this.session = session; this.m = manifest; this.dirs = dirs;
  }

  // parts: ArrayBuffers of the model; dirs: Float32Array [2*64*768]
  static async create(ort, modelBytes, manifest, dirs) {
    const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    return new Leela(ort, session, manifest, dirs);
  }

  steerVec(alpha, random) {
    const n = 64 * 768;
    const v = new Float32Array(n);
    if (alpha) { const base = random ? n : 0; for (let i = 0; i < n; i++) v[i] = alpha * this.dirs[base + i]; }
    return v;
  }

  // Returns {wdl:[w,d,l] for side to move, moves:[{san, from, to, promotion, p}] sorted by p}
  async evaluate(chess, alpha = 0, random = false) {
    const ins = this.m.inputs.map((i) => i.name), outs = this.m.outputs.map((o) => o.name);
    const planesName = ins.find((n) => n !== "steer"), steerName = ins.find((n) => n === "steer");
    const feeds = {
      [planesName]: new this.ort.Tensor("float32", encode(chess), [1, 112, 8, 8]),
      [steerName]: new this.ort.Tensor("float32", this.steerVec(alpha, random), [64, 768]),
    };
    const out = await this.session.run(feeds);
    const wdl = Array.from(out[outs.find((n) => /wdl/.test(n))].data).slice(0, 3);
    const logits = out[outs.find((n) => /policy/.test(n))].data;
    const turn = chess.turn();
    const legal = chess.moves({ verbose: true });
    const z = legal.map((m) => logits[moveIndex(turn, m)]);
    const mx = Math.max(...z);
    const e = z.map((v) => Math.exp(v - mx));
    const s = e.reduce((a, b) => a + b, 0);
    const moves = legal.map((m, i) => ({ san: m.san, from: m.from, to: m.to, promotion: m.promotion, p: e[i] / s }))
      .sort((a, b) => b.p - a.p);
    return { wdl: softmaxIfNeeded(wdl), moves };
  }
}

function softmaxIfNeeded(w) {
  const sum = w[0] + w[1] + w[2];
  if (w.every((v) => v >= 0) && Math.abs(sum - 1) < 1e-3) return w;
  const mx = Math.max(...w); const e = w.map((v) => Math.exp(v - mx)); const s = e[0] + e[1] + e[2];
  return e.map((v) => v / s);
}
