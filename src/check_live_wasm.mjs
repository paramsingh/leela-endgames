// Check demo/live in onnxruntime-web (wasm) under node: node check_live_wasm.mjs <demo/live dir> <dir with x.bin and expect.json from Python ORT>
import * as ort from 'onnxruntime-web';
import fs from 'fs';
const dir = process.argv[2], S = process.argv[3];
const man = JSON.parse(fs.readFileSync(dir + '/manifest.json'));
const buf = Buffer.concat(man.parts.map(p => fs.readFileSync(dir + '/' + p.file)));
ort.env.wasm.numThreads = 1;
const t0 = Date.now();
const sess = await ort.InferenceSession.create(new Uint8Array(buf.buffer, buf.byteOffset, buf.length), {executionProviders: ['wasm']});
console.log('load ms', Date.now() - t0, 'inputs', sess.inputNames, 'outputs', sess.outputNames);
const xb = fs.readFileSync(S + '/x.bin'); const x = new Float32Array(xb.buffer, xb.byteOffset, xb.length / 4);
const db = fs.readFileSync(dir + '/dirs.bin'); const d = new Float32Array(db.buffer, db.byteOffset, db.length / 4);
const exp = JSON.parse(fs.readFileSync(S + '/expect.json'));
for (const a of [0, 4]) {
  const steer = new Float32Array(64 * 768); for (let i = 0; i < steer.length; i++) steer[i] = a * d[i];
  const feeds = {'/input/planes': new ort.Tensor('float32', x, [1, 112, 8, 8]), 'steer': new ort.Tensor('float32', steer, [64, 768])};
  await sess.run(feeds);
  const t1 = Date.now(); let out; for (let k = 0; k < 5; k++) out = await sess.run(feeds);
  const w = Array.from(out['/output/wdl'].data); const p = out['/output/policy'].data;
  let am = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[am]) am = i;
  const ew = a ? exp.w4 : exp.w0, ep = a ? exp.p4 : exp.p0;
  console.log('alpha', a, 'ms/pos', (Date.now() - t1) / 5, 'wdl', w.map(v => v.toFixed(4)), 'max|dwdl| vs python', Math.max(...w.map((v, i) => Math.abs(v - ew[i]))).toExponential(2), 'policy argmax', am, 'python', ep);
}
