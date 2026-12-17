import { procesar } from "./lib/preprocess.js";
import { SeqModel } from "./lib/rnn.js";

const TOL_FEAT = 1e-3, TOL_PROB = 1e-3;
const toArr = (a) => (a.every((v) => v === null) ? null : Float64Array.from(a, (v) => (v === null ? NaN : v)));

const [parity, ...modelos] = await Promise.all(
  ["test/parity.json", "models/rnn.json", "models/lstm.json", "models/gru.json"].map((u) => fetch(u).then((r) => r.json())));
const redes = Object.fromEntries(modelos.map((m) => [m.tipo, new SeqModel(m)]));

let filas = "", todoOk = true;
for (const c of parity.casos) {
  const frames = c.frames.map((f) => ({ pose: toArr(f.pose), lh: toArr(f.lh), rh: toArr(f.rh) }));
  const { X, info } = procesar(frames, c.W / c.H, redes.RNN.T);
  let dFeat = 0;
  X.forEach((row, t) => row.forEach((v, k) => { dFeat = Math.max(dFeat, Math.abs(v - c.features[t][k])); }));
  const okF = dFeat < TOL_FEAT && info.mirrored === c.mirrored;
  todoOk &&= okF;
  for (const [tipo, net] of Object.entries(redes)) {
    const p = net.predict(X);
    const dProb = Math.max(...p.map((v, k) => Math.abs(v - c.probs[tipo][k])));
    const ok = dProb < TOL_PROB; todoOk &&= ok;
    const k = p.indexOf(Math.max(...p));
    filas += `<tr><td>${c.video_file}</td><td>${c.gloss}</td><td>${info.mirrored}</td>
      <td class="${okF ? "ok" : "bad"}">${dFeat.toExponential(2)}</td><td>${tipo}</td>
      <td>${net.clases[k]} ${(p[k] * 100).toFixed(1)}%</td>
      <td class="${ok ? "ok" : "bad"}">${dProb.toExponential(2)}</td></tr>`;
  }
}
document.getElementById("out").innerHTML =
  `<p class="${todoOk ? "ok" : "bad"}" id="veredicto">${todoOk ? "OK: JavaScript reproduce a Python" : "DIFERENCIAS: revisar"}</p>
   <table><tr><th>Video</th><th>Real</th><th>Espejado</th><th>Máx |Δ| features</th><th>Modelo</th><th>Predicción JS</th><th>Máx |Δ| prob</th></tr>${filas}</table>`;
