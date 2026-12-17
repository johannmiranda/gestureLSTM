// Inferencia de RNN / LSTM / GRU en JavaScript puro, equivalente a SeqClassifier de PyTorch:
//   capas recurrentes -> concat(último paso, promedio temporal) -> lineal -> softmax.
// Las ecuaciones y el orden de compuertas siguen la convención de torch.nn (LSTM: i,f,g,o; GRU: r,z,n).

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// y = W x + b   (W en fila mayor: rows x cols)
function matvec(W, x, rows, cols, out, b) {
  for (let r = 0; r < rows; r++) {
    let s = b ? b[r] : 0;
    const o = r * cols;
    for (let c = 0; c < cols; c++) s += W[o + c] * x[c];
    out[r] = s;
  }
  return out;
}

export class SeqModel {
  constructor(json) {
    this.cfg = json;
    this.tipo = json.tipo;
    this.H = json.hidden;
    this.clases = json.clases;
    this.T = json.T;
    this.umbral = json.umbral;
    this.mu = Float64Array.from(json.mu);
    this.sd = Float64Array.from(json.sd);
    this.capas = json.capas.map((c) => ({
      wih: Float64Array.from(c.weight_ih), whh: Float64Array.from(c.weight_hh),
      bih: Float64Array.from(c.bias_ih), bhh: Float64Array.from(c.bias_hh),
    }));
    this.hw = Float64Array.from(json.head.weight);
    this.hb = Float64Array.from(json.head.bias);
    this.nParams = json.capas.reduce((s, c) => s + c.weight_ih.length + c.weight_hh.length + c.bias_ih.length + c.bias_hh.length, 0)
      + json.head.weight.length + json.head.bias.length;
  }

  // Corre una capa recurrente sobre la secuencia completa. seq: Float64Array[] (T x nIn)
  _capa(seq, capa) {
    const H = this.H, nIn = seq[0].length, G = { RNN: 1, LSTM: 4, GRU: 3 }[this.tipo];
    const gi = new Float64Array(G * H), gh = new Float64Array(G * H);
    let h = new Float64Array(H), c = new Float64Array(H);
    const salida = [];
    for (const x of seq) {
      matvec(capa.wih, x, G * H, nIn, gi, capa.bih);
      matvec(capa.whh, h, G * H, H, gh, capa.bhh);
      const hn = new Float64Array(H);
      if (this.tipo === "RNN") {
        for (let k = 0; k < H; k++) hn[k] = Math.tanh(gi[k] + gh[k]);
      } else if (this.tipo === "LSTM") {
        const cn = new Float64Array(H);
        for (let k = 0; k < H; k++) {
          const i = sigmoid(gi[k] + gh[k]);
          const f = sigmoid(gi[H + k] + gh[H + k]);
          const g = Math.tanh(gi[2 * H + k] + gh[2 * H + k]);
          const o = sigmoid(gi[3 * H + k] + gh[3 * H + k]);
          cn[k] = f * c[k] + i * g;
          hn[k] = o * Math.tanh(cn[k]);
        }
        c = cn;
      } else { // GRU
        for (let k = 0; k < H; k++) {
          const r = sigmoid(gi[k] + gh[k]);
          const z = sigmoid(gi[H + k] + gh[H + k]);
          const nn = Math.tanh(gi[2 * H + k] + r * gh[2 * H + k]);
          hn[k] = (1 - z) * nn + z * h[k];
        }
      }
      h = hn;
      salida.push(hn);
    }
    return salida;
  }

  /** X: T x 136 sin estandarizar -> probabilidades (Float64Array de 8) */
  predict(X) {
    let seq = X.map((row) => {
      const s = new Float64Array(row.length);
      for (let k = 0; k < row.length; k++) s[k] = (row[k] - this.mu[k]) / this.sd[k];
      return s;
    });
    for (const capa of this.capas) seq = this._capa(seq, capa);
    const H = this.H, feat = new Float64Array(2 * H);
    feat.set(seq[seq.length - 1], 0);
    for (const h of seq) for (let k = 0; k < H; k++) feat[H + k] += h[k] / seq.length;
    const nOut = this.clases.length;
    const logits = matvec(this.hw, feat, nOut, 2 * H, new Float64Array(nOut), this.hb);
    const mx = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - mx));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }
}
