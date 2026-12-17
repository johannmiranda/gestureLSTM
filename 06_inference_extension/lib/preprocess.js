// Réplica en JavaScript del preprocesado de 01_getLandmark.ipynb (función `procesar`).
// Entrada: lista de frames con landmarks crudos de MediaPipe Holistic (coordenadas normalizadas 0-1).
//   frame = { pose: Float64Array(50) | null, lh: Float64Array(42) | null, rh: Float64Array(42) | null }
//   pose = puntos 0-24 [x0,y0,x1,y1,...]; lh/rh = 21 puntos de cada mano.
// Salida: matriz T x 136 (134 coordenadas + dom_present + nodom_present), sin estandarizar.

export const MARGEN = 3;
export const MIN_ACTIVO = 5;
const L_SH = 11, R_SH = 12, L_WR = 15, R_WR = 16;
const POSE_SWAP = [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10], [11, 12], [13, 14],
                   [15, 16], [17, 18], [19, 20], [21, 22], [23, 24]];

const nanArr = (k) => new Float64Array(k).fill(NaN);

// np.interp(x, xp, fp): lineal; fuera de rango -> valor del extremo
function interp(x, xp, fp) {
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
  const t = (x - xp[lo]) / (xp[hi] - xp[lo]);
  return fp[lo] + t * (fp[hi] - fp[lo]);
}

// Interpola en el tiempo los NaN de cada columna de seq[from..to] (inclusive). Igual a interp_nan.
function interpNaN(seq, from = 0, to = seq.length - 1) {
  const k = seq[0].length;
  for (let j = 0; j < k; j++) {
    const xp = [], fp = [];
    for (let t = from; t <= to; t++) if (!Number.isNaN(seq[t][j])) { xp.push(t); fp.push(seq[t][j]); }
    if (xp.length === 0 || xp.length === to - from + 1) continue;
    for (let t = from; t <= to; t++) if (Number.isNaN(seq[t][j])) seq[t][j] = interp(t, xp, fp);
  }
}

function median(vals) {
  const s = Float64Array.from(vals).sort();
  const n = s.length, m = n >> 1;
  return n % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function ptp(vals) { let mn = Infinity, mx = -Infinity; for (const v of vals) { if (v < mn) mn = v; if (v > mx) mx = v; } return mx - mn; }

// rellenar_mano: huecos internos interpolados; extremos = forma más cercana pegada a la muñeca de la pose
function rellenarMano(hand, pose, wristIdx) {
  const n = hand.length;
  const present = [];
  for (let t = 0; t < n; t++) if (!Number.isNaN(hand[t][0])) present.push(t);
  const out = hand.map((h) => Float64Array.from(h));
  const wx = (t) => pose[t][2 * wristIdx], wy = (t) => pose[t][2 * wristIdx + 1];
  if (present.length === 0) {
    for (let t = 0; t < n; t++) for (let p = 0; p < 21; p++) { out[t][2 * p] = wx(t); out[t][2 * p + 1] = wy(t); }
    return out;
  }
  const i0 = present[0], i1 = present[present.length - 1];
  interpNaN(out, i0, i1);
  const pegar = (t, ref) => {
    for (let p = 0; p < 21; p++) {
      out[t][2 * p] = out[ref][2 * p] - out[ref][0] + wx(t);
      out[t][2 * p + 1] = out[ref][2 * p + 1] - out[ref][1] + wy(t);
    }
  };
  for (let t = 0; t < i0; t++) pegar(t, i0);
  for (let t = i1 + 1; t < n; t++) pegar(t, i1);
  return out;
}

/**
 * @param {Array} frames  frames crudos (ver arriba)
 * @param {number} aspect ancho/alto del video
 * @param {number} T      pasos de tiempo de salida (32)
 * @returns {{X: Float64Array[], info: object} | null}
 */
export function procesar(frames, aspect, T) {
  const n = frames.length;
  if (n === 0 || frames.every((f) => !f.pose)) return null;
  let pose = frames.map((f) => (f.pose ? Float64Array.from(f.pose) : nanArr(50)));
  let lh = frames.map((f) => (f.lh ? Float64Array.from(f.lh) : nanArr(42)));
  let rh = frames.map((f) => (f.rh ? Float64Array.from(f.rh) : nanArr(42)));
  for (const seq of [pose, lh, rh]) for (const fr of seq) for (let i = 0; i < fr.length; i += 2) fr[i] *= aspect;
  interpNaN(pose);

  // Mano dominante
  const cntL = lh.filter((h) => !Number.isNaN(h[0])).length;
  const cntR = rh.filter((h) => !Number.isNaN(h[0])).length;
  let domIzq;
  if (Math.abs(cntL - cntR) > 0.1 * n) domIzq = cntL > cntR;
  else domIzq = ptp(pose.map((p) => p[2 * L_WR + 1])) > ptp(pose.map((p) => p[2 * R_WR + 1]));
  if (domIzq) {
    for (const seq of [pose, lh, rh]) for (const fr of seq) for (let i = 0; i < fr.length; i += 2) fr[i] = aspect - fr[i];
    for (const fr of pose) for (const [a, b] of POSE_SWAP) {
      for (const k of [0, 1]) { const tmp = fr[2 * a + k]; fr[2 * a + k] = fr[2 * b + k]; fr[2 * b + k] = tmp; }
    }
    [lh, rh] = [rh, lh];
  }
  const dom = rh, nodom = lh;
  const presD = dom.map((h) => (Number.isNaN(h[0]) ? 0 : 1));
  const presN = nodom.map((h) => (Number.isNaN(h[0]) ? 0 : 1));

  // Recorte al tramo con manos
  const activo = [];
  for (let t = 0; t < n; t++) if (presD[t] || presN[t]) activo.push(t);
  let a0 = 0, a1 = n - 1;
  if (activo.length >= MIN_ACTIVO) {
    a0 = Math.max(activo[0] - MARGEN, 0);
    a1 = Math.min(activo[activo.length - 1] + MARGEN, n - 1);
  }

  const domF = rellenarMano(dom, pose, R_WR);
  const nodomF = rellenarMano(nodom, pose, L_WR);
  const pts = [], pres = [];
  for (let t = a0; t <= a1; t++) {
    const row = new Float64Array(134);
    row.set(pose[t], 0); row.set(domF[t], 50); row.set(nodomF[t], 92);
    pts.push(row); pres.push([presD[t], presN[t]]);
  }

  // Normalización: origen = centro de hombros, unidad = ancho de hombros (medianas)
  const cx = median(pts.map((r) => (r[2 * L_SH] + r[2 * R_SH]) / 2));
  const cy = median(pts.map((r) => (r[2 * L_SH + 1] + r[2 * R_SH + 1]) / 2));
  const esc = Math.max(median(pts.map((r) => Math.hypot(r[2 * L_SH] - r[2 * R_SH], r[2 * L_SH + 1] - r[2 * R_SH + 1]))), 1e-6);
  for (const r of pts) for (let i = 0; i < 134; i += 2) { r[i] = (r[i] - cx) / esc; r[i + 1] = (r[i + 1] - cy) / esc; }

  // Remuestreo temporal a T pasos
  const m = pts.length;
  const tSrc = Array.from({ length: m }, (_, i) => (m === 1 ? 0 : i / (m - 1)));
  const X = [];
  for (let j = 0; j < T; j++) {
    const td = T === 1 ? 0 : j / (T - 1);
    const row = new Float64Array(136);
    for (let k = 0; k < 134; k++) row[k] = interp(td, tSrc, pts.map((r) => r[k]));
    row[134] = interp(td, tSrc, pres.map((p) => p[0]));
    row[135] = interp(td, tSrc, pres.map((p) => p[1]));
    X.push(row);
  }
  return { X, info: { mirrored: domIzq, frames: n, frames_usados: m } };
}
