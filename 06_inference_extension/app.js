import { FilesetResolver, HolisticLandmarker } from "./mediapipe/vision_bundle.mjs";
import { procesar, MARGEN, MIN_ACTIVO } from "./lib/preprocess.js";
import { SeqModel } from "./lib/rnn.js";

// ---------------- Configuración ----------------
const MODELOS = [
  { tipo: "RNN", archivo: "models/rnn.json", nombre: "RNN Vanilla" },
  { tipo: "LSTM", archivo: "models/lstm.json", nombre: "LSTM" },
  { tipo: "GRU", archivo: "models/gru.json", nombre: "GRU" },
];
const PAUSA_FIN_S = 0.5;   // segundos sin manos activas para dar la seña por terminada
const MAX_SENA_S = 6;      // duración máxima de una seña (se clasifica aunque no bajen las manos)

// ---------------- Elementos ----------------
const $ = (id) => document.getElementById(id);
const video = $("video"), lienzo = $("lienzo"), ctx = lienzo.getContext("2d");
const selModelo = $("modelo"), selFuente = $("fuente"), inpArchivo = $("archivo");
const umbral = $("umbral"), umbralTxt = $("umbralTxt");
const btnIniciar = $("btnIniciar"), btnLimpiar = $("btnLimpiar");
const estadoEl = $("estado"), fpsEl = $("fps"), infoModelo = $("infoModelo");
const lista = $("detecciones"), probsEl = $("probs"), wrap = $("videoWrap"), vacio = $("vacio");

let holistic = null, redes = {}, clases = [];
let corriendo = false, stream = null, contador = 0;

// ---------------- Carga ----------------
async function cargar() {
  const jsons = await Promise.all(MODELOS.map((m) => fetch(m.archivo).then((r) => r.json())));
  jsons.forEach((j, i) => { redes[MODELOS[i].tipo] = new SeqModel(j); });
  clases = jsons[0].clases;
  const elegido = jsons.find((j) => j.elegido_05)?.tipo ?? "RNN";
  for (const m of MODELOS) {
    const r = redes[m.tipo];
    const op = new Option(`${m.nombre} · ${(r.nParams / 1000).toFixed(0)} k parámetros${m.tipo === elegido ? " · recomendado" : ""}`, m.tipo);
    selModelo.add(op);
  }
  selModelo.value = elegido;
  umbral.value = Math.round(redes[elegido].umbral * 100);
  actualizarUmbral(); actualizarInfoModelo(); dibujarProbs(null);

  estado("Cargando MediaPipe Holistic…", "espera");
  const fileset = await FilesetResolver.forVisionTasks(new URL("mediapipe/wasm", location.href).href);
  const opciones = (delegate) => ({
    baseOptions: { modelAssetPath: new URL("mediapipe/holistic_landmarker.task", location.href).href, delegate },
    runningMode: "VIDEO",
  });
  try { holistic = await HolisticLandmarker.createFromOptions(fileset, opciones("GPU")); }
  catch (e) { console.warn("GPU no disponible, se usa CPU:", e); holistic = await HolisticLandmarker.createFromOptions(fileset, opciones("CPU")); }
  const cal = document.createElement("canvas"); cal.width = cal.height = 64;   // precalentamiento (1ª inferencia es lenta)
  holistic.detectForVideo(cal, performance.now());

  btnIniciar.disabled = false; btnIniciar.textContent = "Iniciar";
  estado("Listo", "espera");
  // Pruebas: ?src=a.mp4,b.mp4 procesa una lista de videos seguidos (&modelo=GRU para elegir modelo)
  const qs = new URLSearchParams(location.search);
  if (qs.get("modelo") && redes[qs.get("modelo")]) { selModelo.value = qs.get("modelo"); actualizarInfoModelo(); }
  if (qs.get("src")) { colaPrueba = qs.get("src").split(","); selFuente.value = "archivo"; await iniciar(colaPrueba.shift()); }
}
let colaPrueba = [];

// ---------------- UI ----------------
function estado(txt, clase) { estadoEl.textContent = txt; estadoEl.className = `pill ${clase}`; }
function actualizarUmbral() { umbralTxt.textContent = `${umbral.value}%`; }
function actualizarInfoModelo() {
  const r = redes[selModelo.value];
  infoModelo.textContent = `${r.tipo} · semilla ${r.cfg.semilla} · ${(r.nParams * 4 / 1024).toFixed(0)} KB`;
}

function dibujarProbs(p) {
  const top = p ? p.indexOf(Math.max(...p)) : -1;
  probsEl.innerHTML = clases.map((c, k) => {
    const v = p ? p[k] : 0;
    return `<span class="n">${c}</span><span class="b"><i class="${k === top ? "top" : ""}" style="width:${(v * 100).toFixed(1)}%"></i></span>
            <span class="v">${p ? (v * 100).toFixed(0) + "%" : "–"}</span>`;
  }).join("");
}

// Recuadro vertical: agrega abajo; si se llena, el primero sube y desaparece.
function agregarDeteccion(p, tipo) {
  const k = p.indexOf(Math.max(...p)), conf = p[k];
  const ok = conf >= umbral.value / 100;
  const li = document.createElement("li");
  if (!ok) li.classList.add("nc");
  const hora = new Date().toLocaleTimeString();
  contador++;
  li.innerHTML = ok
    ? `<span class="clase">${clases[k]}</span><span class="conf">${(conf * 100).toFixed(0)}%</span>
       <span class="meta">#${contador} · ${tipo} · ${hora}</span>`
    : `<span class="clase">Sin clasificación</span><span class="conf">–</span>
       <span class="meta">#${contador} · mejor: ${clases[k]} ${(conf * 100).toFixed(0)}% · ${tipo} · ${hora}</span>`;
  lista.appendChild(li);

  const css = getComputedStyle(document.documentElement);
  const h = parseFloat(css.getPropertyValue("--item-h")), gap = parseFloat(css.getPropertyValue("--gap"));
  const capacidad = Math.max(1, Math.floor((lista.clientHeight + gap) / (h + gap)));
  const visibles = [...lista.children].filter((e) => !e.classList.contains("saliendo"));
  for (const e of visibles.slice(0, Math.max(0, visibles.length - capacidad))) {
    e.classList.add("saliendo");
    e.addEventListener("transitionend", () => e.remove(), { once: true });
    setTimeout(() => e.remove(), 800);    // respaldo si no se dispara transitionend
  }
}

// ---------------- Dibujo de landmarks ----------------
const POSE_CON = HolisticLandmarker.POSE_CONNECTIONS.filter((c) => c.start <= 24 && c.end <= 24);
const HAND_CON = HolisticLandmarker.HAND_CONNECTIONS;
function dibujar(r) {
  if (lienzo.width !== video.videoWidth) { lienzo.width = video.videoWidth; lienzo.height = video.videoHeight; }
  const W = lienzo.width, H = lienzo.height;
  ctx.clearRect(0, 0, W, H);
  const trazo = (pts, con, color, rad) => {
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(2, W / 320);
    ctx.beginPath();
    for (const { start, end } of con) { ctx.moveTo(pts[start].x * W, pts[start].y * H); ctx.lineTo(pts[end].x * W, pts[end].y * H); }
    ctx.stroke();
    ctx.fillStyle = color;
    for (const p of pts) { ctx.beginPath(); ctx.arc(p.x * W, p.y * H, rad, 0, 2 * Math.PI); ctx.fill(); }
  };
  if (r.poseLandmarks?.[0]) trazo(r.poseLandmarks[0].slice(0, 25), POSE_CON, "rgba(255,255,255,.85)", W / 260);
  if (r.leftHandLandmarks?.[0]) trazo(r.leftHandLandmarks[0], HAND_CON, "#22d3ee", W / 320);
  if (r.rightHandLandmarks?.[0]) trazo(r.rightHandLandmarks[0], HAND_CON, "#f472b6", W / 320);
}

// ---------------- Segmentación de señas en el flujo ----------------
const aArr = (lms, k) => { const a = new Float64Array(2 * k); for (let i = 0; i < k; i++) { a[2 * i] = lms[i].x; a[2 * i + 1] = lms[i].y; } return a; };
let previo = [], grabando = null;

function manoActiva(mano, pose) {
  if (!mano) return false;
  if (!pose) return true;
  const caderaY = (pose[23].y + pose[24].y) / 2;
  return mano[0].y < caderaY;          // mano bajo la cintura = en reposo
}

function alFrame(r, t) {
  const pose = r.poseLandmarks?.[0], lh = r.leftHandLandmarks?.[0], rh = r.rightHandLandmarks?.[0];
  const frame = { pose: pose ? aArr(pose, 25) : null, lh: lh ? aArr(lh, 21) : null, rh: rh ? aArr(rh, 21) : null };
  const activo = manoActiva(lh, pose) || manoActiva(rh, pose);

  if (!grabando) {
    previo.push(frame); if (previo.length > MARGEN) previo.shift();
    if (activo) { grabando = { frames: [...previo], inicio: t, ultimoActivo: t, idxUltimo: previo.length - 1, nActivos: 1 }; previo = []; }
    else return;
  } else {
    grabando.frames.push(frame);
    if (activo) { grabando.ultimoActivo = t; grabando.idxUltimo = grabando.frames.length - 1; grabando.nActivos++; }
  }
  estado(`Grabando seña · ${grabando.frames.length} frames`, "rec");
  if (t - grabando.ultimoActivo >= PAUSA_FIN_S || t - grabando.inicio >= MAX_SENA_S) cerrarSena();
}

function cerrarSena() {
  if (!grabando) return;
  const g = grabando; grabando = null;
  estado("Esperando seña", "espera");
  if (g.nActivos < MIN_ACTIVO) return;                     // movimiento demasiado corto: se ignora
  const frames = g.frames.slice(0, g.idxUltimo + MARGEN + 1);
  const red = redes[selModelo.value];
  const res = procesar(frames, video.videoWidth / video.videoHeight, red.T);
  if (!res) return;
  const p = red.predict(res.X);
  dibujarProbs(p);
  agregarDeteccion(p, red.tipo);
}

// ---------------- Bucle de captura ----------------
let ultimoT = -1, nFps = 0, t0Fps = performance.now();
function detectar(tSena) {
  const ahora = performance.now();
  const r = holistic.detectForVideo(video, ahora);
  dibujar(r);
  alFrame(r, tSena ?? ahora / 1000);
  nFps++;
  if (ahora - t0Fps > 1000) { fpsEl.textContent = `${(nFps * 1000 / (ahora - t0Fps)).toFixed(0)} fps`; nFps = 0; t0Fps = ahora; }
}

// Cámara: tiempo real, se procesa cada frame nuevo que llega
function procesarCamara() {
  if (!corriendo) return;
  if (video.readyState >= 2 && video.currentTime !== ultimoT) { ultimoT = video.currentTime; detectar(); }
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(procesarCamara);
  else requestAnimationFrame(procesarCamara);
}

// Archivo: se recorre frame a frame (a 30 fps) buscando cada instante; no se pierde ninguno aunque la PC sea lenta
const PASO_ARCHIVO_S = 1 / 30;
async function procesarArchivo() {
  video.pause();
  for (let t = 0; t < video.duration && corriendo; t += PASO_ARCHIVO_S) {
    await new Promise((ok) => {
      const limite = setTimeout(ok, 2000);              // nunca quedarse colgado esperando un frame
      video.addEventListener("seeked", () => { clearTimeout(limite); ok(); }, { once: true });
      video.currentTime = t;
    });
    detectar(t);                                   // el tiempo de la seña es el del video
    await new Promise((ok) => setTimeout(ok, 0));   // deja respirar a la interfaz
  }
  if (corriendo) {
    cerrarSena(); detener(); estado("Video terminado", "espera");
    if (colaPrueba.length) iniciar(colaPrueba.shift());
  }
}

async function iniciar(srcUrl) {
  detener();
  try {
    if (esCamara()) {
      const frontal = selFuente.value === "camara_frontal";
      // 640x480: suficiente para Holistic y bastante más rápido que resoluciones mayores (importante en celulares)
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: frontal ? "user" : "environment" }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      video.srcObject = stream; video.loop = false;
      wrap.classList.toggle("espejo", frontal);           // vista espejo solo con la frontal (no afecta al modelo)
      await video.play();
    } else {
      // Se carga el video entero en memoria (blob) para poder buscar cualquier frame aunque el servidor no admita rangos
      if (!srcUrl.startsWith("blob:")) srcUrl = URL.createObjectURL(await (await fetch(srcUrl)).blob());
      video.srcObject = null; video.src = srcUrl; video.loop = false;
      wrap.classList.remove("espejo");
      if (video.readyState < 1) await new Promise((ok, err) => { video.onloadedmetadata = ok; video.onerror = () => err(new Error("formato de video no soportado")); });
    }
  } catch (e) {
    estado(esCamara() ? "No se pudo abrir la cámara" : "No se pudo abrir el video", "espera");
    vacio.textContent = String(e.message || e); vacio.hidden = false;
    return;
  }
  vacio.hidden = true;
  corriendo = true; previo = []; grabando = null; ultimoT = -1;
  btnIniciar.textContent = "Detener";
  estado("Esperando seña", "espera");
  if (esCamara()) procesarCamara(); else procesarArchivo();
}

function esCamara() { return selFuente.value.startsWith("camara"); }

function detener() {
  if (corriendo) cerrarSena();
  corriendo = false;
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.pause();
  btnIniciar.textContent = "Iniciar";
  fpsEl.textContent = "";
  if (holistic) estado("Inactivo", "espera");
}

// ---------------- Eventos ----------------
btnIniciar.addEventListener("click", () => {
  if (corriendo) { detener(); return; }
  if (selFuente.value === "archivo") inpArchivo.click(); else iniciar();
});
inpArchivo.addEventListener("change", () => {
  const f = inpArchivo.files[0];
  if (f) iniciar(URL.createObjectURL(f));
  inpArchivo.value = "";
});
selFuente.addEventListener("change", () => {
  if (corriendo) detener();
  vacio.innerHTML = `<span>${esCamara() ? "Pulsa <b>Iniciar</b> para encender la cámara" : "Pulsa <b>Iniciar</b> y elige un video"}</span>`;
  vacio.hidden = false; ctx.clearRect(0, 0, lienzo.width, lienzo.height);
});
selModelo.addEventListener("change", actualizarInfoModelo);
umbral.addEventListener("input", actualizarUmbral);
btnLimpiar.addEventListener("click", () => { lista.innerHTML = ""; contador = 0; dibujarProbs(null); });

cargar().catch((e) => { console.error(e); estado("Error al cargar: " + (e.message || e), "espera"); });
