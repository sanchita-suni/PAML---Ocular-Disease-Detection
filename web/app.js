// In-browser demo: dual-eye retinal disease screening (ODIR-5K). Author: Sanchita Sunil
import * as P from "./preprocess.js";

const params = new URLSearchParams(location.search);
const MODEL_BASE = params.get("model") || "https://huggingface.co/sally77/odir5k-dual-eye-convnext/resolve/main/";
const CACHE_NAME = "odir5k-model-v2-1"; // bump when the published model changes

const CLASS_NAMES = {
  N: "Normal",
  D: "Diabetic retinopathy",
  G: "Glaucoma",
  C: "Cataract",
  A: "Age-related macular degeneration",
  H: "Hypertensive retinopathy",
  M: "Pathological myopia",
  O: "Other diseases / abnormalities",
};

const $ = (id) => document.getElementById(id);
const state = { left: null, right: null, session: null, cfg: null, loading: null, backend: "", last: null };

function setStatus(msg) {
  $("status").textContent = msg;
}
function setProgress(frac) {
  const bar = $("progress");
  if (frac == null) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  bar.firstElementChild.style.width = `${Math.round(frac * 100)}%`;
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

// ---------------------------------------------------------------------------------------------
// Model loading (downloaded once, then kept in the browser's Cache Storage)
// ---------------------------------------------------------------------------------------------
async function fetchCached(url, onProgress) {
  const cache = "caches" in window ? await caches.open(CACHE_NAME).catch(() => null) : null;
  const hit = cache && (await cache.match(url));
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`download failed (${res.status})`);
  const total = +res.headers.get("content-length") || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress?.(got, total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) {
    buf.set(c, o);
    o += c.length;
  }
  if (cache) await cache.put(url, new Response(buf)).catch(() => {});
  return buf;
}

async function waitForOrt() {
  for (let i = 0; i < 200 && !window.ort; i++) await new Promise((r) => setTimeout(r, 50));
  if (!window.ort) throw new Error("ONNX Runtime did not load (check your connection or content blockers)");
  return window.ort;
}

function loadModel() {
  if (state.loading) return state.loading;
  state.loading = (async () => {
    const ort = await waitForOrt();
    const cfg = await (await fetch(MODEL_BASE + "config.json")).json();
    setStatus("Downloading the model (100 MB, first time only)…");
    const bytes = await fetchCached(MODEL_BASE + "model.onnx", (got, total) => {
      if (total) {
        setProgress(got / total);
        setStatus(`Downloading the model: ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB (first time only)…`);
      }
    });
    setProgress(null);
    setStatus("Starting the model…");
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    let session = null;
    if (navigator.gpu && !params.has("cpu")) {
      try {
        if (await navigator.gpu.requestAdapter()) {
          session = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"] });
          state.backend = "GPU (WebGPU)";
        }
      } catch (e) {
        console.warn("WebGPU unavailable, using the CPU", e);
      }
    }
    if (!session) {
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      const t = ort.env.wasm.numThreads;
      state.backend = `CPU (${t} thread${t > 1 ? "s" : ""})`;
    }
    state.session = session;
    state.cfg = cfg;
    setStatus(`Model ready, running on your ${state.backend}.`);
    updateButtons();
  })().catch((e) => {
    state.loading = null;
    setProgress(null);
    setStatus(`Could not load the model: ${e.message}. Reload the page to try again.`);
    throw e;
  });
  return state.loading;
}

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------
async function setImage(eye, blob) {
  const box = document.querySelector(`.drop[data-eye="${eye}"]`);
  const imgEl = box.querySelector("img");
  try {
    const img = await P.decodeImage(blob);
    if (state[eye]?.url) URL.revokeObjectURL(state[eye].url);
    const url = URL.createObjectURL(blob);
    state[eye] = { img, url };
    imgEl.src = url;
    imgEl.alt = `${eye} eye image`;
    imgEl.hidden = false;
    box.classList.add("filled");
  } catch (e) {
    setStatus(`Couldn't read that ${eye}-eye image. Please use a JPEG or PNG file.`);
    return;
  }
  loadModel().catch(() => {});
  updateButtons();
}

function clearAll() {
  for (const eye of ["left", "right"]) {
    if (state[eye]?.url) URL.revokeObjectURL(state[eye].url);
    state[eye] = null;
    const box = document.querySelector(`.drop[data-eye="${eye}"]`);
    box.classList.remove("filled");
    const imgEl = box.querySelector("img");
    imgEl.hidden = true;
    imgEl.removeAttribute("src");
    box.querySelector("input").value = "";
  }
  $("results").hidden = true;
  $("cam-section").hidden = true;
  updateButtons();
}

function updateButtons() {
  $("analyse").disabled = !(state.left && state.right) || state.busy;
}

for (const box of document.querySelectorAll(".drop")) {
  const eye = box.dataset.eye;
  box.querySelector("input").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) setImage(eye, f);
  });
  box.addEventListener("dragover", (e) => {
    e.preventDefault();
    box.classList.add("over");
  });
  box.addEventListener("dragleave", () => box.classList.remove("over"));
  box.addEventListener("drop", (e) => {
    e.preventDefault();
    box.classList.remove("over");
    const f = e.dataTransfer.files[0];
    if (f) setImage(eye, f);
  });
}

$("example").addEventListener("click", async () => {
  setStatus("Loading the example pair…");
  const get = async (n) => (await fetch(`examples/${n}.jpg`)).blob();
  const [l, r] = await Promise.all([get("left"), get("right")]);
  await setImage("left", l);
  await setImage("right", r);
  if (state.session) setStatus(`Model ready, running on your ${state.backend}.`);
});
$("clear").addEventListener("click", clearAll);
$("analyse").addEventListener("click", analyse);
$("cam-class").addEventListener("change", () => drawCams($("cam-class").value));

// ---------------------------------------------------------------------------------------------
// Prediction
// ---------------------------------------------------------------------------------------------
async function analyse() {
  if (!(state.left && state.right)) return;
  state.busy = true;
  updateButtons();
  $("results").hidden = true;
  $("cam-section").hidden = true;
  try {
    setStatus("Checking the images…");
    const reasons = {};
    for (const eye of ["left", "right"]) {
      const chk = P.checkFundus(state[eye].img);
      if (!chk.ok) reasons[eye] = chk.reasons;
    }
    if (Object.keys(reasons).length) {
      showRejection(reasons);
      setStatus("");
      return;
    }
    if (!state.session) setStatus("Waiting for the model to finish loading…");
    await loadModel();
    const size = state.cfg.img_size;
    setStatus("Preparing the images…");
    const L = await P.prepareEye(state.left.img, "left", size);
    const R = await P.prepareEye(state.right.img, "right", size);
    setStatus(`Running the model on your ${state.backend}…`);
    const t0 = performance.now();
    const ort = window.ort;
    const out = await state.session.run({
      left: new ort.Tensor("float32", L.input, [1, 3, size, size]),
      right: new ort.Tensor("float32", R.input, [1, 3, size, size]),
    });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    const probs = Array.from(out.probs.data);
    const classes = state.cfg.classes;
    const thr = state.cfg.thresholds;
    const p = Object.fromEntries(classes.map((c, i) => [c, probs[i]]));
    const t = Object.fromEntries(classes.map((c, i) => [c, thr[i]]));
    const y = Object.fromEntries(classes.map((c) => [c, p[c] > t[c]]));
    const detected = classes.filter((c) => y[c]).sort((a, b) => p[b] - p[a]);
    state.last = { p, t, y, detected, classes, cams: out.cams.data, camN: out.cams.dims[2], crops: { left: L.crop, right: R.crop } };
    window.__lastResult = { probabilities: p, detected };
    showResults();
    setStatus(`Done in ${secs} s on your ${state.backend}.`);
  } catch (e) {
    console.error(e);
    setStatus(`Something went wrong: ${e.message}`);
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function showRejection(reasons) {
  const items = Object.entries(reasons)
    .map(([eye, why]) => `<li><strong>${eye === "left" ? "Left" : "Right"} image:</strong> ${esc(why.join("; "))}</li>`)
    .join("");
  const el = $("results");
  el.innerHTML = `<div class="banner err" role="alert">
      <p style="margin:0;font-size:1.1rem"><strong>No prediction: this doesn't look like a retinal fundus photograph.</strong></p>
      <ul>${items}</ul>
      <p style="margin:0">Please use colour fundus photos of the left and right eye. This check is a simple heuristic and can be wrong.</p>
    </div>`;
  el.hidden = false;
  window.__lastResult = { rejected: true, reasons };
}

function showResults() {
  const { p, t, y, detected, classes } = state.last;
  const diseases = detected.filter((c) => c !== "N");
  let summary;
  if (diseases.length) {
    const names = diseases.map((c) => esc(CLASS_NAMES[c])).join(", ");
    const extra = y.N ? " (Normal is also above its threshold, so this result is ambiguous)" : "";
    summary = `Predicted condition(s): <strong>${names}</strong>${extra}`;
  } else if (y.N) {
    summary = "Result: <strong>Normal</strong>. Only the Normal class is above its threshold.";
  } else {
    summary = "Result: <strong>Normal</strong>. No disease class is above its threshold.";
  }
  const rows = [...classes]
    .sort((a, b) => p[b] - p[a])
    .map((c) => {
      const pct = Math.round(100 * p[c]);
      const tpct = Math.round(100 * t[c]);
      const status = y[c] ? '<span class="hit">Above threshold</span>' : '<span class="off">Below threshold</span>';
      return `<div class="row">
        <div class="row-top"><span><strong>${esc(CLASS_NAMES[c])}</strong> (${c})</span>
          <span>${pct}% · threshold ${tpct}% · ${status}</span></div>
        <div class="bar" role="img" aria-label="${esc(CLASS_NAMES[c])}: ${pct} percent, threshold ${tpct} percent">
          <div class="fill${y[c] ? " hit" : ""}" style="width:${Math.max(pct, 1)}%"></div>
          <div class="tick" style="left:${tpct}%"></div>
        </div></div>`;
    })
    .join("");
  const el = $("results");
  el.innerHTML = `<h2 class="visually-hidden">Result</h2>
    <p class="summary">${summary}</p>
    <p class="muted">Bars show the model's probability for each class. The tick marks that class's decision threshold.</p>
    ${rows}
    <div class="banner warn result-note"><strong>Research demo, not a medical device, not for diagnosis.</strong></div>`;
  el.hidden = false;

  // Grad-CAM: the most likely detected disease, else the most likely class.
  const target = diseases[0] || [...classes].sort((a, b) => p[b] - p[a])[0];
  const sel = $("cam-class");
  sel.innerHTML = [...classes]
    .sort((a, b) => p[b] - p[a])
    .map((c) => `<option value="${c}"${c === target ? " selected" : ""}>${esc(CLASS_NAMES[c])} (${c})</option>`)
    .join("");
  $("cam-section").hidden = false;
  drawCams(target);
}

function drawCams(code) {
  const { classes, cams, camN, crops } = state.last;
  const k = classes.indexOf(code);
  const n2 = camN * camN;
  for (const [e, eye] of ["left", "right"].entries()) {
    const off = (k * 2 + e) * n2;
    const cam = cams.subarray(off, off + n2);
    const crop = crops[eye];
    // the model saw the right eye mirrored: flip its map back onto the original-orientation crop
    const up = P.upsampleCam(cam, camN, crop.w, eye === "right");
    const ov = P.overlayCam(crop, up);
    const canvas = $(`cam-${eye}`);
    canvas.width = crop.w;
    canvas.height = crop.h;
    canvas.getContext("2d").putImageData(P.toImageData(ov), 0, 0);
    canvas.setAttribute("aria-label", `Grad-CAM heatmap for ${CLASS_NAMES[code]}, ${eye} eye`);
    canvas.setAttribute("role", "img");
  }
}

updateButtons();
