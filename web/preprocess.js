// Image preprocessing and fundus input check for the in-browser demo. Author: Sanchita Sunil
//
// A port of odir/preprocess.py and odir/fundus_check.py. The model is sensitive to small pixel
// differences (see the README), so the OpenCV steps are reproduced closely: INTER_AREA resizing with
// OpenCV's area weights, the fixed-point 5x5 Gaussian blur, 8-connected components, and a JPEG q95
// round-trip through the browser's libjpeg-turbo encoder.
//
// Images are plain objects {w, h, data} with data a Uint8Array of packed RGB.

export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];

export const THRESHOLDS = {
  corner_max: 40.0,
  fov_min: 0.18,
  fov_max: 0.97,
  fill_min: 0.5,
  red_frac_min: 0.33,
  rb_ratio_min: 1.05,
};

// Python's round(): halves go to the even neighbour.
function pyRound(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// ---------------------------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------------------------
export function fromImageData(id) {
  const n = id.width * id.height;
  const out = new Uint8Array(n * 3);
  const s = id.data;
  for (let i = 0; i < n; i++) {
    out[3 * i] = s[4 * i];
    out[3 * i + 1] = s[4 * i + 1];
    out[3 * i + 2] = s[4 * i + 2];
  }
  return { w: id.width, h: id.height, data: out };
}

export function toImageData(img) {
  const n = img.w * img.h;
  const rgba = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    rgba[4 * i] = img.data[3 * i];
    rgba[4 * i + 1] = img.data[3 * i + 1];
    rgba[4 * i + 2] = img.data[3 * i + 2];
    rgba[4 * i + 3] = 255;
  }
  return new ImageData(rgba, img.w, img.h);
}

function makeCanvas(w, h) {
  if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(w, h);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

// Decode a File/Blob into RGB without colour management (like PIL / OpenCV).
export async function decodeImage(blob) {
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = makeCanvas(bmp.width, bmp.height);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0);
  bmp.close?.();
  return fromImageData(ctx.getImageData(0, 0, c.width, c.height));
}

// ---------------------------------------------------------------------------------------------
// Resizing (cv2.INTER_AREA when shrinking, bilinear when enlarging)
// ---------------------------------------------------------------------------------------------
// OpenCV's computeResizeAreaTab: for each output index, the source indices and their weights.
function areaTab(ssize, dsize, scale) {
  const tab = [];
  for (let dx = 0; dx < dsize; dx++) {
    const fsx1 = dx * scale;
    const fsx2 = fsx1 + scale;
    const cellWidth = Math.min(scale, ssize - fsx1);
    let sx1 = Math.ceil(fsx1);
    let sx2 = Math.floor(fsx2);
    sx2 = Math.min(sx2, ssize - 1);
    sx1 = Math.min(sx1, sx2);
    const items = [];
    if (sx1 - fsx1 > 1e-3) items.push([sx1 - 1, (sx1 - fsx1) / cellWidth]);
    for (let sx = sx1; sx < sx2; sx++) items.push([sx, 1 / cellWidth]);
    if (fsx2 - sx2 > 1e-3) items.push([sx2, Math.min(Math.min(fsx2 - sx2, 1), cellWidth) / cellWidth]);
    tab.push(items);
  }
  return tab;
}

function resizeAreaDown(img, dw, dh, scaleX, scaleY) {
  const { w, h, data } = img;
  const xt = areaTab(w, dw, scaleX);
  const yt = areaTab(h, dh, scaleY);
  const rows = new Float32Array(h * dw * 3); // horizontal pass
  for (let y = 0; y < h; y++) {
    const so = y * w * 3;
    const ro = y * dw * 3;
    for (let dx = 0; dx < dw; dx++) {
      let r = 0, g = 0, b = 0;
      for (const [sx, wt] of xt[dx]) {
        const i = so + sx * 3;
        r += data[i] * wt;
        g += data[i + 1] * wt;
        b += data[i + 2] * wt;
      }
      rows[ro + dx * 3] = r;
      rows[ro + dx * 3 + 1] = g;
      rows[ro + dx * 3 + 2] = b;
    }
  }
  const out = new Uint8Array(dw * dh * 3);
  for (let dy = 0; dy < dh; dy++) {
    const oo = dy * dw * 3;
    for (let k = 0; k < dw * 3; k++) {
      let s = 0;
      for (const [sy, wt] of yt[dy]) s += rows[sy * dw * 3 + k] * wt;
      out[oo + k] = Math.max(0, Math.min(255, Math.round(s)));
    }
  }
  return { w: dw, h: dh, data: out };
}

function resizeBilinear(img, dw, dh) {
  const { w, h, data } = img;
  const out = new Uint8Array(dw * dh * 3);
  const sx = w / dw, sy = h / dh;
  for (let y = 0; y < dh; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    fy = Math.max(0, Math.min(h - 1, fy));
    const y0 = Math.floor(fy), y1 = Math.min(h - 1, y0 + 1), ay = fy - y0;
    for (let x = 0; x < dw; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      fx = Math.max(0, Math.min(w - 1, fx));
      const x0 = Math.floor(fx), x1 = Math.min(w - 1, x0 + 1), ax = fx - x0;
      for (let c = 0; c < 3; c++) {
        const v =
          (1 - ay) * ((1 - ax) * data[(y0 * w + x0) * 3 + c] + ax * data[(y0 * w + x1) * 3 + c]) +
          ay * ((1 - ax) * data[(y1 * w + x0) * 3 + c] + ax * data[(y1 * w + x1) * 3 + c]);
        out[(y * dw + x) * 3 + c] = Math.round(v);
      }
    }
  }
  return { w: dw, h: dh, data: out };
}

// cv2.resize(img, None, fx=f, fy=f, interpolation=INTER_AREA)
function resizeByFactor(img, f) {
  const dw = pyRound(img.w * f), dh = pyRound(img.h * f);
  return f < 1 ? resizeAreaDown(img, dw, dh, 1 / f, 1 / f) : resizeBilinear(img, dw, dh);
}

// cv2.resize(img, (dw, dh), interpolation=INTER_AREA)
function resizeTo(img, dw, dh) {
  if (dw === img.w && dh === img.h) return img;
  if (dw <= img.w && dh <= img.h) return resizeAreaDown(img, dw, dh, img.w / dw, img.h / dh);
  return resizeBilinear(img, dw, dh);
}

// ---------------------------------------------------------------------------------------------
// Field-of-view mask (fundus_mask_small)
// ---------------------------------------------------------------------------------------------
// cv2.GaussianBlur(gray, (5, 5), 0) on uint8: kernel [1 4 6 4 1]/16, exact fixed-point, BORDER_REFLECT_101.
function gaussian5(src, w, h) {
  const k = [1, 4, 6, 4, 1];
  const refl = (i, n) => (n === 1 ? 0 : i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
  const tmp = new Int32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = -2; j <= 2; j++) s += k[j + 2] * src[y * w + refl(x + j, w)];
      tmp[y * w + x] = s;
    }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let j = -2; j <= 2; j++) s += k[j + 2] * tmp[refl(y + j, h) * w + x];
      out[y * w + x] = (s + 128) >> 8;
    }
  return out;
}

// Largest 8-connected component of the bright region. Returns {mask, w, h, scale, area}.
export function fundusMaskSmall(img, thresh = 15, maxSide = 512) {
  const scale = Math.min(1, maxSide / Math.max(img.w, img.h));
  const small = scale < 1 ? resizeByFactor(img, scale) : img;
  const { w, h, data } = small;
  const mx = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) mx[i] = Math.max(data[3 * i], data[3 * i + 1], data[3 * i + 2]);
  const gray = gaussian5(mx, w, h);
  const lab = new Int32Array(w * h);
  const stack = new Int32Array(w * h);
  let best = 0, bestArea = 0, next = 0;
  for (let i = 0; i < w * h; i++) {
    if (gray[i] <= thresh || lab[i]) continue;
    next++;
    let area = 0, sp = 0;
    stack[sp++] = i;
    lab[i] = next;
    while (sp) {
      const p = stack[--sp];
      area++;
      const px = p % w, py = (p - px) / w;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const qx = px + dx, qy = py + dy;
          if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
          const q = qy * w + qx;
          if (!lab[q] && gray[q] > thresh) {
            lab[q] = next;
            stack[sp++] = q;
          }
        }
    }
    if (area > bestArea) {
      bestArea = area;
      best = next;
    }
  }
  const mask = new Uint8Array(w * h);
  if (best) for (let i = 0; i < w * h; i++) mask[i] = lab[i] === best ? 1 : 0;
  return { mask, w, h, scale, area: bestArea, small };
}

// ---------------------------------------------------------------------------------------------
// Model preprocessing (crop_fundus, to_left_orientation, jpeg_roundtrip, normalize)
// ---------------------------------------------------------------------------------------------
export function cropFundus(img, size) {
  const m = fundusMaskSmall(img);
  let src = img;
  if (m.area > 100) {
    let x0 = m.w, y0 = m.h, x1 = -1, y1 = -1;
    for (let y = 0; y < m.h; y++)
      for (let x = 0; x < m.w; x++)
        if (m.mask[y * m.w + x]) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
    const bx = x0, by = y0, bw = x1 - x0 + 1, bh = y1 - y0 + 1; // cv2.boundingRect
    const cx0 = Math.trunc(bx / m.scale), cy0 = Math.trunc(by / m.scale);
    const cx1 = Math.min(img.w, Math.ceil((bx + bw) / m.scale));
    const cy1 = Math.min(img.h, Math.ceil((by + bh) / m.scale));
    src = crop(img, cx0, cy0, cx1, cy1);
  }
  const f = size / Math.max(src.w, src.h);
  const nh = Math.max(1, pyRound(src.h * f)), nw = Math.max(1, pyRound(src.w * f));
  const r = resizeTo(src, nw, nh);
  const out = new Uint8Array(size * size * 3);
  const oy = Math.floor((size - nh) / 2), ox = Math.floor((size - nw) / 2);
  for (let y = 0; y < nh; y++) out.set(r.data.subarray(y * nw * 3, (y + 1) * nw * 3), ((oy + y) * size + ox) * 3);
  return { w: size, h: size, data: out };
}

function crop(img, x0, y0, x1, y1) {
  const w = x1 - x0, h = y1 - y0;
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) out.set(img.data.subarray(((y0 + y) * img.w + x0) * 3, ((y0 + y) * img.w + x1) * 3), y * w * 3);
  return { w, h, data: out };
}

export function mirror(img) {
  const { w, h, data } = img;
  const out = new Uint8Array(data.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const s = (y * w + x) * 3, d = (y * w + (w - 1 - x)) * 3;
      out[d] = data[s];
      out[d + 1] = data[s + 1];
      out[d + 2] = data[s + 2];
    }
  return { w, h, data: out };
}

// Encode/decode as JPEG quality 95, like the training cache.
export async function jpegRoundtrip(img, quality = 0.95) {
  const c = makeCanvas(img.w, img.h);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.putImageData(toImageData(img), 0, 0);
  const blob = c.convertToBlob
    ? await c.convertToBlob({ type: "image/jpeg", quality })
    : await new Promise((res) => c.toBlob(res, "image/jpeg", quality));
  return decodeImage(blob);
}

export function normalize(img) {
  const n = img.w * img.h;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++)
    for (let c = 0; c < 3; c++) out[c * n + i] = (img.data[3 * i + c] / 255 - MEAN[c]) / STD[c];
  return out;
}

// Returns {crop (original orientation), input (Float32Array, CHW)}.
export async function prepareEye(img, eye, size) {
  const c = cropFundus(img, size);
  const view = await jpegRoundtrip(eye === "right" ? mirror(c) : c);
  return { crop: c, input: normalize(view) };
}

// ---------------------------------------------------------------------------------------------
// Fundus input check (odir/fundus_check.py)
// ---------------------------------------------------------------------------------------------
function median(arr) {
  const a = Array.from(arr).sort((x, y) => x - y);
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

// Smallest circle containing all points (Welzl, iterative).
function minEnclosingCircle(pts) {
  const p = pts.slice();
  for (let i = p.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [p[i], p[j]] = [p[j], p[i]];
  }
  const inside = (c, q) => Math.hypot(q[0] - c[0], q[1] - c[1]) <= c[2] + 1e-7;
  const two = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.hypot(a[0] - b[0], a[1] - b[1]) / 2];
  const three = (a, b, c) => {
    const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if (Math.abs(d) < 1e-12) {
      const cs = [two(a, b), two(a, c), two(b, c)];
      return cs.reduce((m, x) => (x[2] > m[2] ? x : m));
    }
    const a2 = a[0] ** 2 + a[1] ** 2, b2 = b[0] ** 2 + b[1] ** 2, c2 = c[0] ** 2 + c[1] ** 2;
    const ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d;
    const uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d;
    return [ux, uy, Math.hypot(a[0] - ux, a[1] - uy)];
  };
  let c = [0, 0, -1];
  for (let i = 0; i < p.length; i++) {
    if (c[2] >= 0 && inside(c, p[i])) continue;
    c = [p[i][0], p[i][1], 0];
    for (let j = 0; j < i; j++) {
      if (inside(c, p[j])) continue;
      c = two(p[i], p[j]);
      for (let k = 0; k < j; k++) if (!inside(c, p[k])) c = three(p[i], p[j], p[k]);
    }
  }
  return c;
}

export function fundusFeatures(rgb) {
  const scale = 256 / Math.max(rgb.w, rgb.h);
  const img = scale < 1 ? resizeByFactor(rgb, scale) : rgb;
  const { w, h, data } = img;
  const mx = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) mx[i] = Math.max(data[3 * i], data[3 * i + 1], data[3 * i + 2]);
  const p = Math.max(4, Math.trunc(0.06 * Math.min(h, w)));
  const patch = (x0, y0) => {
    const v = [];
    for (let y = y0; y < y0 + p; y++) for (let x = x0; x < x0 + p; x++) v.push(mx[y * w + x]);
    return median(v);
  };
  const cornerMax = Math.max(patch(0, 0), patch(w - p, 0), patch(0, h - p), patch(w - p, h - p));

  const m = fundusMaskSmall(img, 15, 256);
  const area = m.area;
  const fov = area / (h * w);
  let fill = 0, R = 0, G = 0, B = 0;
  if (area > 0) {
    const pts = [];
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (!m.mask[i]) continue;
        R += data[3 * i];
        G += data[3 * i + 1];
        B += data[3 * i + 2];
        const edge =
          x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
          !m.mask[i - 1] || !m.mask[i + 1] || !m.mask[i - w] || !m.mask[i + w];
        if (edge) pts.push([x, y]);
      }
    R /= area;
    G /= area;
    B /= area;
    const r = minEnclosingCircle(pts)[2];
    fill = area / (Math.PI * r * r + 1e-6);
  }
  return {
    corner_max: cornerMax,
    fov,
    fill,
    red_frac: R / (R + G + B + 1e-6),
    rb_ratio: R / (B + 1e-6),
  };
}

export function checkFundus(rgb, t = THRESHOLDS) {
  const f = fundusFeatures(rgb);
  const reasons = [];
  if (f.corner_max > t.corner_max) reasons.push("no dark border around the image (fundus photos have black corners)");
  if (!(t.fov_min <= f.fov && f.fov <= t.fov_max)) reasons.push("no bright, bounded field of view");
  else if (f.fill < t.fill_min) reasons.push("the bright region is not circular");
  if (f.red_frac < t.red_frac_min || f.rb_ratio < t.rb_ratio_min)
    reasons.push("colours do not match the red/orange profile of a retina");
  return { ok: reasons.length === 0, reasons, features: f };
}

// ---------------------------------------------------------------------------------------------
// Grad-CAM display
// ---------------------------------------------------------------------------------------------
// Upsample an (n x n) map to size x size (bilinear, half-pixel centres like cv2 INTER_LINEAR), scaled to [0, 1].
export function upsampleCam(cam, n, size, flip = false) {
  const out = new Float32Array(size * size);
  const s = n / size;
  let mx = 0;
  for (let y = 0; y < size; y++) {
    let fy = (y + 0.5) * s - 0.5;
    fy = Math.max(0, Math.min(n - 1, fy));
    const y0 = Math.floor(fy), y1 = Math.min(n - 1, y0 + 1), ay = fy - y0;
    for (let x = 0; x < size; x++) {
      let fx = (x + 0.5) * s - 0.5;
      fx = Math.max(0, Math.min(n - 1, fx));
      const x0 = Math.floor(fx), x1 = Math.min(n - 1, x0 + 1), ax = fx - x0;
      const v =
        (1 - ay) * ((1 - ax) * cam[y0 * n + x0] + ax * cam[y0 * n + x1]) +
        ay * ((1 - ax) * cam[y1 * n + x0] + ax * cam[y1 * n + x1]);
      out[y * size + (flip ? size - 1 - x : x)] = v;
      if (v > mx) mx = v;
    }
  }
  if (mx > 0) for (let i = 0; i < out.length; i++) out[i] /= mx;
  return out;
}

function jet(v) {
  const seg = (pts) => {
    for (let i = 1; i < pts.length; i++)
      if (v <= pts[i][0]) {
        const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
        return y0 + ((v - x0) / (x1 - x0)) * (y1 - y0);
      }
    return pts[pts.length - 1][1];
  };
  return [
    seg([[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]]),
    seg([[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]]),
    seg([[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]]),
  ];
}

export function overlayCam(img, cam, alpha = 0.45) {
  const out = new Uint8Array(img.data.length);
  for (let i = 0; i < img.w * img.h; i++) {
    const c = jet(cam[i]);
    for (let k = 0; k < 3; k++) out[3 * i + k] = (1 - alpha) * img.data[3 * i + k] + alpha * 255 * c[k];
  }
  return { w: img.w, h: img.h, data: out };
}
