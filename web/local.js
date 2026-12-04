/* Apollon in the browser: the server's /api/meta and /api/predict, answered locally with onnxruntime-web.
 *
 * Loaded before server/static/app.js, which stays unchanged: this file wraps window.fetch so that
 *   GET  /api/meta     -> meta.json (built by scripts/build_static_space.py with server.app.build_meta)
 *   POST /api/predict  -> the same JSON as server/app.py, computed here: the photo never leaves the device.
 *
 * Pipeline, a port of apollon.runtime (Python) and covered by a parity check against it:
 *   YuNet (OpenCV's decode + NMS) -> 5-point similarity alignment (256, bilinear, reflect-101 border) -> full and
 *   face-only views, 224 center crop -> model -> softmax(logits / T) -> class-conditional conformal sets.
 * Constants that must match Python exactly (landmark template, face ellipse, temperatures, per-class conformal
 * thresholds) come precomputed in runtime.json.
 *
 * Configuration: window.APOLLON_STATIC = { base, model, modelMB } (see build_static_space.py).
 */
"use strict";
(() => {
  const CFG = window.APOLLON_STATIC;
  const ort = window.ort;
  const realFetch = window.fetch.bind(window);
  const MAX_FACES = 5;
  const CACHE = "apollon-model-v1";
  let RT = null, META = null, DET = null, NET = null, netLoading = null, backend = "";

  /* ---------------------------------------------------------------- first-run setup UI */
  // Friendly progress instead of file sizes: the line changes as the bar fills.
  const LINES = ["Getting everything ready…", "Setting things up…", "Warming up the face reader…", "Unrolling the world map…"];
  const el = (id) => document.getElementById(id);
  const landing = (msg) => { const e = el("local-status"); if (e) e.textContent = msg; };
  function setup(title, frac) { // frac in [0, 1], or null for "busy" (no known progress); title null = done
    const box = el("local-setup"), loading = el("loading");
    if (!box) return;
    box.hidden = title === null;
    loading?.classList.toggle("local-busy", title !== null);
    if (title === null) return;
    el("local-setup-title").textContent = title;
    el("local-bar").parentElement.classList.toggle("busy", frac === null);
    el("local-bar").style.width = frac === null ? "" : `${Math.round(100 * frac)}%`;
  }

  /* ---------------------------------------------------------------- loading */
  async function runtime() {
    if (!RT) RT = await realFetch(CFG.base + "runtime.json").then((r) => r.json());
    return RT;
  }

  async function download(url, mb) {
    let cache = null;
    try { cache = await caches.open(CACHE); } catch { /* no Cache Storage (e.g. private mode): plain download */ }
    const hit = cache && (await cache.match(url));
    if (hit) { setup("Starting up…", null); return new Uint8Array(await hit.arrayBuffer()); }
    setup(LINES[0], 0);
    const r = await realFetch(url, { mode: "cors" });
    if (!r.ok || !r.body) throw new Error("Setting up didn't work. Please check your connection and try again.");
    const length = Number(r.headers.get("content-length")) || 0, total = length || mb * 1e6;
    // one preallocated buffer: a 600 MB Blob can fail to read back (NotReadableError) in some browsers
    let buf = new Uint8Array(length || total * 1.05), got = 0, last = 0;
    const reader = r.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > buf.length) { const b = new Uint8Array(2 * (got + value.length)); b.set(buf.subarray(0, got)); buf = b; }
      buf.set(value, got); got += value.length;
      if (got - last > 2e6) {
        last = got;
        const f = Math.min(1, got / total);
        setup(LINES[Math.min(LINES.length - 1, Math.floor(f * LINES.length))], 0.95 * f); // the last 5%: starting up
      }
    }
    if (got !== buf.length) buf = buf.slice(0, got);
    // best effort (a private window may lack the quota); the next visit then sets up again
    if (cache) cache.put(url, new Response(buf)).catch((e) => console.warn("apollon: model not cached", e));
    return buf;
  }

  async function webgpuOk() {
    try { return !!(navigator.gpu && (await navigator.gpu.requestAdapter())); } catch { return false; }
  }

  async function sessions() {
    if (NET) return;
    if (!netLoading) netLoading = (async () => {
      const rt = await runtime();
      ort.env.wasm.wasmPaths = CFG.base + "ort/";
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
      DET = await ort.InferenceSession.create(CFG.base + rt.detector.file, { executionProviders: ["wasm"] });
      const bytes = await download(CFG.model, CFG.modelMB);
      setup("Almost there…", null);
      const opts = { graphOptimizationLevel: "all" };
      if (await webgpuOk()) {
        try { NET = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["webgpu"] }); backend = "webgpu"; }
        catch (e) { console.warn("WebGPU failed, falling back to WASM", e); }
      }
      if (!NET) { NET = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["wasm"] }); backend = "wasm"; }
      console.info(`apollon: model on ${backend}` + (backend === "wasm" ? `, ${ort.env.wasm.numThreads} thread(s)` : ""));
      setup(null);
      landing(backend === "webgpu" ? "All set. Next time it starts right away."
        : "All set. This browser can't use the graphics card here, so each photo takes a little longer.");
    })().catch((e) => { netLoading = null; setup(null); throw e; });
    await netLoading;
  }

  /* ---------------------------------------------------------------- image helpers */
  function canvas(w, h) {
    const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
    return [c, c.getContext("2d", { willReadFrequently: true })];
  }

  function pixels(bmp, w, h) {
    const [, ctx] = canvas(w, h);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bmp, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h); // RGBA
  }

  /* ---------------------------------------------------------------- detection (YuNet, OpenCV's decode) */
  async function detect(bmp) {
    const d = RT.detector, w = bmp.width, h = bmp.height;
    const scale = Math.min(d.max_side / Math.max(h, w), Math.max(1, d.min_side / Math.min(h, w)));
    const sw = Math.abs(scale - 1) > 1e-3 ? Math.round(w * scale) : w, sh = Math.abs(scale - 1) > 1e-3 ? Math.round(h * scale) : h;
    const img = pixels(bmp, sw, sh).data;
    const pw = Math.floor((sw - 1) / 32) * 32 + 32, ph = Math.floor((sh - 1) / 32) * 32 + 32;
    const x = new Float32Array(3 * ph * pw), plane = ph * pw; // BGR, 0..255, zero padding right/bottom
    for (let yy = 0; yy < sh; yy++) for (let xx = 0; xx < sw; xx++) {
      const i = (yy * sw + xx) * 4, o = yy * pw + xx;
      x[o] = img[i + 2]; x[plane + o] = img[i + 1]; x[2 * plane + o] = img[i];
    }
    const out = await DET.run({ [DET.inputNames[0]]: new ort.Tensor("float32", x, [1, 3, ph, pw]) });
    const cand = [];
    for (const s of [8, 16, 32]) {
      const cols = pw / s, rows = ph / s;
      const cls = out[`cls_${s}`].data, obj = out[`obj_${s}`].data, bb = out[`bbox_${s}`].data, kp = out[`kps_${s}`].data;
      for (let idx = 0; idx < rows * cols; idx++) {
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[idx])) * Math.min(1, Math.max(0, obj[idx])));
        if (score < d.score_threshold) continue;
        const r = Math.floor(idx / cols), c = idx % cols;
        const cx = (c + bb[idx * 4]) * s, cy = (r + bb[idx * 4 + 1]) * s;
        const bw = Math.exp(bb[idx * 4 + 2]) * s, bh = Math.exp(bb[idx * 4 + 3]) * s;
        const lm = [];
        for (let k = 0; k < 5; k++) lm.push([(kp[idx * 10 + 2 * k] + c) * s, (kp[idx * 10 + 2 * k + 1] + r) * s]);
        cand.push({ box: [cx - bw / 2, cy - bh / 2, bw, bh], lm, score });
      }
    }
    cand.sort((a, b) => b.score - a.score);
    const keep = [];
    const iou = (a, b) => {
      const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
      const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
      const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
      return inter / (a[2] * a[3] + b[2] * b[3] - inter);
    };
    for (const f of cand) if (keep.every((k) => iou(k.box, f.box) <= d.nms_threshold)) keep.push(f);
    return keep.map((f) => ({ box: f.box.map((v) => v / scale), lm: f.lm.map(([a, b]) => [a / scale, b / scale]), score: f.score }));
  }

  /* ---------------------------------------------------------------- alignment */
  function similarity(src, dst) { // least-squares similarity src -> dst (Umeyama, no reflection), 2x3
    const n = src.length, ms = [0, 0], md = [0, 0];
    for (let i = 0; i < n; i++) { ms[0] += src[i][0] / n; ms[1] += src[i][1] / n; md[0] += dst[i][0] / n; md[1] += dst[i][1] / n; }
    let vs = 0, c00 = 0, c01 = 0, c10 = 0, c11 = 0;
    for (let i = 0; i < n; i++) {
      const sx = src[i][0] - ms[0], sy = src[i][1] - ms[1], dx = dst[i][0] - md[0], dy = dst[i][1] - md[1];
      vs += (sx * sx + sy * sy) / n; c00 += dx * sx / n; c01 += dx * sy / n; c10 += dy * sx / n; c11 += dy * sy / n;
    }
    const a = (c00 + c11) / vs, b = (c10 - c01) / vs;
    return [a, -b, md[0] - (a * ms[0] - b * ms[1]), b, a, md[1] - (b * ms[0] + a * ms[1])];
  }

  const reflect101 = (i, n) => { // OpenCV BORDER_REFLECT_101
    if (n === 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
  };

  function warp(img, m, size) { // cv2.warpAffine(INTER_LINEAR, BORDER_REFLECT_101) on RGBA -> RGB uint8 (size, size, 3)
    const det = m[0] * m[4] - m[1] * m[3];
    const ia = m[4] / det, ib = -m[1] / det, id = -m[3] / det, ie = m[0] / det;
    const ic = -(ia * m[2] + ib * m[5]), iff = -(id * m[2] + ie * m[5]);
    const { data, width: W, height: H } = img, out = new Uint8Array(size * size * 3);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      // OpenCV's fixed point (imgwarp.cpp): row and column terms rounded separately to 1/1024, then source
      // coordinates on a 1/32 grid, 15-bit bilinear weights, rounded result
      const X = (Math.round((ib * y + ic) * 1024) + 16 + Math.round(ia * x * 1024)) >> 5;
      const Y = (Math.round((ie * y + iff) * 1024) + 16 + Math.round(id * x * 1024)) >> 5;
      const x0 = X >> 5, y0 = Y >> 5, fx = X & 31, fy = Y & 31;
      const w00 = (32 - fy) * (32 - fx) * 32, w01 = (32 - fy) * fx * 32, w10 = fy * (32 - fx) * 32, w11 = fy * fx * 32;
      const xa = reflect101(x0, W), xb = reflect101(x0 + 1, W), ya = reflect101(y0, H), yb = reflect101(y0 + 1, H);
      const p00 = (ya * W + xa) * 4, p01 = (ya * W + xb) * 4, p10 = (yb * W + xa) * 4, p11 = (yb * W + xb) * 4;
      const o = (y * size + x) * 3;
      for (let k = 0; k < 3; k++) {
        const v = data[p00 + k] * w00 + data[p01 + k] * w01 + data[p10 + k] * w10 + data[p11 + k] * w11;
        out[o + k] = Math.min(255, Math.max(0, (v + 16384) >> 15));
      }
    }
    return out;
  }

  let MASK = null;
  function faceMask() { // the fixed inner-face ellipse (apollon.faces.mask.face_ellipse), as in Python
    if (MASK) return MASK;
    const { cx, cy, ax, ay, size, count } = RT.mask;
    MASK = new Uint8Array(size * size);
    let n = 0;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const v = ((x - cx) / ax) ** 2 + ((y - cy) / ay) ** 2 <= 1;
      MASK[y * size + x] = v; n += v;
    }
    if (n !== count) console.warn(`face mask: ${n} pixels, Python has ${count}`);
    return MASK;
  }

  function views(aligned) { // N x (S, S, 3) uint8 -> (2N, 3, C, C) float32 in [0, 1]: N full, then N face-only
    const { size: S, crop: C, gray } = RT.input, o = (S - C) >> 1, n = aligned.length, mask = faceMask();
    const x = new Float32Array(2 * n * 3 * C * C), g = gray / 255, plane = C * C;
    aligned.forEach((a, i) => {
      const f = i * 3 * plane, fo = (n + i) * 3 * plane;
      for (let y = 0; y < C; y++) for (let xx = 0; xx < C; xx++) {
        const si = (y + o) * S + (xx + o), p = y * C + xx, inFace = mask[si];
        for (let k = 0; k < 3; k++) {
          const v = a[si * 3 + k] / 255;
          x[f + k * plane + p] = v;
          x[fo + k * plane + p] = inFace ? v : g;
        }
      }
    });
    return x;
  }

  /* ---------------------------------------------------------------- calibration */
  function softmaxT(z, t) {
    let m = -Infinity;
    for (const v of z) m = Math.max(m, v / t);
    const e = z.map((v) => Math.exp(v / t - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  function confSet(p, c) { // class-conditional conformal set, never empty (falls back to the top-1 class)
    let score;
    if (c.method === "lac") score = p.map((v) => 1 - v);
    else { // aps: mass of the classes at least as likely
      const order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]);
      score = new Array(p.length); let cs = 0;
      for (const i of order) { cs += p[i]; score[i] = cs; }
    }
    const set = [];
    score.forEach((s, i) => { if (s <= c.thresholds[i] + 1e-12) set.push(i); });
    if (!set.length) set.push(p.indexOf(Math.max(...p)));
    return set;
  }

  function agePoint(p, edges) { // median of the (uncalibrated) age distribution, spread evenly within bins
    let cdf = 0, j = 0;
    const c = p.map((v) => (cdf += v));
    while (j < p.length - 1 && c[j] < 0.5) j++;
    const below = j > 0 ? c[j - 1] : 0;
    const frac = Math.min(1, Math.max(0, (0.5 - below) / Math.max(p[j], 1e-12)));
    return edges[j] + frac * (edges[j + 1] - edges[j]);
  }

  const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;
  const head = (p, set, d) => ({ p: p.map((v) => round(v, d)), set });

  function avatar(rgb) { // the full view, 160 px, as the server's JPEG data URL
    const { size: S, crop: C } = RT.input, o = (S - C) >> 1;
    const [c1, x1] = canvas(C, C), im = x1.createImageData(C, C);
    for (let y = 0; y < C; y++) for (let x = 0; x < C; x++) {
      const s = ((y + o) * S + x + o) * 3, d = (y * C + x) * 4;
      im.data[d] = rgb[s]; im.data[d + 1] = rgb[s + 1]; im.data[d + 2] = rgb[s + 2]; im.data[d + 3] = 255;
    }
    x1.putImageData(im, 0, 0);
    const c2 = Object.assign(document.createElement("canvas"), { width: 160, height: 160 }), x2 = c2.getContext("2d");
    x2.imageSmoothingQuality = "high";
    x2.drawImage(c1, 0, 0, 160, 160);
    return c2.toDataURL("image/jpeg", 0.85);
  }

  /* ---------------------------------------------------------------- predict */
  async function predict(blob) {
    let bmp;
    try { bmp = await createImageBitmap(blob); } catch { throw Object.assign(new Error("Could not read this image. Please upload a JPEG, PNG or WebP photo."), { status: 415 }); }
    await sessions();
    const t0 = performance.now();
    const faces = (await detect(bmp)).sort((a, b) => Math.sqrt(b.box[2] * b.box[3]) - Math.sqrt(a.box[2] * a.box[3])).slice(0, MAX_FACES);
    const res = { image: { w: bmp.width, h: bmp.height }, faces: [], ms: 0 };
    if (!faces.length) { res.ms = Math.round(performance.now() - t0); return res; }
    const full = pixels(bmp, bmp.width, bmp.height);
    const S = RT.input.size, aligned = faces.map((f) => warp(full, similarity(f.lm, RT.template), S));
    const n = faces.length, C = RT.input.crop;
    const out = await NET.run({ [NET.inputNames[0]]: new ort.Tensor("float32", views(aligned), [2 * n, 3, C, C]) });
    const row = (h, i) => { const k = out[h].dims[1]; return Array.from(out[h].data.subarray(i * k, (i + 1) * k)); };
    faces.forEach((f, i) => {
      const r = {
        box: f.box.map((v) => round(v, 1)), landmarks: f.lm.map((p) => p.map((v) => round(v, 1))), score: round(f.score, 3),
        avatar: avatar(aligned[i]), geo: { faceonly: {}, full: {} }, age_years: null,
      };
      for (const h of RT.heads) {
        if (RT.ff_heads.includes(h)) {
          const z = row(h, i), p = softmaxT(z, RT.temps[h] ?? 1);
          r[h] = head(p, RT.conformal[h] ? confSet(p, RT.conformal[h]) : p.map((_, k) => k), 4);
          if (h === "age") r.age_years = round(agePoint(softmaxT(z, 1), RT.age_edges), 1);
        } else {
          for (const [v, j] of [["full", i], ["faceonly", n + i]]) {
            const key = `${v}/${h}`, p = softmaxT(row(h, j), RT.temps[key] ?? 1);
            r.geo[v][h] = head(p, RT.conformal[key] ? confSet(p, RT.conformal[key]) : p.map((_, k) => k), 5);
          }
        }
      }
      res.faces.push(r);
    });
    res.ms = Math.round(performance.now() - t0);
    res.backend = backend;
    return res;
  }

  /* ---------------------------------------------------------------- fetch shim */
  const json = (o, status = 200) => new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } });
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.url;
    const path = new URL(url, location.href).pathname;
    if (path === "/api/meta") {
      if (!META) META = await realFetch(CFG.base + "meta.json").then((r) => r.json());
      return json(META);
    }
    if (path === "/api/predict") {
      try { return json(await predict(init.body.get("image"))); }
      catch (e) { console.error(e); return json({ detail: e.message || String(e) }, e.status || 500); }
    }
    return realFetch(input, init);
  };

  /* ---------------------------------------------------------------- warm start */
  // Returning visitors: say so. Everyone: start setting up as soon as they reach for the upload box, so the
  // file picker time is not wasted (nothing is fetched for visitors who only look around).
  (async () => {
    try { if (await (await caches.open(CACHE)).match(CFG.model)) landing("Ready when you are."); } catch { /* no cache */ }
  })();
  const warm = () => sessions().catch((e) => console.warn("apollon: early setup failed, will retry on upload", e));
  document.addEventListener("DOMContentLoaded", () => {
    const drop = el("drop");
    for (const ev of ["pointerdown", "dragenter", "keydown"]) drop?.addEventListener(ev, warm, { once: true });
  });

  window.apollonLocal = { // for tests and the console
    predict, sessions, backend: () => backend,
    async aligned(blob) { // the aligned crops (uint8 RGB, S x S x 3) of the detected faces, largest first
      await sessions();
      const bmp = await createImageBitmap(blob), full = pixels(bmp, bmp.width, bmp.height);
      const faces = (await detect(bmp)).sort((a, b) => Math.sqrt(b.box[2] * b.box[3]) - Math.sqrt(a.box[2] * a.box[3]));
      return faces.map((f) => Array.from(warp(full, similarity(f.lm, RT.template), RT.input.size)));
    },
    async logits(x, n) { // raw model outputs for a (n, 3, C, C) float32 input
      await sessions();
      const C = RT.input.crop, out = await NET.run({ [NET.inputNames[0]]: new ort.Tensor("float32", Float32Array.from(x), [n, 3, C, C]) });
      return Object.fromEntries(RT.heads.map((h) => [h, Array.from(out[h].data)]));
    },
  };
})();
