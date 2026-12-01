/* AADD Project Webpage & Unified In-Browser ONNX / Remote GPU Inference Controller */
(function () {
  "use strict";

  const IMG_W = 488;
  const IMG_H = 712;
  const GRID_H = 45;
  const GRID_W = 31;
  const MAX_BROWSER_OUT_SIDE = 1600;
  const HF_MODEL_BASE = "https://huggingface.co/Chao-Yun/AADD/resolve/main";

  // Fallback showcase metadata (updated automatically from ./assets/demos/demos.json when served over HTTP)
  let DEMOS = {
    docunet_1_1: {
      title: "DocUNet #1_1",
      caption: "DocUNet #1_1 · 1-pass AP (margin 0.06)",
      ap: "AP = [0.06]",
      input: "assets/demos/docunet_1_1_input.jpg",
      pred: "assets/demos/docunet_1_1_pred.jpg",
      aad_img: "assets/demos/docunet_1_1_aad.jpg",
      ms_ssim: 0.528344,
      ld: 5.02599,
      ad: 0.204549,
      aad: 0.074515,
      aad_h: 0.027028,
      aad_v: 0.055569,
    },
    docunet_10_1: {
      title: "DocUNet #10_1",
      caption: "DocUNet #10_1 · 1-pass AP (margin 0.06)",
      ap: "AP = [0.06]",
      input: "assets/demos/docunet_10_1_input.jpg",
      pred: "assets/demos/docunet_10_1_pred.jpg",
      aad_img: "assets/demos/docunet_10_1_aad.jpg",
      ms_ssim: 0.705221,
      ld: 4.959337,
      ad: 0.1883,
      aad: 0.085396,
      aad_h: 0.022285,
      aad_v: 0.074913,
    },
    dir300_1: {
      title: "DIR300 #1",
      caption: "DIR300 #1 · 2-pass AP (margins 0.01, 0.03)",
      ap: "AP = [0.01, 0.03]",
      input: "assets/demos/dir300_1_input.jpg",
      pred: "assets/demos/dir300_1_pred.jpg",
      aad_img: "assets/demos/dir300_1_aad.jpg",
      ms_ssim: 0.910715,
      ld: 0.771069,
      ad: 0.056325,
      aad: 0.026859,
      aad_h: 0.013664,
      aad_v: 0.016732,
    },
    dir300_53: {
      title: "DIR300 #53",
      caption: "DIR300 #53 · 2-pass AP (margins 0.01, 0.03)",
      ap: "AP = [0.01, 0.03]",
      input: "assets/demos/dir300_53_input.jpg",
      pred: "assets/demos/dir300_53_pred.jpg",
      aad_img: "assets/demos/dir300_53_aad.jpg",
      ms_ssim: 0.664248,
      ld: 2.362052,
      ad: 0.121388,
      aad: 0.068593,
      aad_h: 0.037884,
      aad_v: 0.040966,
    },
  };

  function initSliders() {
    document.querySelectorAll(".compare-box").forEach((box) => {
      const range = box.querySelector(".compare-range");
      const afterWrap = box.querySelector(".compare-after-wrap");
      const divider = box.querySelector(".compare-divider");
      const handle = box.querySelector(".compare-handle");
      if (!range || !afterWrap || !divider || !handle) return;

      const update = (val) => {
        const pct = Math.max(0, Math.min(100, Number(val)));
        afterWrap.style.clipPath = `inset(0 0 0 ${pct}%)`;
        divider.style.left = `${pct}%`;
        handle.style.left = `${pct}%`;
      };

      range.addEventListener("input", (e) => update(e.target.value));
      update(range.value);
    });
  }

  let currentCase = "docunet_1_1";
  let currentMode = "pred";

  function renderShowcase() {
    const info = DEMOS[currentCase];
    if (!info) return;
    const beforeImg = document.getElementById("showcaseBeforeImg");
    const afterImg = document.getElementById("showcaseAfterImg");
    const hmImg = document.getElementById("showcaseHeatmapImg");
    const cap = document.getElementById("showcaseCaption");
    const modeLbl = document.getElementById("showcaseModeLabel");
    const rightTag = document.getElementById("showcaseRightTag");
    const apTag = document.getElementById("caseSettingTag");

    if (beforeImg) beforeImg.src = info.input;
    if (afterImg) afterImg.src = currentMode === "aad" ? info.aad_img : info.pred;
    if (hmImg) hmImg.src = info.aad_img;
    if (cap) cap.textContent = info.caption;
    if (modeLbl) modeLbl.textContent = currentMode === "aad" ? "AAD Error Heatmap" : "Dewarped Output";
    if (rightTag) rightTag.textContent = currentMode === "aad" ? "AAD Heatmap" : "AADD Full";
    if (apTag) apTag.textContent = info.ap;

    document.getElementById("mMs").textContent = info.ms_ssim.toFixed(4);
    document.getElementById("mLd").textContent = info.ld.toFixed(3);
    document.getElementById("mAd").textContent = info.ad.toFixed(4);
    document.getElementById("mAad").textContent = `${info.aad.toFixed(4)} (${info.aad_h.toFixed(3)} / ${info.aad_v.toFixed(3)})`;
  }

  function initShowcaseTabs() {
    document.querySelectorAll("#caseTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#caseTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentCase = btn.dataset.case;
        renderShowcase();
      });
    });

    document.querySelectorAll("#modeTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#modeTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentMode = btn.dataset.mode;
        renderShowcase();
      });
    });

    fetch("assets/demos/demos.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (json && typeof json === "object") {
          DEMOS = Object.assign(DEMOS, json);
          const heroTag = document.getElementById("heroMetricsTag");
          if (heroTag && DEMOS.docunet_1_1) {
            heroTag.textContent = `AAD ${DEMOS.docunet_1_1.aad.toFixed(4)} · LD ${DEMOS.docunet_1_1.ld.toFixed(2)}`;
          }
          renderShowcase();
        }
      })
      .catch(() => {});

    renderShowcase();
  }

  function initTableFilter() {
    const table = document.getElementById("quantTable");
    if (!table) return;
    document.querySelectorAll("#tableFilter .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#tableFilter .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const mode = btn.dataset.bench;
        table.querySelectorAll(".col-docunet").forEach((el) => el.classList.toggle("hidden-col", mode === "dir300"));
        table.querySelectorAll(".col-dir300").forEach((el) => el.classList.toggle("hidden-col", mode === "docunet"));
      });
    });
  }

  function initCopyButtons() {
    document.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        if (!target) return;
        try {
          await navigator.clipboard.writeText(target.textContent);
          const orig = btn.textContent;
          btn.textContent = "Copied";
          setTimeout(() => { btn.textContent = orig; }, 1600);
        } catch (_err) {}
      });
    });
  }

  /* ---------- Pure-JS In-Browser AADD + AP Inference Engine (ONNX Runtime Web) ---------- */
  const BrowserAADDEngine = {
    sessions: new Map(),

    getModelUrl(modelKey) {
      const fileName = modelKey === "wo_al" ? "aadd_wo_al.onnx" : "aadd_full.onnx";
      if (window.location.hostname.endsWith("hf.space")) {
        return `./models/${fileName}`;
      }
      return `${HF_MODEL_BASE}/${fileName}`;
    },

    async getSession(modelKey, onStatus) {
      if (!window.ort) {
        throw new Error("ONNX Runtime Web failed to load from CDN.");
      }
      window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      window.ort.env.wasm.numThreads = 1;

      if (this.sessions.has(modelKey)) {
        return this.sessions.get(modelKey);
      }

      const url = this.getModelUrl(modelKey);
      const label = modelKey === "wo_al" ? "aadd_wo_al.onnx" : "aadd_full.onnx";
      if (onStatus) onStatus(`Downloading ${label} (~31 MB, cached by browser)...`);
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch ${label} (${resp.status})`);
      }
      const buf = new Uint8Array(await resp.arrayBuffer());
      if (onStatus) onStatus(`Initializing WASM session for ${label}...`);
      const sess = await window.ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
      this.sessions.set(modelKey, sess);
      return sess;
    },

    preprocessCanvas(srcCanvas) {
      const tmp = document.createElement("canvas");
      tmp.width = IMG_W;
      tmp.height = IMG_H;
      const ctx = tmp.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(srcCanvas, 0, 0, IMG_W, IMG_H);
      const rgba = ctx.getImageData(0, 0, IMG_W, IMG_H).data;
      const area = IMG_W * IMG_H;
      const chw = new Float32Array(3 * area);
      for (let i = 0; i < area; i++) {
        const base = i * 4;
        chw[i] = rgba[base] / 255.0;
        chw[area + i] = rgba[base + 1] / 255.0;
        chw[2 * area + i] = rgba[base + 2] / 255.0;
      }
      return new window.ort.Tensor("float32", chw, [1, 3, IMG_H, IMG_W]);
    },

    async runNet(sess, canvas) {
      const inp = this.preprocessCanvas(canvas);
      const outMap = await sess.run({ [sess.inputNames[0]]: inp });
      return outMap[sess.outputNames[0]].data; // Float32Array(2 * 45 * 31)
    },

    convexHull(pts) {
      if (pts.length < 3) return pts.slice();
      const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
      const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      const lower = [];
      for (const p of sorted) {
        while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
          lower.pop();
        }
        lower.push(p);
      }
      const upper = [];
      for (let i = sorted.length - 1; i >= 0; i--) {
        const p = sorted[i];
        while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
          upper.pop();
        }
        upper.push(p);
      }
      lower.pop();
      upper.pop();
      return lower.concat(upper);
    },

    minAreaRect(hull) {
      let bestArea = Infinity;
      let best = { cx: 0, cy: 0, angle: 0 };
      const n = hull.length;
      if (n === 0) return best;
      if (n < 3) {
        let sx = 0, sy = 0;
        for (const p of hull) { sx += p[0]; sy += p[1]; }
        return { cx: sx / n, cy: sy / n, angle: 0 };
      }
      for (let i = 0; i < n; i++) {
        const p1 = hull[i];
        const p2 = hull[(i + 1) % n];
        const dx = p2[0] - p1[0];
        const dy = p2[1] - p1[1];
        const len = Math.hypot(dx, dy);
        if (len < 1e-6) continue;
        const ux = dx / len, uy = dy / len;
        const vx = -uy, vy = ux;
        let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
        for (const q of hull) {
          const pu = q[0] * ux + q[1] * uy;
          const pv = q[0] * vx + q[1] * vy;
          if (pu < minU) minU = pu;
          if (pu > maxU) maxU = pu;
          if (pv < minV) minV = pv;
          if (pv > maxV) maxV = pv;
        }
        const area = (maxU - minU) * (maxV - minV);
        if (area < bestArea) {
          bestArea = area;
          const uMid = 0.5 * (minU + maxU);
          const vMid = 0.5 * (minV + maxV);
          best = {
            cx: uMid * ux + vMid * vx,
            cy: uMid * uy + vMid * vy,
            angle: (Math.atan2(uy, ux) * 180.0) / Math.PI,
          };
        }
      }
      while (best.angle < -45) best.angle += 90;
      while (best.angle > 45) best.angle -= 90;
      return best;
    },

    extractBoundaryPoints(grid2d, width, height) {
      const plane = GRID_H * GRID_W;
      const pts = [];
      const seen = new Set();
      const pushPt = (idx) => {
        const gx = grid2d[idx];
        const gy = grid2d[plane + idx];
        const px = Math.trunc(((gx + 1.0) / 2.0) * (width - 1));
        const py = Math.trunc(((gy + 1.0) / 2.0) * (height - 1));
        const key = `${px},${py}`;
        if (!seen.has(key)) {
          seen.add(key);
          pts.push([px, py]);
        }
      };
      for (let j = 0; j < GRID_W; j++) {
        pushPt(j);
        pushPt((GRID_H - 1) * GRID_W + j);
      }
      for (let i = 0; i < GRID_H; i++) {
        pushPt(i * GRID_W);
        pushPt(i * GRID_W + (GRID_W - 1));
      }
      return pts;
    },

    sampleBorderColor(srcCanvas) {
      const w = srcCanvas.width;
      const h = srcCanvas.height;
      const ctx = srcCanvas.getContext("2d", { willReadFrequently: true });
      const top = ctx.getImageData(0, 0, w, 1).data;
      const bot = ctx.getImageData(0, Math.max(0, h - 1), w, 1).data;
      const left = ctx.getImageData(0, 0, 1, h).data;
      const right = ctx.getImageData(Math.max(0, w - 1), 0, 1, h).data;
      let r = 0, g = 0, b = 0, cnt = 0;
      const acc = (arr, step) => {
        for (let i = 0; i < arr.length; i += 4 * step) {
          r += arr[i];
          g += arr[i + 1];
          b += arr[i + 2];
          cnt++;
        }
      };
      const stride = Math.max(1, Math.floor(Math.max(w, h) / 64));
      acc(top, stride);
      acc(bot, stride);
      acc(left, stride);
      acc(right, stride);
      if (cnt === 0) return "#ffffff";
      return `rgb(${Math.round(r / cnt)}, ${Math.round(g / cnt)}, ${Math.round(b / cnt)})`;
    },

    recAndCrop(grid2d, srcCanvas, marginRatio) {
      const w = srcCanvas.width;
      const h = srcCanvas.height;
      const bpts = this.extractBoundaryPoints(grid2d, w, h);
      const hull = this.convexHull(bpts);
      if (hull.length < 3) return null;

      const rect = this.minAreaRect(hull);
      const rad = (rect.angle * Math.PI) / 180.0;
      const alpha = Math.cos(rad);
      const beta = Math.sin(rad);

      // Match cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
      let m00 = alpha, m01 = beta, m02 = (1.0 - alpha) * rect.cx - beta * rect.cy;
      let m10 = -beta, m11 = alpha, m12 = beta * rect.cx + (1.0 - alpha) * rect.cy;

      const newW = Math.max(2, Math.trunc(h * Math.abs(m01) + w * Math.abs(m00)));
      const newH = Math.max(2, Math.trunc(h * Math.abs(m00) + w * Math.abs(m01)));
      m02 += newW / 2.0 - rect.cx;
      m12 += newH / 2.0 - rect.cy;

      const rotCanvas = document.createElement("canvas");
      rotCanvas.width = newW;
      rotCanvas.height = newH;
      const rCtx = rotCanvas.getContext("2d");
      rCtx.fillStyle = this.sampleBorderColor(srcCanvas);
      rCtx.fillRect(0, 0, newW, newH);
      rCtx.setTransform(m00, m10, m01, m11, m02, m12);
      rCtx.drawImage(srcCanvas, 0, 0);

      let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
      for (const p of bpts) {
        const rx = m00 * p[0] + m01 * p[1] + m02;
        const ry = m10 * p[0] + m11 * p[1] + m12;
        if (rx < xMin) xMin = rx;
        if (rx > xMax) xMax = rx;
        if (ry < yMin) yMin = ry;
        if (ry > yMax) yMax = ry;
      }
      xMin = Math.floor(xMin);
      yMin = Math.floor(yMin);
      xMax = Math.ceil(xMax);
      yMax = Math.ceil(yMax);

      const xm = Math.trunc((xMax - xMin) * marginRatio);
      const ym = Math.trunc((yMax - yMin) * marginRatio);
      xMin = Math.max(0, xMin - xm);
      yMin = Math.max(0, yMin - ym);
      xMax = Math.min(newW, xMax + xm);
      yMax = Math.min(newH, yMax + ym);

      const cw = xMax - xMin;
      const ch = yMax - yMin;
      if (cw < 8 || ch < 8) return null;

      const cropCanvas = document.createElement("canvas");
      cropCanvas.width = cw;
      cropCanvas.height = ch;
      cropCanvas.getContext("2d").drawImage(rotCanvas, xMin, yMin, cw, ch, 0, 0, cw, ch);

      return {
        cropCanvas,
        M: [m00, m01, m02, m10, m11, m12],
        bbox: [yMin, yMax, xMin, xMax],
      };
    },

    mapPointsBack(gridRot, M, bbox, origW, origH) {
      const [yMin, yMax, xMin, xMax] = bbox;
      const cw = xMax - xMin;
      const ch = yMax - yMin;
      const [m00, m01, m02, m10, m11, m12] = M;
      const det = m00 * m11 - m01 * m10;
      const inv00 = m11 / det, inv01 = -m01 / det;
      const inv02 = (m01 * m12 - m11 * m02) / det;
      const inv10 = -m10 / det, inv11 = m00 / det;
      const inv12 = (m10 * m02 - m00 * m12) / det;

      const plane = GRID_H * GRID_W;
      const out = new Float32Array(2 * plane);
      for (let i = 0; i < plane; i++) {
        const px = ((gridRot[i] + 1.0) / 2.0) * cw + xMin;
        const py = ((gridRot[plane + i] + 1.0) / 2.0) * ch + yMin;
        const ox = inv00 * px + inv01 * py + inv02;
        const oy = inv10 * px + inv11 * py + inv12;
        out[i] = (2.0 * ox) / origW - 1.0;
        out[plane + i] = (2.0 * oy) / origH - 1.0;
      }
      return out;
    },

    bilinearUnwarp(srcCanvas, grid2d) {
      const srcW = srcCanvas.width;
      const srcH = srcCanvas.height;
      const scale = Math.min(1.0, MAX_BROWSER_OUT_SIDE / Math.max(srcW, srcH));
      const outW = Math.max(2, Math.round(srcW * scale));
      const outH = Math.max(2, Math.round(srcH * scale));

      const srcData = srcCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, srcW, srcH).data;
      const outCanvas = document.createElement("canvas");
      outCanvas.width = outW;
      outCanvas.height = outH;
      const outCtx = outCanvas.getContext("2d");
      const outImg = outCtx.createImageData(outW, outH);
      const dst = outImg.data;

      const plane = GRID_H * GRID_W;
      const xStep = (GRID_W - 1) / Math.max(1, outW - 1);
      const yStep = (GRID_H - 1) / Math.max(1, outH - 1);

      for (let oy = 0; oy < outH; oy++) {
        const v = oy * yStep;
        const y0 = Math.floor(v);
        const y1 = Math.min(GRID_H - 1, y0 + 1);
        const wy = v - y0;
        const row0 = y0 * GRID_W;
        const row1 = y1 * GRID_W;

        for (let ox = 0; ox < outW; ox++) {
          const u = ox * xStep;
          const x0 = Math.floor(u);
          const x1 = Math.min(GRID_W - 1, x0 + 1);
          const wx = u - x0;

          const i00 = row0 + x0, i10 = row0 + x1;
          const i01 = row1 + x0, i11 = row1 + x1;

          const w00 = (1 - wx) * (1 - wy);
          const w10 = wx * (1 - wy);
          const w01 = (1 - wx) * wy;
          const w11 = wx * wy;

          const gx = w00 * grid2d[i00] + w10 * grid2d[i10] + w01 * grid2d[i01] + w11 * grid2d[i11];
          const gy =
            w00 * grid2d[plane + i00] +
            w10 * grid2d[plane + i10] +
            w01 * grid2d[plane + i01] +
            w11 * grid2d[plane + i11];

          const sx = ((gx + 1.0) * 0.5) * (srcW - 1);
          const sy = ((gy + 1.0) * 0.5) * (srcH - 1);
          const dstIdx = (oy * outW + ox) * 4;

          if (sx < 0 || sx > srcW - 1 || sy < 0 || sy > srcH - 1) {
            dst[dstIdx] = 0;
            dst[dstIdx + 1] = 0;
            dst[dstIdx + 2] = 0;
            dst[dstIdx + 3] = 255;
            continue;
          }

          const sx0 = Math.floor(sx), sy0 = Math.floor(sy);
          const sx1 = Math.min(srcW - 1, sx0 + 1), sy1 = Math.min(srcH - 1, sy0 + 1);
          const fx = sx - sx0, fy = sy - sy0;

          const p00 = (sy0 * srcW + sx0) * 4;
          const p10 = (sy0 * srcW + sx1) * 4;
          const p01 = (sy1 * srcW + sx0) * 4;
          const p11 = (sy1 * srcW + sx1) * 4;

          const a00 = (1 - fx) * (1 - fy);
          const a10 = fx * (1 - fy);
          const a01 = (1 - fx) * fy;
          const a11 = fx * fy;

          dst[dstIdx] = Math.round(a00 * srcData[p00] + a10 * srcData[p10] + a01 * srcData[p01] + a11 * srcData[p11]);
          dst[dstIdx + 1] = Math.round(a00 * srcData[p00 + 1] + a10 * srcData[p10 + 1] + a01 * srcData[p01 + 1] + a11 * srcData[p11 + 1]);
          dst[dstIdx + 2] = Math.round(a00 * srcData[p00 + 2] + a10 * srcData[p10 + 2] + a01 * srcData[p01 + 2] + a11 * srcData[p11 + 2]);
          dst[dstIdx + 3] = 255;
        }
      }
      outCtx.putImageData(outImg, 0, 0);
      return outCanvas;
    },

    async dewarpBlob(blob, apMargins, modelKey, onStatus) {
      const sess = await this.getSession(modelKey, onStatus);
      const bmp = await createImageBitmap(blob);
      const srcCanvas = document.createElement("canvas");
      srcCanvas.width = bmp.width;
      srcCanvas.height = bmp.height;
      const srcCtx = srcCanvas.getContext("2d");
      srcCtx.fillStyle = "#ffffff";
      srcCtx.fillRect(0, 0, bmp.width, bmp.height);
      srcCtx.drawImage(bmp, 0, 0);
      bmp.close();

      if (onStatus) onStatus("Running AADD neural grid prediction + AP in browser...");
      const t0 = performance.now();
      let grid2d = await this.runNet(sess, srcCanvas);
      for (const m of apMargins) {
        const apStep = this.recAndCrop(grid2d, srcCanvas, m);
        if (!apStep) break;
        const gridRot = await this.runNet(sess, apStep.cropCanvas);
        grid2d = this.mapPointsBack(gridRot, apStep.M, apStep.bbox, srcCanvas.width, srcCanvas.height);
      }
      const outCanvas = this.bilinearUnwarp(srcCanvas, grid2d);
      const elapsedMs = performance.now() - t0;

      return {
        dataUrl: outCanvas.toDataURL("image/png"),
        width: outCanvas.width,
        height: outCanvas.height,
        elapsedMs: Math.round(elapsedMs),
      };
    },
  };

  /* ---------- Live Inference Studio Controller ---------- */
  function initStudio() {
    const apiDot = document.getElementById("apiDot");
    const apiStatusText = document.getElementById("apiStatusText");
    const engineSelect = document.getElementById("engineSelect");
    const apiEndpointBox = document.getElementById("apiEndpointBox");
    const apiBaseInput = document.getElementById("apiBaseInput");
    const apiConnectBtn = document.getElementById("apiConnectBtn");
    const gradioLinkBtn = document.getElementById("gradioLinkBtn");
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const presetSelect = document.getElementById("presetSelect");
    const modelSelect = document.getElementById("modelSelect");
    const runBtn = document.getElementById("runInferenceBtn");
    const downloadOutBtn = document.getElementById("downloadOutBtn");
    const studioInputImg = document.getElementById("studioInputImg");
    const studioInputPlaceholder = document.getElementById("studioInputPlaceholder");
    const studioOutputImg = document.getElementById("studioOutputImg");
    const studioOutputPlaceholder = document.getElementById("studioOutputPlaceholder");
    const inDimLabel = document.getElementById("inDimLabel");
    const outDimLabel = document.getElementById("outDimLabel");
    const inferMeta = document.getElementById("inferMeta");

    let activeBlob = null;
    let activeObjectUrl = null;
    let activeFilename = "document.png";
    const defaultOrigin = window.location.protocol.startsWith("http") && !window.location.hostname.endsWith("hf.space") && !window.location.hostname.endsWith("github.io")
      ? window.location.origin
      : "http://127.0.0.1:7865";
    apiBaseInput.value = defaultOrigin;

    const normalizeBase = (raw) => raw.trim().replace(/\/+$/, "");

    async function checkApiHealth(base) {
      const url = normalizeBase(base);
      apiDot.className = "status-dot";
      apiStatusText.textContent = `Checking ${url}...`;
      try {
        const resp = await fetch(`${url}/api/health`, { method: "GET" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        apiDot.className = "status-dot online";
        apiStatusText.textContent = `Online · ${data.gpu || data.device} · SIFT-flow ${data.siftflow_built ? "Ready" : "DeepFlow"}`;
        if (gradioLinkBtn) {
          gradioLinkBtn.href = `${url}/demo/`;
          gradioLinkBtn.style.display = "inline-flex";
        }
        return true;
      } catch (_err) {
        apiDot.className = "status-dot offline";
        apiStatusText.textContent = "Remote GPU backend unreachable — switch to Browser ONNX or start `python app.py`.";
        if (gradioLinkBtn) gradioLinkBtn.style.display = "none";
        return false;
      }
    }

    function updateEngineUI() {
      const mode = engineSelect.value;
      if (mode === "onnx") {
        apiEndpointBox.style.display = "none";
        if (gradioLinkBtn) gradioLinkBtn.style.display = "none";
        apiDot.className = "status-dot online";
        apiStatusText.textContent = "Ready · In-Browser ONNX Runtime (WASM, Zero Server Needed)";
      } else {
        apiEndpointBox.style.display = "flex";
        checkApiHealth(apiBaseInput.value || defaultOrigin);
      }
    }

    // If opened directly from a local/hosted FastAPI app.py server, auto-prefer Remote GPU API
    if (window.location.protocol.startsWith("http") && !window.location.hostname.endsWith("hf.space") && !window.location.hostname.endsWith("github.io")) {
      fetch(`${window.location.origin}/api/health`)
        .then((r) => (r.ok ? r.json() : null))
        .then((data) => {
          if (data && data.status === "ok") {
            engineSelect.value = "api";
            apiBaseInput.value = window.location.origin;
            updateEngineUI();
          }
        })
        .catch(() => {});
    }

    engineSelect.addEventListener("change", updateEngineUI);
    apiConnectBtn.addEventListener("click", () => checkApiHealth(apiBaseInput.value));
    updateEngineUI();

    function setInputFile(blob, name) {
      activeBlob = blob;
      activeFilename = name || "document.png";
      if (activeObjectUrl) {
        URL.revokeObjectURL(activeObjectUrl);
      }
      activeObjectUrl = URL.createObjectURL(blob);
      const objUrl = activeObjectUrl;
      studioInputImg.onload = () => {
        inDimLabel.textContent = `${studioInputImg.naturalWidth} × ${studioInputImg.naturalHeight}`;
      };
      studioInputImg.src = objUrl;
      studioInputImg.style.display = "block";
      studioInputPlaceholder.style.display = "none";
      studioOutputImg.style.display = "none";
      studioOutputPlaceholder.style.display = "block";
      studioOutputPlaceholder.textContent = "Click 'Run AADD Dewarping' to rectify.";
      outDimLabel.textContent = "--";
      downloadOutBtn.style.display = "none";
      inferMeta.textContent = "";
    }

    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        setInputFile(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        setInputFile(fileInput.files[0], fileInput.files[0].name);
      }
    });

    document.querySelectorAll(".sample-pick").forEach((btn) => {
      btn.addEventListener("click", async () => {
        presetSelect.value = btn.dataset.ap;
        try {
          const r = await fetch(btn.dataset.sample);
          const blob = await r.blob();
          setInputFile(blob, btn.dataset.sample.split("/").pop());
        } catch (_err) {
          inferMeta.textContent = "Could not load sample automatically under file:// — drag & drop any image instead.";
        }
      });
    });

    runBtn.addEventListener("click", async () => {
      if (!activeBlob) {
        inferMeta.textContent = "Please choose an input document image or click a bundled sample first.";
        return;
      }
      runBtn.disabled = true;
      runBtn.textContent = "Dewarping...";
      studioOutputImg.style.display = "none";
      studioOutputPlaceholder.style.display = "block";

      const rawAp = presetSelect.value.trim();
      const apMargins = rawAp ? rawAp.split(",").map((x) => parseFloat(x.trim())).filter((x) => !Number.isNaN(x)) : [];
      const modelKey = modelSelect.value;

      try {
        if (engineSelect.value === "onnx") {
          const res = await BrowserAADDEngine.dewarpBlob(
            activeBlob,
            apMargins,
            modelKey,
            (msg) => {
              studioOutputPlaceholder.textContent = msg;
              inferMeta.textContent = msg;
            }
          );
          studioOutputImg.src = res.dataUrl;
          studioOutputImg.style.display = "block";
          studioOutputPlaceholder.style.display = "none";
          outDimLabel.textContent = `${res.width} × ${res.height}`;
          downloadOutBtn.href = res.dataUrl;
          downloadOutBtn.style.display = "inline-flex";
          apiDot.className = "status-dot online";
          apiStatusText.textContent = "Ready · In-Browser ONNX Runtime (WASM)";
          inferMeta.textContent = `Completed in browser (${res.elapsedMs} ms) | model=${modelKey} | ap_margins=${JSON.stringify(apMargins)}`;
        } else {
          const targetBase = normalizeBase(apiBaseInput.value || defaultOrigin);
          studioOutputPlaceholder.textContent = "Running AADD neural unwarping + AP on GPU backend...";
          const fd = new FormData();
          fd.append("file", activeBlob, activeFilename);
          fd.append("ap_margins", rawAp);
          fd.append("model", modelKey);
          fd.append("response_type", "json");

          const resp = await fetch(`${targetBase}/api/dewarp`, { method: "POST", body: fd });
          if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
          const data = await resp.json();
          const dataUrl = `data:image/png;base64,${data.image_base64}`;
          studioOutputImg.src = dataUrl;
          studioOutputImg.style.display = "block";
          studioOutputPlaceholder.style.display = "none";
          outDimLabel.textContent = `${data.width} × ${data.height}`;
          downloadOutBtn.href = dataUrl;
          downloadOutBtn.style.display = "inline-flex";
          inferMeta.textContent = `Completed in ${data.elapsed_ms} ms | model=${data.model} | ap_margins=${JSON.stringify(data.ap_margins)}`;
        }
      } catch (err) {
        studioOutputPlaceholder.textContent = `Error: ${err.message}`;
        inferMeta.textContent = `Inference failed (${err.message}).`;
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = "Run AADD Dewarping";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSliders();
    initShowcaseTabs();
    initTableFilter();
    initCopyButtons();
    initStudio();
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
      });
    }
  });
})();
