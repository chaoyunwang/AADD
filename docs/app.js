/* AADD Project Webpage & Live Inference Studio Controller */
(function () {
  "use strict";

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
      .catch(() => {
        // Running via file:// — keep bundled fallback metrics
      });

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
        table.querySelectorAll(".col-docunet").forEach((el) => {
          el.classList.toggle("hidden-col", mode === "dir300");
        });
        table.querySelectorAll(".col-dir300").forEach((el) => {
          el.classList.toggle("hidden-col", mode === "docunet");
        });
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
        } catch (_err) {
          // ignore clipboard errors
        }
      });
    });
  }

  // Live Inference Studio
  function initStudio() {
    const apiDot = document.getElementById("apiDot");
    const apiStatusText = document.getElementById("apiStatusText");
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
    let activeFilename = "document.png";
    let apiBase = window.location.protocol.startsWith("http") ? window.location.origin : "http://10.181.163.30:7865";
    apiBaseInput.value = apiBase;

    const normalizeBase = (raw) => raw.trim().replace(/\/+$/, "");

    async function checkHealth(base) {
      const url = normalizeBase(base);
      apiDot.className = "status-dot";
      apiStatusText.textContent = `Checking ${url}...`;
      try {
        const resp = await fetch(`${url}/api/health`, { method: "GET" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        apiBase = url;
        apiDot.className = "status-dot online";
        apiStatusText.textContent = `Online · ${data.gpu || data.device} · SIFT-flow ${data.siftflow_built ? "Ready" : "DeepFlow"}`;
        if (gradioLinkBtn) gradioLinkBtn.href = `${url}/demo/`;
        return true;
      } catch (_err) {
        apiDot.className = "status-dot offline";
        apiStatusText.textContent = "Backend unreachable from browser — connect a running `app.py` endpoint (e.g. http://10.181.163.30:7865) or run locally.";
        if (gradioLinkBtn) gradioLinkBtn.href = `${url}/demo/`;
        return false;
      }
    }

    function setInputFile(blob, name) {
      activeBlob = blob;
      activeFilename = name || "document.png";
      const objUrl = URL.createObjectURL(blob);
      studioInputImg.onload = () => {
        inDimLabel.textContent = `${studioInputImg.naturalWidth} × ${studioInputImg.naturalHeight}`;
      };
      studioInputImg.src = objUrl;
      studioInputImg.style.display = "block";
      studioInputPlaceholder.style.display = "none";
      studioOutputImg.style.display = "none";
      studioOutputPlaceholder.style.display = "block";
      studioOutputPlaceholder.textContent = "Click 'Run AADD Dewarping' to process on GPU.";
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
          inferMeta.textContent = "Could not load sample automatically under file:// — drag & drop any local image instead.";
        }
      });
    });

    apiConnectBtn.addEventListener("click", () => checkHealth(apiBaseInput.value));

    runBtn.addEventListener("click", async () => {
      if (!activeBlob) {
        inferMeta.textContent = "Please choose an input document image first.";
        return;
      }
      const targetBase = normalizeBase(apiBaseInput.value || apiBase);
      runBtn.disabled = true;
      runBtn.textContent = "Dewarping...";
      studioOutputPlaceholder.textContent = "Running AADD neural unwarping + AP...";
      try {
        const fd = new FormData();
        fd.append("file", activeBlob, activeFilename);
        fd.append("ap_margins", presetSelect.value);
        fd.append("model", modelSelect.value);
        fd.append("response_type", "json");

        const resp = await fetch(`${targetBase}/api/dewarp`, { method: "POST", body: fd });
        if (!resp.ok) {
          const errTxt = await resp.text();
          throw new Error(`HTTP ${resp.status}: ${errTxt}`);
        }
        const data = await resp.json();
        const dataUrl = `data:image/png;base64,${data.image_base64}`;
        studioOutputImg.src = dataUrl;
        studioOutputImg.style.display = "block";
        studioOutputPlaceholder.style.display = "none";
        outDimLabel.textContent = `${data.width} × ${data.height}`;
        downloadOutBtn.href = dataUrl;
        downloadOutBtn.style.display = "inline-flex";
        inferMeta.textContent = `Completed in ${data.elapsed_ms} ms | model=${data.model} | ap_margins=${JSON.stringify(data.ap_margins)}`;
      } catch (err) {
        inferMeta.textContent = `Inference failed (${err.message}). Verify the backend server is reachable from this browser.`;
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = "Run AADD Dewarping";
      }
    });

    checkHealth(apiBase);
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
