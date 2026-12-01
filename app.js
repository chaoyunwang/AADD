/* AADD Academic Project Homepage & Unified In-Browser ONNX / GPU Inference Studio */
(function () {
  "use strict";

  const IMG_W = 488;
  const IMG_H = 712;
  const GRID_H = 45;
  const GRID_W = 31;
  const MAX_BROWSER_OUT_SIDE = 1600;
  const HF_MODEL_BASE = "https://huggingface.co/Chao-Yun/AADD/resolve/main";

  const BIBTEX_ENTRIES = {
    aaai: `@inproceedings{wang2026aadd,
  title     = {Axis-Aligned Document Dewarping},
  author    = {Wang, Chaoyun and Shen, I-Chao and Igarashi, Takeo and Jiang, Caigui},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {12},
  pages     = {9702--9710},
  year      = {2026},
  doi       = {10.1609/aaai.v40i12.37933},
  url       = {https://ojs.aaai.org/index.php/AAAI/article/view/37933}
}`,
    arxiv: `@article{wang2025aadd,
  title   = {Axis-Aligned Document Dewarping},
  author  = {Wang, Chaoyun and Shen, I-Chao and Igarashi, Takeo and Jiang, Caigui},
  journal = {arXiv preprint arXiv:2507.15000},
  year    = {2025},
  url     = {https://arxiv.org/abs/2507.15000}
}`,
  };

  // Fallback showcase metadata (synced from ./assets/demos/demos.json when served over HTTP)
  let DEMOS = {
    docunet_1_1: {
      title: "DocUNet #1_1",
      subtitle: "Curved Magazine Fold",
      category: "docunet",
      category_label: "DocUNet",
      caption: "DocUNet #1_1 · Curved Magazine Fold · AP = [0.06]",
      ap: "AP = [0.06]",
      ap_value: "0.06",
      hero: true,
      input: "assets/demos/docunet_1_1_input.jpg",
      pred: "assets/demos/docunet_1_1_pred.jpg",
      aad_img: "assets/demos/docunet_1_1_aad.jpg",
      thumb: "assets/demos/docunet_1_1_thumb.jpg",
      ms_ssim: 0.529459,
      ld: 5.011181,
      ad: 0.203648,
      aad: 0.074724,
      aad_h: 0.026894,
      aad_v: 0.055751,
      base_pred: "assets/demos/docunet_1_1_base_pred.jpg",
      base_aad_img: "assets/demos/docunet_1_1_base_aad.jpg",
      base_ms_ssim: 0.427487,
      base_ld: 6.737739,
      base_ad: 0.239028,
      base_aad: 0.08775,
    },
    docunet_10_1: {
      title: "DocUNet #10_1",
      subtitle: "Landscape Brochure",
      category: "docunet",
      category_label: "DocUNet",
      caption: "DocUNet #10_1 · Landscape Brochure · AP = [0.06]",
      ap: "AP = [0.06]",
      ap_value: "0.06",
      hero: false,
      input: "assets/demos/docunet_10_1_input.jpg",
      pred: "assets/demos/docunet_10_1_pred.jpg",
      aad_img: "assets/demos/docunet_10_1_aad.jpg",
      thumb: "assets/demos/docunet_10_1_thumb.jpg",
      ms_ssim: 0.705217,
      ld: 5.008285,
      ad: 0.188603,
      aad: 0.08529,
      aad_h: 0.022377,
      aad_v: 0.074743,
    },
    docunet_47_1: {
      title: "DocUNet #47_1",
      subtitle: "Structured Layout & Fold",
      category: "docunet",
      category_label: "DocUNet",
      caption: "DocUNet #47_1 · Structured Layout & Fold · AP = [0.06]",
      ap: "AP = [0.06]",
      ap_value: "0.06",
      hero: false,
      input: "assets/demos/docunet_47_1_input.jpg",
      pred: "assets/demos/docunet_47_1_pred.jpg",
      aad_img: "assets/demos/docunet_47_1_aad.jpg",
      thumb: "assets/demos/docunet_47_1_thumb.jpg",
      ms_ssim: 0.833604,
      ld: 1.614446,
      ad: 0.064925,
      aad: 0.038034,
      aad_h: 0.008675,
      aad_v: 0.032131,
    },
    docunet_32_1: {
      title: "DocUNet #32_1",
      subtitle: "Folded Research Paper",
      category: "docunet",
      category_label: "DocUNet",
      caption: "DocUNet #32_1 · Folded Research Paper · AP = [0.06]",
      ap: "AP = [0.06]",
      ap_value: "0.06",
      hero: false,
      input: "assets/demos/docunet_32_1_input.jpg",
      pred: "assets/demos/docunet_32_1_pred.jpg",
      aad_img: "assets/demos/docunet_32_1_aad.jpg",
      thumb: "assets/demos/docunet_32_1_thumb.jpg",
      ms_ssim: 0.631668,
      ld: 2.37408,
      ad: 0.161027,
      aad: 0.086725,
      aad_h: 0.019024,
      aad_v: 0.073725,
      base_pred: "assets/demos/docunet_32_1_base_pred.jpg",
      base_aad_img: "assets/demos/docunet_32_1_base_aad.jpg",
      base_ms_ssim: 0.65302,
      base_ld: 2.564167,
      base_ad: 0.187129,
      base_aad: 0.106039,
    },
    dir300_1: {
      title: "DIR300 #1",
      subtitle: "Desk Clutter · Clean Page",
      category: "dir300",
      category_label: "DIR300",
      caption: "DIR300 #1 · Desk Clutter · Clean Page · AP = [0.01, 0.03]",
      ap: "AP = [0.01, 0.03]",
      ap_value: "0.01,0.03",
      hero: true,
      input: "assets/demos/dir300_1_input.jpg",
      pred: "assets/demos/dir300_1_pred.jpg",
      aad_img: "assets/demos/dir300_1_aad.jpg",
      thumb: "assets/demos/dir300_1_thumb.jpg",
      ms_ssim: 0.910715,
      ld: 0.771069,
      ad: 0.056325,
      aad: 0.026859,
      aad_h: 0.013664,
      aad_v: 0.016732,
    },
    dir300_53: {
      title: "DIR300 #53",
      subtitle: "In-Plane Rotation · 2-Pass AP",
      category: "dir300",
      category_label: "DIR300",
      caption: "DIR300 #53 · In-Plane Rotation · 2-Pass AP · AP = [0.01, 0.03]",
      ap: "AP = [0.01, 0.03]",
      ap_value: "0.01,0.03",
      hero: false,
      input: "assets/demos/dir300_53_input.jpg",
      pred: "assets/demos/dir300_53_pred.jpg",
      aad_img: "assets/demos/dir300_53_aad.jpg",
      thumb: "assets/demos/dir300_53_thumb.jpg",
      ms_ssim: 0.677049,
      ld: 2.256127,
      ad: 0.117911,
      aad: 0.064109,
      aad_h: 0.033574,
      aad_v: 0.039404,
      base_pred: "assets/demos/dir300_53_base_pred.jpg",
      base_aad_img: "assets/demos/dir300_53_base_aad.jpg",
      base_ms_ssim: 0.74082,
      base_ld: 2.779638,
      base_ad: 0.154515,
      base_aad: 0.093963,
    },
    dir300_12: {
      title: "DIR300 #12",
      subtitle: "Perspective Desk & Crisp Print",
      category: "dir300",
      category_label: "DIR300",
      caption: "DIR300 #12 · Perspective Desk & Crisp Print · AP = [0.01, 0.03]",
      ap: "AP = [0.01, 0.03]",
      ap_value: "0.01,0.03",
      hero: false,
      input: "assets/demos/dir300_12_input.jpg",
      pred: "assets/demos/dir300_12_pred.jpg",
      aad_img: "assets/demos/dir300_12_aad.jpg",
      thumb: "assets/demos/dir300_12_thumb.jpg",
      ms_ssim: 0.858648,
      ld: 1.955273,
      ad: 0.047606,
      aad: 0.022973,
      aad_h: 0.019896,
      aad_v: 0.005607,
    },
    dir300_148: {
      title: "DIR300 #148",
      subtitle: "Curved Page & Ambient Shadows",
      category: "dir300",
      category_label: "DIR300",
      caption: "DIR300 #148 · Curved Page & Ambient Shadows · AP = [0.01, 0.03]",
      ap: "AP = [0.01, 0.03]",
      ap_value: "0.01,0.03",
      hero: false,
      input: "assets/demos/dir300_148_input.jpg",
      pred: "assets/demos/dir300_148_pred.jpg",
      aad_img: "assets/demos/dir300_148_aad.jpg",
      thumb: "assets/demos/dir300_148_thumb.jpg",
      ms_ssim: 0.702561,
      ld: 3.491211,
      ad: 0.170607,
      aad: 0.037831,
      aad_h: 0.022242,
      aad_v: 0.02098,
      base_pred: "assets/demos/dir300_148_base_pred.jpg",
      base_aad_img: "assets/demos/dir300_148_base_aad.jpg",
      base_ms_ssim: 0.669986,
      base_ld: 3.70684,
      base_ad: 0.184097,
      base_aad: 0.054984,
    },
    docreal_7_1: {
      title: "DocReal #7_1",
      subtitle: "Real Chinese Document · Perspective",
      category: "docreal",
      category_label: "DocReal (CN)",
      caption: "DocReal #7_1 · Real Chinese Document · Perspective · AP = [0.01, 0.03]",
      ap: "AP = [0.01, 0.03]",
      ap_value: "0.01,0.03",
      hero: true,
      input: "assets/demos/docreal_7_1_input.jpg",
      pred: "assets/demos/docreal_7_1_pred.jpg",
      aad_img: "assets/demos/docreal_7_1_aad.jpg",
      thumb: "assets/demos/docreal_7_1_thumb.jpg",
      ms_ssim: 0.764766,
      ld: 8.009725,
      ad: 0.037763,
      aad: 0.014392,
      aad_h: 0.010112,
      aad_v: 0.005955,
    },
    docreal_1_1: {
      title: "DocReal #1_1",
      subtitle: "Real Chinese Document · Curved",
      category: "docreal",
      category_label: "DocReal (CN)",
      caption: "DocReal #1_1 · Real Chinese Document · Curved · AP = [0.01, 0.03]",
      ap: "AP = [0.01, 0.03]",
      ap_value: "0.01,0.03",
      hero: false,
      input: "assets/demos/docreal_1_1_input.jpg",
      pred: "assets/demos/docreal_1_1_pred.jpg",
      aad_img: "assets/demos/docreal_1_1_aad.jpg",
      thumb: "assets/demos/docreal_1_1_thumb.jpg",
      ms_ssim: 0.736919,
      ld: 7.091842,
      ad: 0.076881,
      aad: 0.022285,
      aad_h: 0.015521,
      aad_v: 0.007568,
    },
    uvdoc_00000: {
      title: "UVDoc #00000",
      subtitle: "Synthetic Mesh Warp · Form",
      category: "uvdoc",
      category_label: "UVDoc",
      caption: "UVDoc #00000 · Synthetic Mesh Warp · Form · AP = [0.03]",
      ap: "AP = [0.03]",
      ap_value: "0.03",
      hero: true,
      input: "assets/demos/uvdoc_00000_input.jpg",
      pred: "assets/demos/uvdoc_00000_pred.jpg",
      aad_img: "assets/demos/uvdoc_00000_aad.jpg",
      thumb: "assets/demos/uvdoc_00000_thumb.jpg",
      ms_ssim: 0.733745,
      ld: 3.428475,
      ad: 0.034672,
      aad: 0.018522,
      aad_h: 0.010768,
      aad_v: 0.010603,
    },
    uvdoc_00001: {
      title: "UVDoc #00001",
      subtitle: "Synthetic Mesh Warp · Multi-Column",
      category: "uvdoc",
      category_label: "UVDoc",
      caption: "UVDoc #00001 · Synthetic Mesh Warp · Multi-Column · AP = [0.03]",
      ap: "AP = [0.03]",
      ap_value: "0.03",
      hero: false,
      input: "assets/demos/uvdoc_00001_input.jpg",
      pred: "assets/demos/uvdoc_00001_pred.jpg",
      aad_img: "assets/demos/uvdoc_00001_aad.jpg",
      thumb: "assets/demos/uvdoc_00001_thumb.jpg",
      ms_ssim: 0.626309,
      ld: 1.624837,
      ad: 0.146023,
      aad: 0.08059,
      aad_h: 0.040078,
      aad_v: 0.051596,
    },
  };

  let heroCaseId = "docunet_1_1";
  let showcaseCaseId = "docunet_1_1";
  let showcaseCatFilter = "all";
  let showcaseMode = "pred";
  let studioCatFilter = "all";
  let studioActiveId = "docunet_1_1";
  let loadSampleIntoStudioFn = null;

  /* ---------- Compare Curtain Sliders ---------- */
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

  /* ---------- Lightbox Modal ---------- */
  function initLightbox() {
    const modal = document.getElementById("lightboxModal");
    const imgEl = document.getElementById("lightboxImg");
    const capEl = document.getElementById("lightboxCaption");
    const closeBtn = document.getElementById("lightboxCloseBtn");
    if (!modal || !imgEl) return;

    const openLightbox = (src, caption) => {
      if (!src) return;
      imgEl.src = src;
      capEl.textContent = caption || "";
      modal.classList.add("open");
    };

    const closeLightbox = () => {
      modal.classList.remove("open");
    };

    document.addEventListener("click", (e) => {
      const triggerWrap = e.target.closest("[data-lightbox-trigger]");
      if (triggerWrap) {
        const img = triggerWrap.querySelector("img");
        const panel = triggerWrap.closest(".figure-panel");
        const cap = panel ? panel.querySelector(".figure-caption")?.textContent?.trim() : img?.alt;
        if (img) openLightbox(img.src, cap);
        return;
      }
      const directImg = e.target.closest("img[data-lightbox-img]");
      if (directImg && directImg.src && directImg.style.display !== "none") {
        openLightbox(directImg.src, directImg.alt || "");
      }
    });

    if (closeBtn) closeBtn.addEventListener("click", closeLightbox);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("open")) {
        closeLightbox();
      }
    });
  }

  /* ---------- Hero Flagship Case Stage ---------- */
  function renderHeroCase() {
    const info = DEMOS[heroCaseId];
    if (!info) return;
    const catBadge = document.getElementById("heroCaseCat");
    const titleEl = document.getElementById("heroCaseTitle");
    const apEl = document.getElementById("heroCaseAp");
    const metricsEl = document.getElementById("heroMetricsTag");
    const beforeImg = document.getElementById("heroBeforeImg");
    const afterImg = document.getElementById("heroAfterImg");

    if (catBadge) {
      catBadge.textContent = info.category_label;
      catBadge.dataset.cat = info.category;
    }
    if (titleEl) titleEl.textContent = `${info.title} · ${info.subtitle}`;
    if (apEl) apEl.textContent = info.ap;
    if (metricsEl) {
      metricsEl.textContent = `AAD ${info.aad.toFixed(4)} · LD ${info.ld.toFixed(2)} · MS ${info.ms_ssim.toFixed(4)}`;
    }
    if (beforeImg) beforeImg.src = info.input;
    if (afterImg) afterImg.src = info.pred;

    document.querySelectorAll("#heroFlagshipRail .rail-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.heroCase === heroCaseId);
    });
  }

  function renderHeroRail() {
    const rail = document.getElementById("heroFlagshipRail");
    if (!rail) return;
    const entries = Object.entries(DEMOS).filter(([, v]) => v.hero);
    const chosen = entries.length >= 4 ? entries.slice(0, 4) : Object.entries(DEMOS).slice(0, 4);

    rail.innerHTML = "";
    for (const [id, info] of chosen) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `rail-card${id === heroCaseId ? " active" : ""}`;
      btn.dataset.heroCase = id;
      btn.innerHTML = `
        <img class="rail-thumb" src="${info.thumb || info.input}" alt="${info.title}" />
        <div class="rail-card-body">
          <div class="rail-card-top">
            <span class="rail-card-title">${info.title}</span>
            <span class="cat-badge" data-cat="${info.category}">${info.category_label}</span>
          </div>
          <div class="rail-card-sub">${info.subtitle || ""}</div>
          <div class="rail-card-meta">
            <span class="rail-score">AAD ${info.aad.toFixed(4)}</span>
            <span class="rail-sub">${info.ap.replace("AP = ", "AP ")}</span>
          </div>
        </div>
      `;
      btn.addEventListener("click", () => {
        heroCaseId = id;
        renderHeroCase();
      });
      rail.appendChild(btn);
    }
  }

  function initHeroTeaser() {
    renderHeroRail();
    renderHeroCase();
    const tryBtn = document.getElementById("heroTryStudioBtn");
    if (tryBtn) {
      tryBtn.addEventListener("click", () => {
        if (loadSampleIntoStudioFn) {
          loadSampleIntoStudioFn(heroCaseId, true);
        }
        document.getElementById("live-demo")?.scrollIntoView({ behavior: "smooth" });
      });
    }
  }

  /* ---------- Qualitative Inspection Showcase (12 Cases + Side Rail) ---------- */
  function renderShowcaseView() {
    const info = DEMOS[showcaseCaseId];
    if (!info) return;

    const catBadge = document.getElementById("showcaseCatBadge");
    const cap = document.getElementById("showcaseCaption");
    const apTag = document.getElementById("caseSettingTag");
    const modeLbl = document.getElementById("showcaseModeLabel");
    const rightTag = document.getElementById("showcaseRightTag");
    const sliderWrap = document.getElementById("showcaseSliderWrap");
    const threeUpWrap = document.getElementById("showcaseThreeUpWrap");

    const beforeImg = document.getElementById("showcaseBeforeImg");
    const afterImg = document.getElementById("showcaseAfterImg");
    const tIn = document.getElementById("threeUpInput");
    const tPred = document.getElementById("threeUpPred");
    const tAad = document.getElementById("threeUpAad");

    if (catBadge) {
      catBadge.textContent = info.category_label;
      catBadge.dataset.cat = info.category;
    }
    if (cap) cap.textContent = `${info.title} · ${info.subtitle}`;
    if (apTag) apTag.textContent = info.ap;

    if (showcaseMode === "threeup") {
      if (sliderWrap) sliderWrap.style.display = "none";
      if (threeUpWrap) threeUpWrap.style.display = "block";
      if (modeLbl) modeLbl.textContent = "3-Up Comparison (Click any panel to zoom)";
    } else {
      if (sliderWrap) sliderWrap.style.display = "block";
      if (threeUpWrap) threeUpWrap.style.display = "none";
      if (modeLbl) modeLbl.textContent = showcaseMode === "aad" ? "Input vs. AAD Error Heatmap" : "Input vs. Dewarped Output";
      if (rightTag) rightTag.textContent = showcaseMode === "aad" ? "AAD Heatmap" : "AADD Full";
    }

    if (beforeImg) beforeImg.src = info.input;
    if (afterImg) afterImg.src = showcaseMode === "aad" ? info.aad_img : info.pred;
    if (tIn) tIn.src = info.input;
    if (tPred) tPred.src = info.pred;
    if (tAad) tAad.src = info.aad_img;

    document.getElementById("mMs").textContent = info.ms_ssim.toFixed(4);
    document.getElementById("mLd").textContent = info.ld.toFixed(3);
    document.getElementById("mAd").textContent = info.ad.toFixed(4);
    document.getElementById("mAad").textContent = `${info.aad.toFixed(4)} (${info.aad_h.toFixed(3)} / ${info.aad_v.toFixed(3)})`;

    document.querySelectorAll("#showcaseCaseRail .rail-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.showcaseCase === showcaseCaseId);
    });
  }

  function renderShowcaseRail() {
    const rail = document.getElementById("showcaseCaseRail");
    const countLbl = document.getElementById("showcaseRailCount");
    if (!rail) return;

    const allEntries = Object.entries(DEMOS);
    const filtered = showcaseCatFilter === "all"
      ? allEntries
      : allEntries.filter(([, v]) => v.category === showcaseCatFilter);

    if (filtered.length && !filtered.some(([id]) => id === showcaseCaseId)) {
      showcaseCaseId = filtered[0][0];
    }
    if (countLbl) countLbl.textContent = `${filtered.length} shown`;

    // Update category filter pill counts dynamically
    const counts = { all: allEntries.length, docunet: 0, dir300: 0, docreal: 0, uvdoc: 0 };
    for (const [, v] of allEntries) {
      if (counts[v.category] !== undefined) counts[v.category]++;
    }
    document.querySelectorAll("#showcaseCategoryTabs .tab-btn").forEach((btn) => {
      const cat = btn.dataset.cat;
      const base = cat === "all" ? "All" : cat === "docunet" ? "DocUNet" : cat === "dir300" ? "DIR300" : cat === "docreal" ? "DocReal CN" : "UVDoc";
      btn.textContent = `${base} (${counts[cat] || 0})`;
    });

    rail.innerHTML = "";
    for (const [id, info] of filtered) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `rail-card${id === showcaseCaseId ? " active" : ""}`;
      btn.dataset.showcaseCase = id;
      btn.innerHTML = `
        <img class="rail-thumb" src="${info.thumb || info.input}" alt="${info.title}" loading="lazy" />
        <div class="rail-card-body">
          <div class="rail-card-top">
            <span class="rail-card-title">${info.title}</span>
            <span class="cat-badge" data-cat="${info.category}">${info.category_label}</span>
          </div>
          <div class="rail-card-sub">${info.subtitle || ""}</div>
          <div class="rail-card-meta">
            <span class="rail-score">AAD ${info.aad.toFixed(4)}</span>
            <span class="rail-sub">MS ${info.ms_ssim.toFixed(2)}</span>
          </div>
        </div>
      `;
      btn.addEventListener("click", () => {
        showcaseCaseId = id;
        renderShowcaseView();
      });
      rail.appendChild(btn);
    }
    renderShowcaseView();
  }

  function initShowcase() {
    document.querySelectorAll("#showcaseCategoryTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#showcaseCategoryTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        showcaseCatFilter = btn.dataset.cat;
        renderShowcaseRail();
      });
    });

    document.querySelectorAll("#modeTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#modeTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        showcaseMode = btn.dataset.mode;
        renderShowcaseView();
      });
    });

    const openStudioBtn = document.getElementById("openInStudioBtn");
    if (openStudioBtn) {
      openStudioBtn.addEventListener("click", () => {
        if (loadSampleIntoStudioFn) {
          loadSampleIntoStudioFn(showcaseCaseId, false);
        }
        document.getElementById("live-demo")?.scrollIntoView({ behavior: "smooth" });
      });
    }

    renderShowcaseRail();
  }

  /* ---------- Interactive Ablation: Baseline (w/o AL, AP) vs. AADD Full ---------- */
  let ablationCaseId = "docunet_1_1";
  let ablationMode = "pred";

  function formatPctGain(baseVal, fullVal, lowerBetter) {
    if (!baseVal || Number.isNaN(baseVal) || Number.isNaN(fullVal)) return "--";
    const pct = lowerBetter ? ((baseVal - fullVal) / baseVal) * 100.0 : ((fullVal - baseVal) / baseVal) * 100.0;
    const sign = pct >= 0 ? (lowerBetter ? "-" : "+") : (lowerBetter ? "+" : "-");
    return `${sign}${Math.abs(pct).toFixed(1)}%`;
  }

  function renderAblationCompare() {
    const info = DEMOS[ablationCaseId];
    if (!info || !info.base_pred) return;

    const bImg = document.getElementById("ablationBeforeImg");
    const aImg = document.getElementById("ablationAfterImg");
    const lTag = document.getElementById("ablationLeftTag");
    const rTag = document.getElementById("ablationRightTag");
    const meta = document.getElementById("ablationCaseMeta");

    if (bImg) bImg.src = ablationMode === "aad" ? info.base_aad_img : info.base_pred;
    if (aImg) aImg.src = ablationMode === "aad" ? info.aad_img : info.pred;
    if (lTag) lTag.textContent = ablationMode === "aad" ? "Baseline AAD Map" : "Baseline (w/o AL, AP)";
    if (rTag) rTag.textContent = ablationMode === "aad" ? "AADD Full AAD Map" : "AADD Full (AL + AP)";
    if (meta) meta.textContent = `${info.title} · ${info.ap}`;

    const setRow = (valId, gainId, bVal, fVal, dec, lowerBetter) => {
      const vEl = document.getElementById(valId);
      const gEl = document.getElementById(gainId);
      if (vEl) vEl.textContent = `${bVal.toFixed(dec)} → ${fVal.toFixed(dec)}`;
      if (gEl) gEl.textContent = formatPctGain(bVal, fVal, lowerBetter);
    };
    setRow("ablationAadDelta", "ablationAadGain", info.base_aad, info.aad, 4, true);
    setRow("ablationLdDelta", "ablationLdGain", info.base_ld, info.ld, 3, true);
    setRow("ablationAdDelta", "ablationAdGain", info.base_ad, info.ad, 4, true);
    setRow("ablationMsDelta", "ablationMsGain", info.base_ms_ssim, info.ms_ssim, 4, false);
  }

  function initAblationCompare() {
    document.querySelectorAll("#ablationCaseTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ablationCaseTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ablationCaseId = btn.dataset.ablationCase;
        renderAblationCompare();
      });
    });

    document.querySelectorAll("#ablationModeTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ablationModeTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        ablationMode = btn.dataset.ablationMode;
        renderAblationCompare();
      });
    });

    renderAblationCompare();
  }

  /* ---------- Benchmarks Filter (DocUNet, DIR300, UVDoc S1) ---------- */
  function initTableFilter() {
    const mainWrap = document.getElementById("mainBenchTableWrap");
    const uvWrap = document.getElementById("uvdocBenchTableWrap");
    const table = document.getElementById("quantTable");
    if (!table || !mainWrap || !uvWrap) return;

    document.querySelectorAll("#tableFilter .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#tableFilter .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const mode = btn.dataset.bench;
        if (mode === "uvdoc") {
          mainWrap.style.display = "none";
          uvWrap.style.display = "block";
        } else {
          uvWrap.style.display = "none";
          mainWrap.style.display = "block";
          table.querySelectorAll(".col-docunet").forEach((el) => el.classList.toggle("hidden-col", mode === "dir300"));
          table.querySelectorAll(".col-dir300").forEach((el) => el.classList.toggle("hidden-col", mode === "docunet"));
        }
      });
    });
  }

  /* ---------- BibTeX Tabs & Copy Buttons ---------- */
  function initBibTabs() {
    const codeBlock = document.getElementById("bibCodeBlock");
    if (!codeBlock) return;
    document.querySelectorAll("#bibTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#bibTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const key = btn.dataset.bib;
        if (BIBTEX_ENTRIES[key]) {
          codeBlock.textContent = BIBTEX_ENTRIES[key];
        }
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
          btn.textContent = "Copied!";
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

    async getSession(modelKey, onStatus, onProgress) {
      if (!window.ort) {
        throw new Error("ONNX Runtime Web failed to load from CDN.");
      }
      window.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      window.ort.env.wasm.numThreads = 1;

      if (this.sessions.has(modelKey)) {
        if (onProgress) onProgress(null);
        return this.sessions.get(modelKey);
      }

      const url = this.getModelUrl(modelKey);
      const label = modelKey === "wo_al" ? "aadd_wo_al.onnx" : "aadd_full.onnx";
      if (onStatus) onStatus(`Downloading ${label} (~31.6 MB, cached by browser)...`);
      if (onProgress) onProgress({ pct: 0, text: `Fetching ${label}...` });

      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch ${label} (${resp.status})`);
      }

      let buf;
      const contentLen = parseInt(resp.headers.get("content-length") || "0", 10);
      if (resp.body && typeof resp.body.getReader === "function") {
        const reader = resp.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.byteLength;
          if (onProgress) {
            const totalBytes = contentLen > 0 ? contentLen : 31601651;
            const pct = Math.min(99, Math.round((received / totalBytes) * 100));
            const mbDone = (received / (1024 * 1024)).toFixed(1);
            const mbTot = (totalBytes / (1024 * 1024)).toFixed(1);
            onProgress({ pct, text: `Downloading ${label} (${mbDone} / ${mbTot} MB)` });
          }
        }
        buf = new Uint8Array(received);
        let offset = 0;
        for (const chunk of chunks) {
          buf.set(chunk, offset);
          offset += chunk.byteLength;
        }
      } else {
        buf = new Uint8Array(await resp.arrayBuffer());
      }

      if (onProgress) onProgress({ pct: 100, text: `Initializing WASM runtime for ${label}...` });
      if (onStatus) onStatus(`Initializing WASM session for ${label}...`);
      const sess = await window.ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
      this.sessions.set(modelKey, sess);
      if (onProgress) onProgress(null);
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

    async dewarpBlob(blob, apMargins, modelKey, onStatus, onProgress) {
      const sess = await this.getSession(modelKey, onStatus, onProgress);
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
    const activeSampleTag = document.getElementById("studioActiveSampleTag");
    const studioSideBySide = document.getElementById("studioSideBySide");
    const studioSliderWrap = document.getElementById("studioSliderWrap");
    const studioCompareBefore = document.getElementById("studioCompareBefore");
    const studioCompareAfter = document.getElementById("studioCompareAfter");

    let activeBlob = null;
    let activeObjectUrl = null;
    let activeFilename = "document.png";
    let hasOutput = false;
    let studioViewMode = "side";

    const defaultOrigin =
      window.location.protocol.startsWith("http") &&
      !window.location.hostname.endsWith("hf.space") &&
      !window.location.hostname.endsWith("github.io")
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

    function updateStudioView() {
      if (studioViewMode === "slider" && hasOutput) {
        studioSideBySide.style.display = "none";
        studioSliderWrap.style.display = "block";
      } else {
        studioSliderWrap.style.display = "none";
        studioSideBySide.style.display = "grid";
      }
    }

    document.querySelectorAll("#studioViewTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#studioViewTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        studioViewMode = btn.dataset.studioView;
        if (studioViewMode === "slider" && !hasOutput) {
          inferMeta.textContent = "Run inference first to activate interactive slider comparison.";
        }
        updateStudioView();
      });
    });

    if (
      window.location.protocol.startsWith("http") &&
      !window.location.hostname.endsWith("hf.space") &&
      !window.location.hostname.endsWith("github.io")
    ) {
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

    function setInputFile(blob, name, labelTag) {
      activeBlob = blob;
      activeFilename = name || "document.png";
      hasOutput = false;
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
      if (studioCompareBefore) studioCompareBefore.src = objUrl;
      if (activeSampleTag) activeSampleTag.textContent = labelTag ? `(${labelTag})` : "(Custom Upload)";

      studioOutputImg.style.display = "none";
      studioOutputPlaceholder.style.display = "block";
      studioOutputPlaceholder.textContent = "Click 'Run AADD Dewarping' to rectify this document.";
      outDimLabel.textContent = "--";
      downloadOutBtn.style.display = "none";
      updateStudioView();
    }

    async function loadSampleIntoStudio(caseId, autoRun) {
      const info = DEMOS[caseId];
      if (!info) return;
      studioActiveId = caseId;
      document.querySelectorAll("#studioSampleRail .rail-card").forEach((c) => {
        c.classList.toggle("active", c.dataset.studioCase === caseId);
      });
      if (info.ap_value !== undefined) {
        presetSelect.value = info.ap_value;
      }
      try {
        const resp = await fetch(info.input);
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        setInputFile(blob, info.input.split("/").pop(), info.title);
        inferMeta.textContent = `Loaded ${info.title} (${info.ap}) — click 'Run AADD Dewarping' or inspect output.`;
        if (autoRun) {
          runBtn.click();
        }
      } catch (_err) {
        inferMeta.textContent = "Could not load bundled sample under file:// — drag & drop any local image instead.";
      }
    }
    loadSampleIntoStudioFn = loadSampleIntoStudio;

    function renderStudioSampleRail() {
      const rail = document.getElementById("studioSampleRail");
      if (!rail) return;
      const entries = Object.entries(DEMOS);
      const filtered = studioCatFilter === "all"
        ? entries
        : entries.filter(([, v]) => v.category === studioCatFilter);

      rail.innerHTML = "";
      for (const [id, info] of filtered) {
        const card = document.createElement("div");
        card.className = `rail-card${id === studioActiveId ? " active" : ""}`;
        card.dataset.studioCase = id;
        card.setAttribute("role", "button");
        card.setAttribute("tabindex", "0");
        card.innerHTML = `
          <img class="rail-thumb" src="${info.thumb || info.input}" alt="${info.title}" loading="lazy" />
          <div class="rail-card-body">
            <div class="rail-card-top">
              <span class="rail-card-title">${info.title}</span>
              <span class="cat-badge" data-cat="${info.category}">${info.category_label}</span>
            </div>
            <div class="rail-card-sub">${info.subtitle || ""}</div>
            <div class="rail-card-meta">
              <span class="rail-sub">${info.ap.replace("AP = ", "AP ")}</span>
              <button class="rail-run-btn" type="button" data-quick-run="${id}">Run →</button>
            </div>
          </div>
        `;
        card.addEventListener("click", (e) => {
          const quickRunBtn = e.target.closest("[data-quick-run]");
          if (quickRunBtn) {
            e.stopPropagation();
            loadSampleIntoStudio(id, true);
          } else {
            loadSampleIntoStudio(id, false);
          }
        });
        card.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            loadSampleIntoStudio(id, false);
          }
        });
        rail.appendChild(card);
      }
    }

    document.querySelectorAll("#studioCategoryTabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#studioCategoryTabs .tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        studioCatFilter = btn.dataset.cat;
        renderStudioSampleRail();
      });
    });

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
        studioActiveId = "";
        renderStudioSampleRail();
        setInputFile(e.dataTransfer.files[0], e.dataTransfer.files[0].name, null);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        studioActiveId = "";
        renderStudioSampleRail();
        setInputFile(fileInput.files[0], fileInput.files[0].name, null);
      }
    });

    runBtn.addEventListener("click", async () => {
      if (!activeBlob) {
        inferMeta.textContent = "Please choose an input document image or click a sample on the right.";
        return;
      }
      runBtn.disabled = true;
      runBtn.textContent = "Dewarping...";
      hasOutput = false;
      updateStudioView();
      studioOutputImg.style.display = "none";
      studioOutputPlaceholder.style.display = "block";

      const rawAp = presetSelect.value.trim();
      const apMargins = rawAp ? rawAp.split(",").map((x) => parseFloat(x.trim())).filter((x) => !Number.isNaN(x)) : [];
      const modelKey = modelSelect.value;

      try {
        let outUrl, outW, outH, elapsedText;
        if (engineSelect.value === "onnx") {
          const progWrap = document.getElementById("onnxProgressWrap");
          const progBar = document.getElementById("onnxProgressBar");
          const progText = document.getElementById("onnxProgressText");
          const progPct = document.getElementById("onnxProgressPct");
          const res = await BrowserAADDEngine.dewarpBlob(
            activeBlob,
            apMargins,
            modelKey,
            (msg) => {
              studioOutputPlaceholder.textContent = msg;
              inferMeta.textContent = msg;
            },
            (p) => {
              if (!progWrap) return;
              if (!p) {
                progWrap.style.display = "none";
                return;
              }
              progWrap.style.display = "block";
              if (progBar) progBar.style.width = `${p.pct}%`;
              if (progText) progText.textContent = p.text;
              if (progPct) progPct.textContent = `${p.pct}%`;
            }
          );
          outUrl = res.dataUrl;
          outW = res.width;
          outH = res.height;
          elapsedText = `Completed in browser (${res.elapsedMs} ms) | model=${modelKey} | ap_margins=${JSON.stringify(apMargins)}`;
          apiDot.className = "status-dot online";
          apiStatusText.textContent = "Ready · In-Browser ONNX Runtime (WASM)";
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
          outUrl = `data:image/png;base64,${data.image_base64}`;
          outW = data.width;
          outH = data.height;
          elapsedText = `Completed in ${data.elapsed_ms} ms | model=${data.model} | ap_margins=${JSON.stringify(data.ap_margins)}`;
        }

        studioOutputImg.src = outUrl;
        studioOutputImg.style.display = "block";
        studioOutputPlaceholder.style.display = "none";
        if (studioCompareAfter) studioCompareAfter.src = outUrl;
        hasOutput = true;
        outDimLabel.textContent = `${outW} × ${outH}`;
        downloadOutBtn.href = outUrl;
        downloadOutBtn.style.display = "inline-flex";
        inferMeta.textContent = elapsedText;
        updateStudioView();
      } catch (err) {
        studioOutputPlaceholder.textContent = `Error: ${err.message}`;
        inferMeta.textContent = `Inference failed (${err.message}).`;
      } finally {
        runBtn.disabled = false;
        runBtn.textContent = "Run AADD Dewarping";
      }
    });

    renderStudioSampleRail();
    if (window.location.protocol.startsWith("http")) {
      loadSampleIntoStudio("docunet_1_1", false);
    }
    return renderStudioSampleRail;
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSliders();
    initLightbox();
    initHeroTeaser();
    initShowcase();
    initAblationCompare();
    initTableFilter();
    initBibTabs();
    initCopyButtons();
    const refreshStudioRail = initStudio();

    fetch("assets/demos/demos.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((json) => {
        if (json && typeof json === "object" && Object.keys(json).length > 0) {
          DEMOS = json;
          renderHeroRail();
          renderHeroCase();
          renderShowcaseRail();
          renderAblationCompare();
          if (refreshStudioRail) refreshStudioRail();
        }
      })
      .catch(() => {});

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
