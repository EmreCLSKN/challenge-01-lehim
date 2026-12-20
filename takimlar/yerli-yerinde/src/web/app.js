(() => {
  "use strict";

  const STATE_META = {
    ok: { label: "Doğru", short: "Doğru" },
    missing: { label: "Eksik", short: "Eksik" },
    extra: { label: "Fazla", short: "Fazla" },
    wrong: { label: "Yanlış", short: "Yanlış" },
  };

  const TOOL_HINTS = {
    inspect: "Bir göz seçip detayını inceleyin veya yukarıdaki araçla tek tıkla parça değiştirin.",
    restore: "Doğru Yap aktif: Herhangi bir göze tıklayarak referans parçasına geri döndürün.",
    remove: "Eksik Yap aktif: Tıklanan gözdeki parça çıkarılır ve gerçek motor yeniden değerlendirir.",
    wrong: "Yanlış Parça aktif: Tıklanan göze farklı bir parça yerleştirilir.",
    extra: "Fazla Ekle aktif: Boş veya seçili göze fazladan bir parça yerleştirilir.",
    swap: "Yer Değiştir aktif: Önce birinci göze, sonra ikinci göze tıklayarak yer değiştirin.",
  };

  const els = {
    modeBtns: Array.from(document.querySelectorAll(".mode-btn")),
    viewBtns: Array.from(document.querySelectorAll(".view-btn")),
    scenarioBtns: Array.from(document.querySelectorAll(".chip-btn")),
    toolBtns: Array.from(document.querySelectorAll(".tool-btn")),
    quickBtns: Array.from(document.querySelectorAll(".mini-btn")),

    topMode: document.getElementById("top-mode"),
    topEngine: document.getElementById("top-engine"),
    topMs: document.getElementById("top-ms"),
    pdfLink: document.getElementById("pdf-link"),

    stageFrame: document.getElementById("stage-frame"),
    stageBadge: document.getElementById("stage-badge"),
    gridImg: document.getElementById("grid-img"),
    gridOverlay: document.getElementById("grid-overlay"),
    placeholder: document.getElementById("stage-placeholder"),
    placeholderTitle: document.getElementById("placeholder-title"),
    placeholderDesc: document.getElementById("placeholder-desc"),
    pipWrap: document.getElementById("pip-wrap"),
    browserVideo: document.getElementById("browser-video"),

    splitPanel: document.getElementById("split-panel"),
    splitRefImg: document.getElementById("split-ref-img"),
    splitRefEmpty: document.getElementById("split-ref-empty"),
    splitNowImg: document.getElementById("split-now-img"),
    splitNowEmpty: document.getElementById("split-now-empty"),

    controlsDemo: document.getElementById("controls-demo"),
    controlsBrowser: document.getElementById("controls-browser"),
    controlsUsb: document.getElementById("controls-usb"),
    toolHint: document.getElementById("tool-hint"),

    btnBrowserToggle: document.getElementById("btn-browser-toggle"),
    btnBrowserRef: document.getElementById("btn-browser-ref"),
    btnBrowserClear: document.getElementById("btn-browser-clear"),

    usbDevice: document.getElementById("usb-device"),
    btnUsbToggle: document.getElementById("btn-usb-toggle"),
    btnUsbRef: document.getElementById("btn-usb-ref"),
    btnUsbClear: document.getElementById("btn-usb-clear"),

    btnQuickRef: document.getElementById("btn-quick-ref"),
    verdictCard: document.getElementById("verdict-card"),
    verdictCounts: document.getElementById("verdict-counts"),
    verdictTitle: document.getElementById("verdict-title"),
    verdictMessage: document.getElementById("verdict-message"),

    actionsCount: document.getElementById("actions-count"),
    btnFirstError: document.getElementById("btn-first-error"),
    actionsList: document.getElementById("actions-list"),
    actionsEmpty: document.getElementById("actions-empty"),

    mInfer: document.getElementById("m-infer"),
    mAlign: document.getElementById("m-align"),
    mEngine: document.getElementById("m-engine"),
    mFlow: document.getElementById("m-flow"),

    refThumb: document.getElementById("ref-thumb"),
    refThumbEmpty: document.getElementById("ref-thumb-empty"),
    refSource: document.getElementById("ref-source"),

    inspectorSlot: document.getElementById("inspector-slot"),
    inspectorPairSwitch: document.getElementById("inspector-pair-switch"),
    inspectorState: document.getElementById("inspector-state"),
    inspectorDist: document.getElementById("inspector-dist"),
    inspectorQuick: document.getElementById("inspector-quick"),
    btnCropZoom: document.getElementById("btn-crop-zoom"),
    cropZoomables: Array.from(document.querySelectorAll(".crop-zoomable")),
    cropRef: document.getElementById("crop-ref"),
    cropRefEmpty: document.getElementById("crop-ref-empty"),
    cropNow: document.getElementById("crop-now"),
    cropNowEmpty: document.getElementById("crop-now-empty"),

    cropModal: document.getElementById("crop-modal"),
    modalTitle: document.getElementById("modal-title"),
    modalMeta: document.getElementById("modal-meta"),
    modalPairSwitch: document.getElementById("modal-pair-switch"),
    btnModalClose: document.getElementById("btn-modal-close"),
    modalCropRef: document.getElementById("modal-crop-ref"),
    modalCropRefEmpty: document.getElementById("modal-crop-ref-empty"),
    modalCropNow: document.getElementById("modal-crop-now"),
    modalCropNowEmpty: document.getElementById("modal-crop-now-empty"),

    toast: document.getElementById("toast"),
  };

  const app = {
    state: null,
    view: "live",
    tool: "inspect",
    selectedSlot: "A1",
    highlightedSlots: [],
    activeActionIndex: -1,
    lastAutoFocusKey: null,
    swapSource: null,
    lastRefImage: null,
    lastNowImage: null,
    refImgObj: new Image(),
    nowImgObj: new Image(),
    refImgSrcLoaded: null,
    nowImgSrcLoaded: null,

    browserStream: null,
    browserRunning: false,
    browserMuted: false,
    browserStreamId: 0,
    browserReqId: 0,
    browserAbort: null,
    browserCanvas: document.createElement("canvas"),
    browserPendingRef: false,
    browserPendingRefToken: null,
    browserPendingRefStartedAt: 0,
    browserTimer: null,
    browserBusy: false,
    browserLastVideoTime: null,
    browserLastVideoAdvanceAt: 0,

    usbRunId: 0,
    usbAbort: null,
    usbTimer: null,
    usbBusy: false,
    usbPendingRef: false,
    usbPendingRefToken: null,
    usbPendingRefStartedAt: 0,
    confirmedRefSeq: 0,
    refUncertain: false,
    clientId: (
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? `c-${crypto.randomUUID().replace(/-/g, "").slice(0, 16)}`
        : `c-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`
    ),
    serverModeGen: 0,
    liveFrameSeq: 0,
    refTokenSeq: 0,
    liveLastFreshAt: 0,
    stallWatchdog: null,
    toastTimer: null,
    cropModalOpen: false,
    cropModalOpener: null,
  };

  function invalidateBrowserRequests() {
    app.browserReqId += 1;
    if (app.browserAbort) {
      app.browserAbort.abort();
      app.browserAbort = null;
    }
    app.browserBusy = false;
  }

  function invalidateUsbRequests() {
    app.usbRunId += 1;
    if (app.usbAbort) {
      app.usbAbort.abort();
      app.usbAbort = null;
    }
    app.usbBusy = false;
  }

  function nextRefToken(prefix) {
    app.refTokenSeq += 1;
    return `${prefix}-${app.clientId}-${app.refTokenSeq}`;
  }

  function cancelPendingRef(reason = null, { mode = null, showWarn = true } = {}) {
    let hadPending = false;
    if (!mode || mode === "browser") {
      if (app.browserPendingRef) hadPending = true;
      app.browserPendingRef = false;
      app.browserPendingRefToken = null;
      app.browserPendingRefStartedAt = 0;
    }
    if (!mode || mode === "usb") {
      if (app.usbPendingRef) hadPending = true;
      app.usbPendingRef = false;
      app.usbPendingRefToken = null;
      app.usbPendingRefStartedAt = 0;
    }
    if (hadPending && showWarn && reason) {
      showToast(reason);
    }
    return hadPending;
  }

  function startStallWatchdog() {
    if (app.stallWatchdog) return;
    app.liveLastFreshAt = Date.now();
    app.stallWatchdog = setInterval(() => {
      const s = app.state;
      if (!s || s.mode === "demo") return;
      const liveActive =
        (s.mode === "browser" && app.browserRunning) ||
        (s.mode === "usb" && s.usb_active);
      const pendingActive =
        (s.mode === "browser" && app.browserPendingRef) ||
        (s.mode === "usb" && app.usbPendingRef);
      if (!liveActive || (!s.decision && !pendingActive)) return;
      if (Date.now() - app.liveLastFreshAt > 2000) {
        if (s.mode === "browser") {
          invalidateBrowserRequests();
          cancelPendingRef(
            "Akış geciktiği için referans isteği iptal edildi. Akış düzelince doğru kiti kontrol edip yeniden 'Referans Al' düğmesine basın.",
            { mode: "browser" }
          );
          clearLocalDecision("stale_frame", "Akış durdu — önceki karar temizlendi.");
          scheduleBrowserFrame(150);
        } else if (s.mode === "usb") {
          invalidateUsbRequests();
          cancelPendingRef(
            "Akış geciktiği için USB referans isteği iptal edildi. Akış düzelince doğru kiti kontrol edip yeniden 'Referans Al' düğmesine basın.",
            { mode: "usb" }
          );
          clearLocalDecision("stale_frame", "Akış durdu — önceki karar temizlendi.");
          scheduleUsbStep(150);
        }
      }
    }, 350);
  }

  function stopStallWatchdog() {
    if (app.stallWatchdog) {
      clearInterval(app.stallWatchdog);
      app.stallWatchdog = null;
    }
  }

  function clearLocalDecision(status, message) {
    app.lastNowImage = null;
    syncCropImages();
    if (!app.state) return;
    app.state = {
      ...app.state,
      status,
      message,
      decision: null,
      now_image: null,
      metrics: {
        ...(app.state.metrics || {}),
        infer_ms: null,
      },
    };
    render();
  }

  async function fetchWithTimeout(url, options = {}, timeoutMs = 5000, externalController = null) {
    const controller = externalController || new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      return await fetch(url, {
        cache: "no-store",
        ...options,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timer);
    }
  }

  function showToast(msg) {
    els.toast.textContent = msg;
    els.toast.classList.remove("is-hidden");
    clearTimeout(app.toastTimer);
    app.toastTimer = setTimeout(() => {
      els.toast.classList.add("is-hidden");
    }, 3400);
  }

  async function apiJson(url, options = {}, timeoutMs = 5000, externalController = null) {
    const resp = await fetchWithTimeout(
      url,
      {
        ...options,
        headers: {
          "Content-Type": "application/json",
          ...(options.headers || {}),
        },
      },
      timeoutMs,
      externalController
    );
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Sunucu hatası (${resp.status})`);
    }
    return data;
  }

  function buildGridCells(slots) {
    els.gridOverlay.innerHTML = "";
    slots.forEach((slot) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cell state-cleared";
      btn.dataset.slot = slot;
      btn.setAttribute("role", "gridcell");
      btn.innerHTML =
        `<div class="cell-top">` +
        `<span class="cell-slot">${slot}</span>` +
        `<span class="cell-dist"></span>` +
        `</div>` +
        `<span class="cell-tag">Beklemede</span>`;
      btn.addEventListener("click", () => onCellClick(slot));
      btn.addEventListener("keydown", (ev) => onCellKeydown(ev, slot));
      els.gridOverlay.appendChild(btn);
    });
  }

  function parseActionSlots(text) {
    const matches = String(text || "").match(/\b([A-C][1-4])\b/g) || [];
    const unique = [];
    matches.forEach((m) => {
      if (!unique.includes(m)) unique.push(m);
    });
    return unique;
  }

  function syncCropImages() {
    if (app.lastRefImage !== app.refImgSrcLoaded) {
      app.refImgSrcLoaded = app.lastRefImage;
      if (app.lastRefImage) {
        app.refImgObj.onload = () => {
          if (app.state) renderCropPair(app.state);
        };
        app.refImgObj.src = app.lastRefImage;
      } else {
        app.refImgObj.removeAttribute("src");
      }
    }
    if (app.lastNowImage !== app.nowImgSrcLoaded) {
      app.nowImgSrcLoaded = app.lastNowImage;
      if (app.lastNowImage) {
        app.nowImgObj.onload = () => {
          if (app.state) renderCropPair(app.state);
        };
        app.nowImgObj.src = app.lastNowImage;
      } else {
        app.nowImgObj.removeAttribute("src");
      }
    }
  }

  function focusFirstError(s) {
    if (!s || !s.decision) return false;
    const actions = Array.isArray(s.decision.actions) ? s.decision.actions : [];
    if (actions.length > 0) {
      const slots = parseActionSlots(actions[0]);
      if (slots.length > 0) {
        app.activeActionIndex = 0;
        app.highlightedSlots = slots;
        app.selectedSlot = slots[0];
        return true;
      }
    }
    const cells = Array.isArray(s.decision.cells) ? s.decision.cells : [];
    const firstBad = cells.find((c) => c.state !== "ok");
    if (firstBad) {
      app.activeActionIndex = -1;
      app.highlightedSlots = [firstBad.slot];
      app.selectedSlot = firstBad.slot;
      return true;
    }
    return false;
  }

  function onCellKeydown(ev, slot) {
    const grid = (app.state && app.state.grid) || [
      "A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4",
    ];
    const idx = grid.indexOf(slot);
    if (idx < 0) return;
    let nextIdx = null;
    if (ev.key === "ArrowRight") nextIdx = idx % 4 < 3 ? idx + 1 : idx;
    else if (ev.key === "ArrowLeft") nextIdx = idx % 4 > 0 ? idx - 1 : idx;
    else if (ev.key === "ArrowDown") nextIdx = idx + 4 < grid.length ? idx + 4 : idx;
    else if (ev.key === "ArrowUp") nextIdx = idx - 4 >= 0 ? idx - 4 : idx;
    if (nextIdx === null || nextIdx === idx) return;
    ev.preventDefault();
    const targetSlot = grid[nextIdx];
    app.selectedSlot = targetSlot;
    app.highlightedSlots = [];
    app.activeActionIndex = -1;
    render();
    const targetBtn = els.gridOverlay.querySelector(`.cell[data-slot="${targetSlot}"]`);
    if (targetBtn) targetBtn.focus();
  }

  function mergeState(next, { syncConfirmedRef = false } = {}) {
    if (!next) return;
    if (next.stale_request) return;
    if (typeof next.mode_gen === "number") {
      app.serverModeGen = next.mode_gen;
    }
    if (next.foreign_reference) {
      app.confirmedRefSeq = 0;
      app.refUncertain = false;
      app.lastRefImage = null;
    } else if (syncConfirmedRef || next.mode === "demo") {
      app.confirmedRefSeq = next.has_reference ? (next.ref_seq || 0) : 0;
      app.refUncertain = false;
    } else if (!next.has_reference) {
      app.confirmedRefSeq = 0;
      app.refUncertain = false;
    } else if (
      typeof next.ref_seq === "number" &&
      next.ref_seq !== app.confirmedRefSeq
    ) {
      app.refUncertain = true;
      app.lastRefImage = null;
      next = {
        ...next,
        status: "ref_uncertain",
        decision: null,
        message:
          "Önceki referans kaydının yanıtı alınamadığı için sunucudaki referans doğrulanamadı. Doğru kiti yerleştirip 'Referans Al' düğmesine yeniden basın.",
      };
    }

    if (next.ref_image && !app.refUncertain) {
      app.lastRefImage = next.ref_image;
    } else if (!next.has_reference || app.refUncertain) {
      app.lastRefImage = null;
    }
    if (next.now_image) {
      app.lastNowImage = next.now_image;
    } else if (
      next.status === "no_markers" ||
      next.status === "stale_frame" ||
      next.status === "camera_idle" ||
      next.status === "demo_unavailable"
    ) {
      app.lastNowImage = null;
    }
    app.state = next;
    syncCropImages();
    if (!els.gridOverlay.children.length && Array.isArray(next.grid)) {
      buildGridCells(next.grid);
    }
    if (next.decision && !next.decision.ok && Array.isArray(next.decision.cells)) {
      const badSlots = next.decision.cells.filter((c) => c.state !== "ok").map((c) => c.slot);
      const focusKey = `${next.mode}:${next.scenario}:${badSlots.join(",")}`;
      if (focusKey !== app.lastAutoFocusKey) {
        app.lastAutoFocusKey = focusKey;
        if (!badSlots.includes(app.selectedSlot)) {
          focusFirstError(next);
        } else {
          app.highlightedSlots = [];
          app.activeActionIndex = -1;
        }
      }
    } else {
      app.lastAutoFocusKey = null;
      app.highlightedSlots = [];
      app.activeActionIndex = -1;
    }
    render();
  }

  function render() {
    const s = app.state;
    if (!s) return;

    // Top bar
    const modeLabel =
      s.mode === "demo"
        ? "Prova"
        : s.mode === "browser"
        ? app.browserRunning ? "Canlı · Tarayıcı" : "Tarayıcı · Kapalı"
        : s.usb_active ? "Canlı · USB" : "USB · Kapalı";
    els.topMode.textContent = modeLabel;
    els.topMode.parentElement.classList.toggle(
      "is-live",
      (s.mode === "browser" && app.browserRunning) || (s.mode === "usb" && s.usb_active)
    );
    els.topEngine.textContent = s.engine_name || "—";
    const inferMs = s.metrics && s.metrics.infer_ms != null ? `${s.metrics.infer_ms.toFixed(1)} ms` : "— ms";
    els.topMs.textContent = inferMs;
    els.pdfLink.classList.toggle("is-hidden", s.pdf_available === false);

    // Mode tabs & control panels
    els.modeBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.mode === s.mode));
    els.controlsDemo.classList.toggle("is-hidden", s.mode !== "demo");
    els.controlsBrowser.classList.toggle("is-hidden", s.mode !== "browser");
    els.controlsUsb.classList.toggle("is-hidden", s.mode !== "usb");
    els.inspectorQuick.classList.toggle("is-hidden", s.mode !== "demo");

    els.scenarioBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.scenario === s.scenario));
    els.toolBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.tool === app.tool));

    // View tabs
    els.viewBtns.forEach((b) => b.classList.toggle("is-active", b.dataset.view === app.view));
    const isSplit = app.view === "split";
    els.stageFrame.classList.toggle("is-hidden", isSplit);
    els.splitPanel.classList.toggle("is-hidden", !isSplit);

    // Stage images
    const showRefOnMain = app.view === "ref";
    const mainSrc = showRefOnMain ? app.lastRefImage : app.lastNowImage;
    if (mainSrc) {
      els.gridImg.src = mainSrc;
      els.gridImg.classList.remove("is-empty");
    } else {
      els.gridImg.removeAttribute("src");
      els.gridImg.classList.add("is-empty");
    }

    // Split panel images
    if (app.lastRefImage) {
      els.splitRefImg.src = app.lastRefImage;
      els.splitRefEmpty.classList.add("is-hidden");
    } else {
      els.splitRefImg.removeAttribute("src");
      els.splitRefEmpty.classList.remove("is-hidden");
    }
    if (app.lastNowImage) {
      els.splitNowImg.src = app.lastNowImage;
      els.splitNowEmpty.classList.add("is-hidden");
    } else {
      els.splitNowImg.removeAttribute("src");
      els.splitNowEmpty.classList.remove("is-hidden");
    }

    // Placeholder & PiP
    const showPlaceholder = !mainSrc && !isSplit;
    els.placeholder.classList.toggle("is-hidden", !showPlaceholder);
    if (showPlaceholder) {
      if (showRefOnMain) {
        els.placeholderTitle.textContent = "Referans Henüz Alınmadı";
        els.placeholderDesc.textContent = "Altlığı hizaladıktan sonra 'Referans Al' düğmesine basın.";
      } else if (s.status === "no_markers") {
        els.placeholderTitle.textContent = "İşaret Kaybı — Karar Temizlendi";
        els.placeholderDesc.textContent = s.message || "Dört köşe ArUco işaretini görünür tutun.";
      } else if (s.status === "stale_frame") {
        els.placeholderTitle.textContent = "Akış Durdu — Karar Temizlendi";
        els.placeholderDesc.textContent = s.message || "Kameradan yeni canlı kare bekleniyor.";
      } else if (s.status === "demo_unavailable") {
        els.placeholderTitle.textContent = "Prova Görselleri Hazır Değil";
        els.placeholderDesc.textContent = s.message || "model/prova görselleri bekleniyor.";
      } else if (s.mode === "browser") {
        els.placeholderTitle.textContent = app.browserRunning ? "Altlık Bekleniyor" : "Tarayıcı Kamerası Kapalı";
        els.placeholderDesc.textContent = app.browserRunning
          ? "Dört köşe işaretli A4 altlığı kameraya gösterin."
          : "Kamera yalnızca sizin onayınızla açılır. Kareler yalnızca yerel sunucuya bellekte gider.";
      } else {
        els.placeholderTitle.textContent = s.usb_active ? "USB Kare Bekleniyor" : "Kart USB Kamerası Kapalı";
        els.placeholderDesc.textContent = s.usb_active
          ? "Dört köşe işaretli A4 altlığı kameraya gösterin."
          : "Kamera yalnızca siz başlattığınızda açılır. Kareler diske yazılmaz.";
      }
    }
    els.pipWrap.classList.toggle("is-hidden", !(s.mode === "browser" && app.browserRunning));

    // Stage badge
    renderStatusBadge(s);

    // Cell overlays (decision is ALWAYS null on moving / no_markers / no_reference / camera_idle)
    const cellsBySlot = {};
    if (s.decision && Array.isArray(s.decision.cells)) {
      s.decision.cells.forEach((c) => {
        cellsBySlot[c.slot] = c;
      });
    }
    const overlayMuted = showRefOnMain || !s.decision;
    Array.from(els.gridOverlay.children).forEach((el) => {
      const slot = el.dataset.slot;
      const cellData = overlayMuted ? null : cellsBySlot[slot];
      el.classList.remove("state-ok", "state-missing", "state-extra", "state-wrong", "state-cleared");
      el.classList.toggle("is-selected", slot === app.selectedSlot);
      el.classList.toggle("is-action-focus", app.highlightedSlots.includes(slot));
      el.classList.toggle("is-swap-source", slot === app.swapSource);
      el.setAttribute("aria-selected", slot === app.selectedSlot ? "true" : "false");

      const distEl = el.querySelector(".cell-dist");
      const tagEl = el.querySelector(".cell-tag");

      if (showRefOnMain) {
        el.classList.add("state-cleared");
        distEl.textContent = "";
        tagEl.textContent = "Referans";
      } else if (!cellData) {
        el.classList.add("state-cleared");
        distEl.textContent = "";
        if (s.status === "moving") {
          tagEl.textContent = "Hareket";
        } else if (s.status === "ref_uncertain") {
          tagEl.textContent = "Referans belirsiz";
        } else if (s.status === "stale_frame") {
          tagEl.textContent = "Akış durdu";
        } else if (
          s.status === "reference_saved" ||
          s.status === "stabilizing" ||
          s.status === "unstable"
        ) {
          tagEl.textContent = "Doğrulama";
        } else {
          tagEl.textContent = "—";
        }
      } else {
        el.classList.add(`state-${cellData.state}`);
        distEl.textContent = typeof cellData.distance === "number" ? `d=${cellData.distance.toFixed(2)}` : "";
        tagEl.textContent = (STATE_META[cellData.state] || {}).short || cellData.state;
      }
    });

    // Verdict card
    renderVerdict(s);

    // Actions list (cleared whenever s.decision is null)
    const actions = s.decision && Array.isArray(s.decision.actions) ? s.decision.actions : [];
    els.actionsCount.textContent = String(actions.length);
    els.btnFirstError.classList.toggle("is-hidden", actions.length === 0);
    els.actionsList.innerHTML = "";
    if (actions.length > 0) {
      els.actionsEmpty.classList.add("is-hidden");
      actions.forEach((txt, idx) => {
        const li = document.createElement("li");
        const slots = parseActionSlots(txt);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "action-btn";
        if (idx === app.activeActionIndex) btn.classList.add("is-active");
        btn.setAttribute("aria-label", `Adım ${idx + 1}: ${txt}`);

        const stepEl = document.createElement("span");
        stepEl.className = "action-step";
        stepEl.textContent = `${idx + 1}.`;
        btn.appendChild(stepEl);

        if (slots.length > 0) {
          const badgeEl = document.createElement("span");
          badgeEl.className = "action-slots";
          badgeEl.textContent = slots.join(" ↔ ");
          btn.appendChild(badgeEl);
        }

        const textEl = document.createElement("span");
        textEl.className = "action-text";
        textEl.textContent = txt;
        btn.appendChild(textEl);

        btn.addEventListener("click", () => {
          app.activeActionIndex = idx;
          app.highlightedSlots = slots;
          if (slots.length > 0) {
            app.selectedSlot = slots[0];
          }
          render();
        });
        li.appendChild(btn);
        els.actionsList.appendChild(li);
      });
    } else {
      els.actionsEmpty.classList.remove("is-hidden");
      if (s.status === "ref_uncertain") {
        els.actionsEmpty.textContent =
          "Referans doğrulanamadı; doğru kit ile yeniden 'Referans Al' düğmesine basın.";
      } else if (
        s.status === "moving" ||
        s.status === "no_markers" ||
        s.status === "stale_frame" ||
        s.status === "unstable"
      ) {
        els.actionsEmpty.textContent = "Önceki karar temizlendi; yeni karar bekleniyor.";
      } else if (s.status === "reference_saved" || s.status === "stabilizing") {
        els.actionsEmpty.textContent = "Yeni kararlı kare doğrulanıyor; henüz onay verilmedi.";
      } else if (s.decision && s.decision.ok) {
        els.actionsEmpty.textContent = "Düzeltme gerekmiyor — tüm gözler referansla uyumlu.";
      } else {
        els.actionsEmpty.textContent = "Aktif düzeltme önerisi yok.";
      }
    }

    // Telemetry
    const m = s.metrics || {};
    els.mInfer.textContent = m.infer_ms != null ? `${m.infer_ms.toFixed(2)} ms` : "—";
    els.mAlign.textContent = m.align_ms != null ? `${m.align_ms.toFixed(1)} ms` : "—";
    els.mEngine.textContent = s.engine_name || "—";
    if (m.fps != null) {
      const mot = m.motion_score != null ? ` · Δ${m.motion_score.toFixed(1)}` : "";
      els.mFlow.textContent = `${m.fps.toFixed(1)} FPS${mot}`;
    } else if (s.mode === "demo") {
      els.mFlow.textContent = s.custom_edits > 0 ? `Özel (${s.custom_edits})` : "Sentetik";
    } else {
      els.mFlow.textContent = "—";
    }

    // Reference preview
    if (app.lastRefImage && s.has_reference && !app.refUncertain) {
      els.refThumb.src = app.lastRefImage;
      els.refThumbEmpty.classList.add("is-hidden");
    } else {
      els.refThumb.removeAttribute("src");
      els.refThumbEmpty.classList.remove("is-hidden");
    }
    els.refSource.textContent = app.refUncertain
      ? "Doğrulanmadı — yeniden Referans Al"
      : s.has_reference && s.ref_source
      ? s.ref_source
      : "Henüz alınmadı";

    // Camera buttons
    els.btnBrowserToggle.textContent = app.browserRunning
      ? "Tarayıcı Kamerasını Durdur"
      : "Tarayıcı Kamerasını Başlat";
    els.btnBrowserToggle.classList.toggle("btn-danger", app.browserRunning);
    els.btnBrowserToggle.classList.toggle("btn-primary", !app.browserRunning);
    els.btnBrowserRef.disabled = !app.browserRunning || app.browserPendingRef;
    els.btnBrowserRef.textContent = app.browserPendingRef ? "Referans Bekleniyor…" : "Referans Al";
    els.btnBrowserRef.classList.toggle("is-pending", app.browserPendingRef);

    els.btnUsbToggle.textContent = s.usb_active
      ? "Kart Kamerasını Durdur"
      : "Kart Kamerasını Başlat";
    els.btnUsbToggle.classList.toggle("btn-danger", s.usb_active);
    els.btnUsbToggle.classList.toggle("btn-primary", !s.usb_active);
    els.btnUsbRef.disabled = !s.usb_active || app.usbPendingRef;
    els.btnUsbRef.textContent = app.usbPendingRef ? "Referans Bekleniyor…" : "Referans Al";
    els.btnUsbRef.classList.toggle("is-pending", app.usbPendingRef);
    els.usbDevice.disabled = s.usb_active;
    if (s.usb_active && s.usb_device != null) {
      els.usbDevice.value = String(s.usb_device);
    }

    const canCaptureRef =
      (s.mode === "demo" && !!app.lastNowImage) ||
      (s.mode === "browser" && app.browserRunning && !app.browserPendingRef) ||
      (s.mode === "usb" && s.usb_active && !app.usbPendingRef);
    const anyPendingRef =
      (s.mode === "browser" && app.browserPendingRef) ||
      (s.mode === "usb" && app.usbPendingRef);
    els.btnQuickRef.disabled = !canCaptureRef;
    els.btnQuickRef.textContent = anyPendingRef ? "Bekleniyor…" : "Referans Al";
    els.btnQuickRef.classList.toggle("is-pending", anyPendingRef);

    // Inspector
    renderInspector(cellsBySlot[app.selectedSlot] || null, s);
  }

  function renderStatusBadge(s) {
    const badge = els.stageBadge;
    badge.className = "status-chip";
    if (s.status === "ready" && s.decision && s.decision.ok) {
      badge.classList.add("status-ok");
      badge.textContent = "Hizalı · Uyumlu";
    } else if (s.status === "ready" && s.decision && !s.decision.ok) {
      badge.classList.add("status-error");
      badge.textContent = "Hizalı · Fark Var";
    } else if (s.status === "moving") {
      badge.classList.add("status-warn");
      badge.textContent = "Hareket — Karar Temizlendi";
    } else if (s.status === "no_markers") {
      badge.classList.add("status-warn");
      badge.textContent = "İşaret Kaybı — Karar Temizlendi";
    } else if (s.status === "ref_uncertain") {
      badge.classList.add("status-warn");
      badge.textContent = "Referans Belirsiz — Yeniden Alın";
    } else if (s.status === "stale_frame") {
      badge.classList.add("status-warn");
      badge.textContent = "Akış Durdu — Karar Temizlendi";
    } else if (s.status === "unstable") {
      badge.classList.add("status-warn");
      badge.textContent = "Karar Değişiyor — Doğrulanıyor";
    } else if (s.status === "reference_saved" || s.status === "stabilizing") {
      badge.classList.add("status-neutral");
      badge.textContent = "Hizalı · Kararlı Kare Bekleniyor";
    } else if (s.status === "no_reference") {
      badge.classList.add("status-neutral");
      badge.textContent = "Hizalı · Referans Bekleniyor";
    } else if (s.status === "demo_unavailable") {
      badge.classList.add("status-warn");
      badge.textContent = "Prova Görseli Yok";
    } else {
      badge.classList.add("status-neutral");
      badge.textContent = "Kamera Kapalı";
    }
  }

  function renderVerdict(s) {
    const card = els.verdictCard;
    card.className = "card verdict-card";

    if (s.status === "ready" && s.decision) {
      const counts = { ok: 0, missing: 0, extra: 0, wrong: 0 };
      s.decision.cells.forEach((c) => {
        if (counts[c.state] != null) counts[c.state] += 1;
      });
      if (s.decision.ok) {
        card.classList.add("verdict-ok");
        els.verdictTitle.textContent = "KİT TAMAM";
        els.verdictCounts.textContent = "12/12 Doğru";
      } else {
        card.classList.add("verdict-fail");
        els.verdictTitle.textContent = "DÜZELTME GEREKİYOR";
        const parts = [];
        if (counts.missing) parts.push(`${counts.missing} Eksik`);
        if (counts.extra) parts.push(`${counts.extra} Fazla`);
        if (counts.wrong) parts.push(`${counts.wrong} Yanlış`);
        els.verdictCounts.textContent = parts.join(" · ") || `${counts.ok}/12`;
      }
      els.verdictMessage.textContent = s.message || "";
      return;
    }

    els.verdictCounts.textContent = s.status === "ref_uncertain" ? "Karar engellendi" : "Karar yok";
    if (s.status === "ref_uncertain") {
      card.classList.add("verdict-warn");
      els.verdictTitle.textContent = "REFERANS BELİRSİZ";
    } else if (s.status === "moving") {
      card.classList.add("verdict-warn");
      els.verdictTitle.textContent = "HAREKET ALGILANDI";
    } else if (s.status === "no_markers") {
      card.classList.add("verdict-warn");
      els.verdictTitle.textContent = "İŞARET KAYBI";
    } else if (s.status === "stale_frame") {
      card.classList.add("verdict-warn");
      els.verdictTitle.textContent = "AKIŞ DURDU";
    } else if (s.status === "unstable") {
      card.classList.add("verdict-warn");
      els.verdictTitle.textContent = "KARAR DOĞRULANIYOR";
    } else if (s.status === "reference_saved") {
      card.classList.add("verdict-neutral");
      els.verdictTitle.textContent = "REFERANS KAYDEDİLDİ";
    } else if (s.status === "stabilizing") {
      card.classList.add("verdict-neutral");
      els.verdictTitle.textContent = "KARARLI KARE BEKLENİYOR";
    } else if (s.status === "no_reference") {
      card.classList.add("verdict-neutral");
      els.verdictTitle.textContent = "REFERANS BEKLENİYOR";
    } else if (s.status === "demo_unavailable") {
      card.classList.add("verdict-warn");
      els.verdictTitle.textContent = "PROVA HAZIR DEĞİL";
    } else {
      card.classList.add("verdict-neutral");
      els.verdictTitle.textContent = "KAMERA KAPALI";
    }
    els.verdictMessage.textContent = s.message || "";
  }

  function drawSlotCrop(canvas, imgObj, slotIndex) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!imgObj || !imgObj.complete || !imgObj.naturalWidth || !imgObj.naturalHeight || slotIndex < 0) {
      return false;
    }
    const row = Math.floor(slotIndex / 4);
    const col = slotIndex % 4;
    const cw = imgObj.naturalWidth / 4;
    const ch = imgObj.naturalHeight / 3;
    ctx.drawImage(imgObj, col * cw, row * ch, cw, ch, 0, 0, w, h);
    return true;
  }

  function renderCropTarget(refCanvas, refEmpty, nowCanvas, nowEmpty, s, slotIndex) {
    const canShowRef = Boolean(s && s.has_reference && app.lastRefImage && !app.refUncertain);
    const refDrawn = canShowRef && drawSlotCrop(refCanvas, app.refImgObj, slotIndex);
    if (!refDrawn) {
      const ctx = refCanvas.getContext("2d");
      ctx.clearRect(0, 0, refCanvas.width, refCanvas.height);
      refEmpty.textContent = app.refUncertain
        ? "Referans belirsiz"
        : canShowRef
        ? "Yükleniyor…"
        : "Referans yok";
      refEmpty.classList.remove("is-hidden");
    } else {
      refEmpty.classList.add("is-hidden");
    }

    const stoppedStatuses = ["stale_frame", "no_markers", "camera_idle", "demo_unavailable"];
    const canShowNow = Boolean(s && app.lastNowImage && !stoppedStatuses.includes(s.status));
    const nowDrawn = canShowNow && drawSlotCrop(nowCanvas, app.nowImgObj, slotIndex);
    if (!nowDrawn) {
      const ctx = nowCanvas.getContext("2d");
      ctx.clearRect(0, 0, nowCanvas.width, nowCanvas.height);
      if (s && s.status === "stale_frame") nowEmpty.textContent = "Akış durdu";
      else if (s && s.status === "no_markers") nowEmpty.textContent = "İşaret kaybı";
      else if (s && s.status === "camera_idle") nowEmpty.textContent = "Kamera kapalı";
      else nowEmpty.textContent = canShowNow ? "Yükleniyor…" : "Görüntü yok";
      nowEmpty.classList.remove("is-hidden");
    } else {
      nowEmpty.classList.add("is-hidden");
    }
  }

  function renderCropPair(s) {
    const grid = (s && Array.isArray(s.grid) && s.grid.length === 12)
      ? s.grid
      : ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4"];
    const slotIndex = grid.indexOf(app.selectedSlot);

    renderCropTarget(els.cropRef, els.cropRefEmpty, els.cropNow, els.cropNowEmpty, s, slotIndex);
    if (app.cropModalOpen) {
      renderCropTarget(
        els.modalCropRef,
        els.modalCropRefEmpty,
        els.modalCropNow,
        els.modalCropNowEmpty,
        s,
        slotIndex
      );
    }
  }

  function openCropModal(openerEl = null) {
    app.cropModalOpen = true;
    app.cropModalOpener = openerEl || document.activeElement;
    els.cropModal.classList.remove("is-hidden");
    render();
    els.btnModalClose.focus();
  }

  function closeCropModal() {
    if (!app.cropModalOpen) return;
    app.cropModalOpen = false;
    els.cropModal.classList.add("is-hidden");
    if (app.cropModalOpener && typeof app.cropModalOpener.focus === "function") {
      app.cropModalOpener.focus();
    }
    app.cropModalOpener = null;
  }

  function renderPairButtons(container) {
    container.innerHTML = "";
    if (app.highlightedSlots.length >= 2) {
      container.classList.remove("is-hidden");
      app.highlightedSlots.forEach((sl) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "pair-btn" + (sl === app.selectedSlot ? " is-active" : "");
        b.textContent = sl;
        b.addEventListener("click", () => {
          app.selectedSlot = sl;
          render();
        });
        container.appendChild(b);
      });
    } else {
      container.classList.add("is-hidden");
    }
  }

  function renderInspector(cellData, s) {
    els.inspectorSlot.textContent = app.selectedSlot;
    renderPairButtons(els.inspectorPairSwitch);
    renderCropPair(s);

    let stateText = "Beklemede";
    let distText = "—";
    if (!cellData) {
      if (s && s.status === "ref_uncertain") stateText = "Referans belirsiz";
      else if (s && s.status === "stale_frame") stateText = "Akış durdu";
      else if (s && s.status === "moving") stateText = "Hareket";
      else if (s && s.status === "no_markers") stateText = "İşaret kaybı";
      else if (s && s.status === "camera_idle") stateText = "Kamera kapalı";
    } else {
      stateText = (STATE_META[cellData.state] || {}).label || cellData.state;
      distText = typeof cellData.distance === "number" ? cellData.distance.toFixed(4) : "—";
    }
    els.inspectorState.textContent = stateText;
    els.inspectorDist.textContent = distText;

    if (app.cropModalOpen) {
      els.modalTitle.textContent = `${app.selectedSlot} — Yakın Karşılaştırma`;
      els.modalMeta.textContent = distText === "—" ? stateText : `${stateText} · d=${distText}`;
      renderPairButtons(els.modalPairSwitch);
    }
  }

  async function onCellClick(slot) {
    app.selectedSlot = slot;
    if (!app.highlightedSlots.includes(slot)) {
      app.highlightedSlots = [];
      app.activeActionIndex = -1;
    }
    const s = app.state;
    if (!s || s.mode !== "demo" || app.tool === "inspect") {
      app.swapSource = null;
      render();
      return;
    }

    if (app.tool === "swap") {
      if (!app.swapSource) {
        app.swapSource = slot;
        els.toolHint.textContent = `${slot} seçildi. Şimdi yer değiştirmek istediğiniz ikinci göze tıklayın.`;
        render();
        return;
      }
      if (app.swapSource === slot) {
        app.swapSource = null;
        els.toolHint.textContent = TOOL_HINTS.swap;
        render();
        return;
      }
      const fromSlot = app.swapSource;
      app.swapSource = null;
      els.toolHint.textContent = TOOL_HINTS.swap;
      await applyCellEdit("swap", fromSlot, slot);
      return;
    }

    await applyCellEdit(app.tool, slot, null);
  }

  async function applyCellEdit(action, slot, targetSlot) {
    if (app.view === "ref") {
      app.view = "live";
    }
    try {
      const data = await apiJson("/api/demo/cell", {
        method: "POST",
        body: JSON.stringify({ action, slot, target_slot: targetSlot }),
      });
      mergeState(data);
    } catch (err) {
      showToast(err.message);
    }
  }

  async function switchMode(mode) {
    if (app.state && app.state.mode === mode) return;
    stopBrowserCamera({ notifyServer: false });
    stopUsbPolling();
    app.swapSource = null;
    try {
      const data = await apiJson("/api/mode", {
        method: "POST",
        body: JSON.stringify({ mode, client_id: app.clientId }),
      });
      mergeState(data, { syncConfirmedRef: true });
    } catch (err) {
      showToast(err.message);
    }
  }

  async function selectScenario(scenario) {
    app.swapSource = null;
    if (app.view === "ref") {
      app.view = "live";
    }
    try {
      const data = await apiJson("/api/demo/scenario", {
        method: "POST",
        body: JSON.stringify({ scenario }),
      });
      mergeState(data, { syncConfirmedRef: true });
    } catch (err) {
      showToast(err.message);
    }
  }

  async function captureReference() {
    if (!app.state) return;
    if (app.state.mode === "browser" && app.browserRunning) {
      if (app.browserPendingRef) {
        showToast("Referans isteği zaten bekleniyor…");
        return;
      }
      app.browserPendingRef = true;
      app.browserPendingRefToken = nextRefToken("b");
      app.browserPendingRefStartedAt = Date.now();
      render();
      showToast("Sonraki kararlı kare referans olarak kaydedilecek…");
      return;
    }
    if (app.state.mode === "usb" && app.state.usb_active) {
      if (app.usbPendingRef) {
        showToast("USB referans isteği zaten bekleniyor…");
        return;
      }
      app.usbPendingRef = true;
      app.usbPendingRefToken = nextRefToken("u");
      app.usbPendingRefStartedAt = Date.now();
      render();
      showToast("Sonraki kararlı USB karesi referans olarak kaydedilecek…");
      return;
    }
    try {
      const data = await apiJson("/api/reference/capture", {
        method: "POST",
        body: JSON.stringify({ client_id: app.clientId }),
      });
      mergeState(data, { syncConfirmedRef: true });
      showToast("Referans kaydedildi.");
    } catch (err) {
      showToast(err.message);
    }
  }

  async function clearReference() {
    cancelPendingRef(null, { showWarn: false });
    invalidateBrowserRequests();
    invalidateUsbRequests();
    try {
      const data = await apiJson("/api/reference/clear", {
        method: "POST",
        body: JSON.stringify({ client_id: app.clientId }),
      });
      mergeState(data, { syncConfirmedRef: true });
      showToast("Referans temizlendi.");
    } catch (err) {
      showToast(err.message);
    } finally {
      if (app.browserRunning) scheduleBrowserFrame(110);
      if (app.state && app.state.usb_active) scheduleUsbStep(100);
    }
  }

  /* Browser Camera (getUserMedia -> JPEG -> POST /api/frame) */
  async function startBrowserCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Tarayıcı kamera API'si (getUserMedia) bu bağlamda kullanılamıyor. 127.0.0.1 üzerinden açın.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      app.browserStreamId += 1;
      const streamId = app.browserStreamId;
      invalidateBrowserRequests();
      app.browserStream = stream;
      app.browserRunning = true;
      app.browserMuted = false;
      app.browserPendingRef = false;
      app.browserLastVideoTime = null;
      app.browserLastVideoAdvanceAt = Date.now();
      app.liveLastFreshAt = Date.now();
      startStallWatchdog();
      stream.getVideoTracks().forEach((track) => {
        track.addEventListener("ended", () => {
          if (app.browserRunning && streamId === app.browserStreamId) {
            stopBrowserCamera({
              notifyServer: true,
              reason: "Tarayıcı kamera bağlantısı kesildi — önceki karar temizlendi.",
            });
            showToast("Tarayıcı kamera bağlantısı kesildi.");
          }
        });
        track.addEventListener("mute", () => {
          if (app.browserRunning && streamId === app.browserStreamId) {
            app.browserMuted = true;
            cancelPendingRef(
              "Kamera akışı durakladığı için referans isteği iptal edildi. Akış düzelince yeniden 'Referans Al' düğmesine basın.",
              { mode: "browser" }
            );
            clearTimeout(app.browserTimer);
            app.browserTimer = null;
            invalidateBrowserRequests();
            clearLocalDecision(
              "stale_frame",
              "Kamera akışı durakladı — önceki karar temizlendi."
            );
          }
        });
        track.addEventListener("unmute", () => {
          if (app.browserRunning && streamId === app.browserStreamId) {
            app.browserMuted = false;
            app.browserLastVideoTime = null;
            app.browserLastVideoAdvanceAt = Date.now();
            app.liveLastFreshAt = Date.now();
            scheduleBrowserFrame(120);
          }
        });
      });
      els.browserVideo.srcObject = stream;
      await els.browserVideo.play();
      render();
      scheduleBrowserFrame(120);
    } catch (err) {
      showToast(`Tarayıcı kamerası açılamadı: ${err.message || err.name}`);
    }
  }

  function stopBrowserCamera({ notifyServer = true, reason = null } = {}) {
    const wasBrowserMode = Boolean(app.state && app.state.mode === "browser");
    app.browserStreamId += 1;
    invalidateBrowserRequests();
    app.browserRunning = false;
    app.browserMuted = false;
    cancelPendingRef(null, { mode: "browser", showWarn: false });
    clearTimeout(app.browserTimer);
    app.browserTimer = null;
    if (!app.state || !app.state.usb_active) stopStallWatchdog();
    if (app.browserStream) {
      app.browserStream.getTracks().forEach((t) => t.stop());
      app.browserStream = null;
    }
    els.browserVideo.srcObject = null;
    if (wasBrowserMode) {
      clearLocalDecision(
        "camera_idle",
        reason || "Tarayıcı kamerası durduruldu. Başlatmak için düğmeye basın."
      );
      if (notifyServer) {
        apiJson(
          "/api/browser/stop",
          { method: "POST", body: JSON.stringify({ client_id: app.clientId }) },
          3000
        )
          .then((data) => {
            if (!app.browserRunning && app.state && app.state.mode === "browser") {
              mergeState(reason ? { ...data, message: reason } : data, { syncConfirmedRef: true });
            }
          })
          .catch(() => {});
      }
    } else {
      render();
    }
  }

  function scheduleBrowserFrame(delayMs) {
    clearTimeout(app.browserTimer);
    if (!app.browserRunning) return;
    app.browserTimer = setTimeout(sendBrowserFrame, delayMs);
  }

  async function sendBrowserFrame() {
    if (!app.browserRunning || app.browserMuted || app.browserBusy) return;
    const streamId = app.browserStreamId;
    const reqId = app.browserReqId;
    const video = els.browserVideo;
    const nowMs = Date.now();
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      if (
        nowMs - app.browserLastVideoAdvanceAt > 1500 &&
        app.state &&
        app.state.decision
      ) {
        clearLocalDecision(
          "stale_frame",
          "Kamera akışı durdu — önceki karar temizlendi."
        );
      }
      scheduleBrowserFrame(150);
      return;
    }
    const curTime = video.currentTime;
    if (
      app.browserLastVideoTime !== null &&
      curTime === app.browserLastVideoTime
    ) {
      if (
        nowMs - app.browserLastVideoAdvanceAt > 1500 &&
        app.state &&
        (app.state.decision || app.browserPendingRef || app.state.status !== "stale_frame")
      ) {
        cancelPendingRef(
          "Kamera akışı durduğu için referans isteği iptal edildi. Akış düzelince yeniden 'Referans Al' düğmesine basın.",
          { mode: "browser" }
        );
        clearLocalDecision(
          "stale_frame",
          "Kamera akışı durdu — önceki karar temizlendi."
        );
      }
      scheduleBrowserFrame(150);
      return;
    }
    app.browserLastVideoTime = curTime;
    app.browserLastVideoAdvanceAt = nowMs;

    app.browserBusy = true;
    const reqStartMs = performance.now();
    const controller = new AbortController();
    app.browserAbort = controller;
    try {
      const maxW = 1024;
      const scale = video.videoWidth > maxW ? maxW / video.videoWidth : 1;
      const w = Math.round(video.videoWidth * scale);
      const h = Math.round(video.videoHeight * scale);
      if (app.browserCanvas.width !== w || app.browserCanvas.height !== h) {
        app.browserCanvas.width = w;
        app.browserCanvas.height = h;
      }
      const ctx = app.browserCanvas.getContext("2d");
      ctx.drawImage(video, 0, 0, w, h);

      const blob = await new Promise((resolve) =>
        app.browserCanvas.toBlob(resolve, "image/jpeg", 0.85)
      );
      if (!blob || !app.browserRunning || streamId !== app.browserStreamId || reqId !== app.browserReqId) return;

      if (app.browserPendingRef && Date.now() - app.browserPendingRefStartedAt > 4000) {
        cancelPendingRef(
          "Görüntü sabitlenemediği için referans isteği iptal edildi. Sabitlenince yeniden 'Referans Al' düğmesine basın.",
          { mode: "browser" }
        );
      }
      const wantRef = app.browserPendingRef;
      const refToken = wantRef ? app.browserPendingRefToken : null;
      const frameSeq = ++app.liveFrameSeq;
      const params = new URLSearchParams({
        mode_gen: String(app.serverModeGen),
        frame_seq: String(frameSeq),
        client_id: app.clientId,
      });
      if (wantRef) {
        params.set("capture_ref", "1");
        if (refToken) params.set("ref_token", refToken);
      }
      const url = `/api/frame?${params.toString()}`;
      const resp = await fetchWithTimeout(
        url,
        {
          method: "POST",
          headers: { "Content-Type": "image/jpeg" },
          body: blob,
        },
        5000,
        controller
      );
      if (!app.browserRunning || streamId !== app.browserStreamId || reqId !== app.browserReqId) return;

      const data = await resp.json().catch(() => ({}));
      if (resp.ok) {
        if (data.stale_request) return;
        if (data.status !== "stale_frame") app.liveLastFreshAt = Date.now();
        if (wantRef && data.reference_captured === true) {
          cancelPendingRef(null, { mode: "browser", showWarn: false });
          app.confirmedRefSeq = data.ref_seq || 0;
          app.refUncertain = false;
          showToast("Referans kaydedildi.");
        } else if (wantRef && (data.status === "no_markers" || data.status === "stale_frame")) {
          cancelPendingRef(
            "Altlık veya akış kesildiği için referans isteği iptal edildi. Düzelince yeniden 'Referans Al' düğmesine basın.",
            { mode: "browser" }
          );
        }
        mergeState(data);
      } else {
        const msg = data.error || `Sunucu hatası (${resp.status})`;
        cancelPendingRef(
          "Sunucu hatası nedeniyle referans isteği iptal edildi. Doğru kiti kontrol edip yeniden 'Referans Al' düğmesine basın.",
          { mode: "browser" }
        );
        clearLocalDecision("no_markers", `${msg} Önceki karar temizlendi.`);
        showToast(msg);
      }
    } catch (err) {
      if (!app.browserRunning || streamId !== app.browserStreamId || reqId !== app.browserReqId) return;
      cancelPendingRef(
        "Bağlantı veya zaman aşımı nedeniyle referans isteği iptal edildi. Doğru kiti kontrol edip yeniden 'Referans Al' düğmesine basın.",
        { mode: "browser" }
      );
      const msg =
        err && err.name === "AbortError"
          ? "Sunucu yanıtı zaman aşımına uğradı — önceki karar temizlendi."
          : "Sunucu bağlantısı kesildi — önceki karar temizlendi.";
      clearLocalDecision("stale_frame", msg);
      showToast(msg);
    } finally {
      if (app.browserAbort === controller) app.browserAbort = null;
      if (reqId === app.browserReqId) app.browserBusy = false;
      if (app.browserRunning && streamId === app.browserStreamId && reqId === app.browserReqId) {
        const elapsedMs = performance.now() - reqStartMs;
        scheduleBrowserFrame(Math.max(25, Math.round(110 - elapsedMs)));
      }
    }
  }

  /* Board USB Camera */
  async function startUsbCamera() {
    const device = Number(els.usbDevice.value || 0);
    invalidateUsbRequests();
    try {
      const data = await apiJson("/api/usb/start", {
        method: "POST",
        body: JSON.stringify({ device, client_id: app.clientId }),
      });
      app.liveLastFreshAt = Date.now();
      startStallWatchdog();
      mergeState(data, { syncConfirmedRef: true });
      scheduleUsbStep(100);
    } catch (err) {
      showToast(err.message);
    }
  }

  async function stopUsbCamera() {
    stopUsbPolling();
    clearLocalDecision(
      "camera_idle",
      "Kart USB kamerası durduruldu. Başlatmak için düğmeye basın."
    );
    try {
      const data = await apiJson(
        "/api/usb/stop",
        { method: "POST", body: JSON.stringify({ client_id: app.clientId }) },
        4000
      );
      mergeState(data, { syncConfirmedRef: true });
    } catch (err) {
      showToast(err.message);
    }
  }

  function stopUsbPolling() {
    invalidateUsbRequests();
    cancelPendingRef(null, { mode: "usb", showWarn: false });
    clearTimeout(app.usbTimer);
    app.usbTimer = null;
    if (!app.browserRunning) stopStallWatchdog();
  }

  function scheduleUsbStep(delayMs) {
    clearTimeout(app.usbTimer);
    if (!app.state || !app.state.usb_active) return;
    app.usbTimer = setTimeout(pollUsbStep, delayMs);
  }

  async function pollUsbStep() {
    if (!app.state || !app.state.usb_active || app.usbBusy) return;
    const runId = app.usbRunId;
    app.usbBusy = true;
    const reqStartMs = performance.now();
    const controller = new AbortController();
    app.usbAbort = controller;
    try {
      if (app.usbPendingRef && Date.now() - app.usbPendingRefStartedAt > 4000) {
        cancelPendingRef(
          "Görüntü sabitlenemediği için USB referans isteği iptal edildi. Sabitlenince yeniden 'Referans Al' düğmesine basın.",
          { mode: "usb" }
        );
      }
      const wantRef = app.usbPendingRef;
      const refToken = wantRef ? app.usbPendingRefToken : null;
      const frameSeq = ++app.liveFrameSeq;
      const params = new URLSearchParams({
        mode_gen: String(app.serverModeGen),
        frame_seq: String(frameSeq),
        client_id: app.clientId,
      });
      if (wantRef) {
        params.set("capture_ref", "1");
        if (refToken) params.set("ref_token", refToken);
      }
      const url = `/api/usb/step?${params.toString()}`;
      const data = await apiJson(url, { method: "POST", body: "{}" }, 5000, controller);
      if (runId !== app.usbRunId) return;
      if (data.stale_request) return;
      if (data.status !== "stale_frame") app.liveLastFreshAt = Date.now();
      if (wantRef && data.reference_captured === true) {
        cancelPendingRef(null, { mode: "usb", showWarn: false });
        app.confirmedRefSeq = data.ref_seq || 0;
        app.refUncertain = false;
        showToast("Referans kaydedildi.");
      } else if (wantRef && (data.status === "no_markers" || data.status === "stale_frame")) {
        cancelPendingRef(
          "USB altlık veya akış kesildiği için referans isteği iptal edildi. Düzelince yeniden 'Referans Al' düğmesine basın.",
          { mode: "usb" }
        );
      }
      mergeState(data);
    } catch (err) {
      if (runId !== app.usbRunId) return;
      cancelPendingRef(
        "USB bağlantısı veya zaman aşımı nedeniyle referans isteği iptal edildi. Doğru kiti kontrol edip yeniden 'Referans Al' düğmesine basın.",
        { mode: "usb" }
      );
      const msg =
        err && err.name === "AbortError"
          ? "USB kamera isteği zaman aşımına uğradı — önceki karar temizlendi."
          : `${err.message || "USB kamera hatası"} — önceki karar temizlendi.`;
      clearLocalDecision("stale_frame", msg);
      showToast(msg);
    } finally {
      if (app.usbAbort === controller) app.usbAbort = null;
      if (runId === app.usbRunId) app.usbBusy = false;
      if (app.state && app.state.usb_active && runId === app.usbRunId) {
        const elapsedMs = performance.now() - reqStartMs;
        scheduleUsbStep(Math.max(25, Math.round(110 - elapsedMs)));
      }
    }
  }

  /* Event Wiring */
  els.modeBtns.forEach((btn) =>
    btn.addEventListener("click", () => switchMode(btn.dataset.mode))
  );

  els.viewBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      app.view = btn.dataset.view;
      render();
    })
  );

  els.scenarioBtns.forEach((btn) =>
    btn.addEventListener("click", () => selectScenario(btn.dataset.scenario))
  );

  els.toolBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      app.tool = btn.dataset.tool;
      app.swapSource = null;
      els.toolHint.textContent = TOOL_HINTS[app.tool] || "";
      render();
    })
  );

  els.quickBtns.forEach((btn) =>
    btn.addEventListener("click", () => applyCellEdit(btn.dataset.quick, app.selectedSlot, null))
  );

  els.btnBrowserToggle.addEventListener("click", () => {
    if (app.browserRunning) stopBrowserCamera();
    else startBrowserCamera();
  });
  els.btnBrowserRef.addEventListener("click", captureReference);
  els.btnBrowserClear.addEventListener("click", clearReference);

  els.btnUsbToggle.addEventListener("click", () => {
    if (app.state && app.state.usb_active) stopUsbCamera();
    else startUsbCamera();
  });
  els.btnUsbRef.addEventListener("click", captureReference);
  els.btnUsbClear.addEventListener("click", clearReference);
  els.btnQuickRef.addEventListener("click", captureReference);
  els.btnFirstError.addEventListener("click", () => {
    if (app.state && focusFirstError(app.state)) render();
  });

  els.btnCropZoom.addEventListener("click", () => openCropModal(els.btnCropZoom));
  els.cropZoomables.forEach((el) => {
    el.addEventListener("click", () => openCropModal(el));
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        openCropModal(el);
      }
    });
  });
  els.btnModalClose.addEventListener("click", closeCropModal);
  els.cropModal.addEventListener("click", (ev) => {
    if (ev.target === els.cropModal) closeCropModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && app.cropModalOpen) {
      ev.preventDefault();
      closeCropModal();
    }
  });

  window.addEventListener("beforeunload", () => {
    if (app.browserRunning && navigator.sendBeacon) {
      navigator.sendBeacon(
        "/api/browser/stop",
        JSON.stringify({ client_id: app.clientId })
      );
    }
    stopBrowserCamera({ notifyServer: false });
    stopUsbPolling();
  });

  async function init() {
    try {
      const data = await apiJson(
        `/api/state?client_id=${encodeURIComponent(app.clientId)}`,
        { method: "GET", headers: {} }
      );
      mergeState(data, { syncConfirmedRef: true });
      if (data.usb_active) {
        scheduleUsbStep(150);
      }
    } catch (err) {
      showToast(`Başlangıç durumu alınamadı: ${err.message}`);
    }
  }

  init();
})();
