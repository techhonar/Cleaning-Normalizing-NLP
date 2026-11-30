/**
 * main.js is the conductor of the frontend app:
 *   1. Keeps one central `state` object (selected mode, theme, language, API results).
 *   2. Hooks up button clicks, toggles, file uploads, and live typing.
 *   3. Calls api.js to get data from FastAPI, then asks renderers.js to draw the UI.
 */

import {
  checkHealth,
  downloadBatchExport,
  downloadExport,
  fetchMetadata,
  inspectSingleToken,
  runBatchItems,
  runCompareModes,
  runPipeline,
  uploadBatchFile,
} from "./api.js";
import { applyStaticTranslations, t } from "./i18n.js";
import {
  el,
  renderComparePanel,
  renderKpiStrip,
  renderNoiseBadges,
  renderStagesPanel,
  renderTokensPanel,
  renderToolsPanel,
} from "./renderers.js";

// Single source of truth for everything happening in the UI right now.
// User preferences (language, dark mode, ZWNJ markers) are saved in localStorage so refreshing remembers them.
const state = {
  lang: localStorage.getItem("nlp_lang") || "fa",
  theme: localStorage.getItem("nlp_theme") || "light",
  showZwnj: localStorage.getItem("nlp_show_zwnj") !== "false",
  healthStatus: "checking",
  taskMode: "general",
  usePlaceholders: true,
  anonymizePii: true,
  autoRun: true,
  activeTab: "stages",
  metadata: null,
  result: null,
  compareData: null,
  tokenSearch: "",
  tokenFilter: "all",
  tokenInspectInput: "نمی‌خواهم",
  tokenInspectResult: null,
  batchTextInput:
    "سلاااام به همه!! حال شما چطوره؟\nکتاب‌ها و کتب جدید در دانشگاه مطالعه می‌شوند.\nتماس با 09123456789 یا info@uni.ac.ir در https://example.com",
  batchColumn: "",
  batchResult: null,
};

// Grab references to fixed HTML elements once on startup.
const dom = {
  healthPill: document.getElementById("health-pill"),
  healthText: document.getElementById("health-text"),
  zwnjToggleBtn: document.getElementById("zwnj-toggle-btn"),
  langToggleBtn: document.getElementById("lang-toggle-btn"),
  langToggleLabel: document.getElementById("lang-toggle-label"),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  themeIcon: document.getElementById("theme-icon"),
  modeSelector: document.getElementById("mode-selector"),
  optPlaceholders: document.getElementById("opt-placeholders"),
  optPii: document.getElementById("opt-pii"),
  optAutoRun: document.getElementById("opt-autorun"),
  presetButtons: document.getElementById("preset-buttons"),
  lexiconStats: document.getElementById("lexicon-stats"),
  exportJsonBtn: document.getElementById("export-json-btn"),
  exportCsvBtn: document.getElementById("export-csv-btn"),
  rawInput: document.getElementById("raw-input"),
  rawCharCounter: document.getElementById("raw-char-counter"),
  noiseBadges: document.getElementById("input-noise-badges"),
  loadTxtInput: document.getElementById("load-txt-input"),
  clearInputBtn: document.getElementById("clear-input-btn"),
  runBtn: document.getElementById("run-btn"),
  compareBtn: document.getElementById("compare-btn"),
  errorBanner: document.getElementById("error-banner"),
  kpiStrip: document.getElementById("kpi-strip"),
  panelStages: document.getElementById("panel-stages"),
  panelTokens: document.getElementById("panel-tokens"),
  panelCompare: document.getElementById("panel-compare"),
  panelTools: document.getElementById("panel-tools"),
  toast: document.getElementById("toast"),
};

let debounceTimer = null;
let toastTimer = null;

/** Flash a temporary confirmation message at the bottom corner (auto-hides after 2.2s). */
function showToast(message) {
  dom.toast.textContent = message;
  dom.toast.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => dom.toast.classList.add("hidden"), 2200);
}

/** Display or clear the red error banner above the results. */
function showError(message) {
  if (!message) {
    dom.errorBanner.textContent = "";
    dom.errorBanner.classList.add("hidden");
    return;
  }
  dom.errorBanner.textContent = message;
  dom.errorBanner.classList.remove("hidden");
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    showToast(t("copiedToast", state.lang));
  } catch {
    showToast("Copy failed");
  }
}

function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  dom.themeIcon.textContent = state.theme === "dark" ? "☀️" : "🌙";
}

function applyZwnjButton() {
  dom.zwnjToggleBtn.classList.toggle("active", state.showZwnj);
  dom.zwnjToggleBtn.setAttribute("aria-pressed", String(state.showZwnj));
}

function updateHealthBadge() {
  if (state.healthStatus === "ok") {
    dom.healthPill.className = "status-pill status-ok";
    dom.healthText.textContent = t("statusOnline", state.lang);
  } else if (state.healthStatus === "error") {
    dom.healthPill.className = "status-pill status-error";
    dom.healthText.textContent = t("statusOffline", state.lang);
  } else {
    dom.healthPill.className = "status-pill status-checking";
    dom.healthText.textContent = t("statusChecking", state.lang);
  }
}

function applyLanguage() {
  applyStaticTranslations(state.lang);
  dom.langToggleLabel.textContent = state.lang === "fa" ? "EN" : "فا";
  dom.rawInput.placeholder =
    state.lang === "fa"
      ? "متن فارسی خود را اینجا بنویسید یا از نمونه‌های آماده انتخاب کنید..."
      : "Enter Persian text here or pick a preset sample…";
  updateHealthBadge();
  updateRawCounter();
  renderSidebarMetadata();
  renderAllPanels();
}

function updateRawCounter() {
  const txt = dom.rawInput.value;
  const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  dom.rawCharCounter.textContent = `${txt.length} ${t("chars", state.lang)} • ${words} ${t("wordsRaw", state.lang)}`;
}

/** Build the sidebar Task Mode radio cards, Preset Sample buttons, and Lexicon counts. */
function renderSidebarMetadata() {
  if (!state.metadata) return;
  dom.modeSelector.replaceChildren();
  for (const mode of state.metadata.modes) {
    const label = state.lang === "fa" ? mode.label_fa : mode.label_en;
    const desc = state.lang === "fa" ? mode.desc_fa : mode.desc_en;
    const btn = el(
      "button",
      {
        type: "button",
        className: `mode-option ${state.taskMode === mode.id ? "active" : ""}`,
        role: "radio",
        "aria-checked": String(state.taskMode === mode.id),
        onClick: () => {
          state.taskMode = mode.id;
          renderSidebarMetadata();
          executePipeline();
        },
      },
      [
        el("div", { className: "mode-option-head" }, [
          el("span", {}, label),
          el("span", { className: "mode-code" }, mode.id),
        ]),
        el("div", { className: "mode-option-desc" }, desc),
      ]
    );
    dom.modeSelector.appendChild(btn);
  }

  dom.presetButtons.replaceChildren();
  for (const preset of state.metadata.presets) {
    const title = state.lang === "fa" ? preset.title_fa : preset.title_en;
    dom.presetButtons.appendChild(
      el(
        "button",
        {
          type: "button",
          className: "preset-btn",
          onClick: () => {
            dom.rawInput.value = preset.text;
            if (preset.recommended_mode) {
              state.taskMode = preset.recommended_mode;
              renderSidebarMetadata();
            }
            updateRawCounter();
            executePipeline();
          },
        },
        [
          el("span", {}, title),
          el("span", { className: "preset-tag" }, preset.recommended_mode),
        ]
      )
    );
  }

  const lx = state.metadata.lexicon_stats;
  dom.lexiconStats.replaceChildren(
    el("div", { className: "lexicon-stat-item" }, [
      el("span", {}, t("lexStopwords", state.lang)),
      el("strong", {}, String(lx.stopwords_count)),
    ]),
    el("div", { className: "lexicon-stat-item" }, [
      el("span", {}, t("lexVerbs", state.lang)),
      el("strong", {}, String(lx.verb_stems_count)),
    ]),
    el("div", { className: "lexicon-stat-item" }, [
      el("span", {}, t("lexPlurals", state.lang)),
      el("strong", {}, String(lx.irregular_plurals_count)),
    ]),
    el("div", { className: "lexicon-stat-item" }, [
      el("span", {}, t("lexSentimentKeep", state.lang)),
      el("strong", {}, String(lx.sentiment_keep_count)),
    ])
  );
}

function switchTab(tabId) {
  state.activeTab = tabId;
  for (const btn of document.querySelectorAll(".tab-btn")) {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const panel of document.querySelectorAll(".tab-panel")) {
    panel.classList.toggle("active", panel.id === `panel-${tabId}`);
  }
}

/** Query /api/token for any clicked or typed word and jump to the Token Inspector tab. */
async function inspectTokenAndJump(token) {
  const cleanTok = String(token || "").trim();
  if (!cleanTok) return;
  state.tokenInspectInput = cleanTok;
  try {
    state.tokenInspectResult = await inspectSingleToken({
      token: cleanTok,
      task_mode: state.taskMode,
      use_placeholders: state.usePlaceholders,
      anonymize_pii: state.anonymizePii,
    });
    switchTab("tools");
    renderTools();
    document.getElementById("token-inspector-input")?.focus();
  } catch (err) {
    showError(err.message);
  }
}

/**
 * Re-render the Token Table tab without kicking the user's cursor out of the search box!
 * Because `replaceChildren()` removes and recreates the `<input>`, we remember the cursor
 * position beforehand and restore focus right after rendering.
 */
function renderTokensPreservingSearchFocus() {
  const activeEl = document.activeElement;
  const wasSearch = activeEl?.id === "token-search-input";
  const selStart = wasSearch ? activeEl.selectionStart : null;
  const selEnd = wasSearch ? activeEl.selectionEnd : null;

  renderTokensPanel(dom.panelTokens, state.result, state, {
    onTokenSearch: (val) => {
      state.tokenSearch = val;
      renderTokensPreservingSearchFocus();
    },
    onTokenFilter: (filterId) => {
      state.tokenFilter = filterId;
      renderTokensPreservingSearchFocus();
    },
    onInspectToken: inspectTokenAndJump,
  });

  if (wasSearch) {
    const nextInp = document.getElementById("token-search-input");
    if (nextInp) {
      nextInp.focus();
      if (selStart !== null && selEnd !== null) {
        nextInp.setSelectionRange(selStart, selEnd);
      }
    }
  }
}

function renderTools() {
  renderToolsPanel(dom.panelTools, state, {
    onInspectToken: inspectTokenAndJump,
    onBatchTextChange: (val) => {
      // Save text silently in state without re-rendering so typing stays smooth.
      state.batchTextInput = val;
    },
    onBatchColumnChange: (val) => {
      state.batchColumn = val;
    },
    onRunBatch: async () => {
      const lines = state.batchTextInput
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);
      if (!lines.length) {
        showError("Batch input is empty.");
        return;
      }
      showError("");
      try {
        state.batchResult = await runBatchItems({
          items: lines.map((text, idx) => ({ id: String(idx + 1), text })),
          task_mode: state.taskMode,
          use_placeholders: state.usePlaceholders,
          anonymize_pii: state.anonymizePii,
        });
        renderTools();
      } catch (err) {
        showError(err.message);
      }
    },
    onBatchUpload: async (file) => {
      showError("");
      try {
        state.batchResult = await uploadBatchFile({
          file,
          task_mode: state.taskMode,
          use_placeholders: state.usePlaceholders,
          anonymize_pii: state.anonymizePii,
          text_column: state.batchColumn.trim(),
        });
        state.batchTextInput = (state.batchResult.documents || [])
          .map((d) => d.raw_text)
          .join("\n");
        renderTools();
      } catch (err) {
        showError(err.message);
      }
    },
    onBatchExport: async (fmt) => {
      const docs = state.batchResult?.documents?.length
        ? state.batchResult.documents.map((d) => ({ id: d.id, text: d.raw_text }))
        : state.batchTextInput
            .split(/\r?\n/)
            .map((line) => line.trim())
            .filter(Boolean)
            .map((text, idx) => ({ id: String(idx + 1), text }));
      if (!docs.length) {
        showError("Batch input is empty.");
        return;
      }
      try {
        await downloadBatchExport(
          {
            items: docs,
            task_mode: state.taskMode,
            use_placeholders: state.usePlaceholders,
            anonymize_pii: state.anonymizePii,
          },
          fmt
        );
      } catch (err) {
        showError(err.message);
      }
    },
  });
}

function renderAllPanels() {
  renderNoiseBadges(dom.noiseBadges, state.result, state.lang);
  renderKpiStrip(dom.kpiStrip, state.result, state.lang);
  renderStagesPanel(dom.panelStages, state.result, {
    lang: state.lang,
    showZwnj: state.showZwnj,
    onCopy: copyText,
    onInspectToken: inspectTokenAndJump,
  });
  renderTokensPreservingSearchFocus();
  renderComparePanel(dom.panelCompare, state.compareData, state.taskMode, {
    lang: state.lang,
    showZwnj: state.showZwnj,
    onSelectMode: (modeId) => {
      state.taskMode = modeId;
      renderSidebarMetadata();
      executePipeline();
      switchTab("stages");
    },
    onCopy: copyText,
  });
  renderTools();
}

async function executePipeline() {
  showError("");
  try {
    const payload = {
      text: dom.rawInput.value,
      task_mode: state.taskMode,
      use_placeholders: state.usePlaceholders,
      anonymize_pii: state.anonymizePii,
    };
    state.result = await runPipeline(payload);
    renderAllPanels();
  } catch (err) {
    showError(err.message);
  }
}

async function executeCompare() {
  showError("");
  dom.compareBtn.disabled = true;
  try {
    state.compareData = await runCompareModes({
      text: dom.rawInput.value,
      use_placeholders: state.usePlaceholders,
      anonymize_pii: state.anonymizePii,
    });
    switchTab("compare");
    renderAllPanels();
  } catch (err) {
    showError(err.message);
  } finally {
    dom.compareBtn.disabled = false;
  }
}

/** Attach DOM event listeners to buttons, checkboxes, tabs, and the text editor. */
function bindEvents() {
  dom.zwnjToggleBtn.addEventListener("click", () => {
    state.showZwnj = !state.showZwnj;
    localStorage.setItem("nlp_show_zwnj", String(state.showZwnj));
    applyZwnjButton();
    renderAllPanels();
  });

  dom.langToggleBtn.addEventListener("click", () => {
    state.lang = state.lang === "fa" ? "en" : "fa";
    localStorage.setItem("nlp_lang", state.lang);
    applyLanguage();
  });

  dom.themeToggleBtn.addEventListener("click", () => {
    state.theme = state.theme === "light" ? "dark" : "light";
    localStorage.setItem("nlp_theme", state.theme);
    applyTheme();
  });

  dom.optPlaceholders.addEventListener("change", () => {
    state.usePlaceholders = dom.optPlaceholders.checked;
    executePipeline();
  });

  dom.optPii.addEventListener("change", () => {
    state.anonymizePii = dom.optPii.checked;
    executePipeline();
  });

  dom.optAutoRun.addEventListener("change", () => {
    state.autoRun = dom.optAutoRun.checked;
  });

  // Debouncing: wait 280ms after the user pauses typing before calling the API,
  // so we don't spam the backend on every single keystroke!
  dom.rawInput.addEventListener("input", () => {
    updateRawCounter();
    if (!state.autoRun) return;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(executePipeline, 280);
  });

  dom.runBtn.addEventListener("click", executePipeline);
  dom.compareBtn.addEventListener("click", executeCompare);

  dom.clearInputBtn.addEventListener("click", () => {
    dom.rawInput.value = "";
    updateRawCounter();
    executePipeline();
  });

  dom.loadTxtInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    dom.rawInput.value = await file.text();
    updateRawCounter();
    executePipeline();
    e.target.value = "";
  });

  dom.exportJsonBtn.addEventListener("click", async () => {
    try {
      await downloadExport(
        {
          text: dom.rawInput.value,
          task_mode: state.taskMode,
          use_placeholders: state.usePlaceholders,
          anonymize_pii: state.anonymizePii,
        },
        "json"
      );
    } catch (err) {
      showError(err.message);
    }
  });

  dom.exportCsvBtn.addEventListener("click", async () => {
    try {
      await downloadExport(
        {
          text: dom.rawInput.value,
          task_mode: state.taskMode,
          use_placeholders: state.usePlaceholders,
          anonymize_pii: state.anonymizePii,
        },
        "csv"
      );
    } catch (err) {
      showError(err.message);
    }
  });

  for (const btn of document.querySelectorAll(".tab-btn")) {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  }
}

/** Boot sequence when the page first opens. */
async function init() {
  applyTheme();
  applyZwnjButton();
  applyStaticTranslations(state.lang);
  dom.langToggleLabel.textContent = state.lang === "fa" ? "EN" : "فا";
  bindEvents();

  // 1. Check that the backend API container is awake and reachable.
  try {
    await checkHealth();
    state.healthStatus = "ok";
    updateHealthBadge();
  } catch {
    state.healthStatus = "error";
    updateHealthBadge();
    showError("Cannot connect to backend API (/api/health).");
    return;
  }

  // 2. Load presets/modes, prefill the benchmark sample, and run the first pass automatically.
  try {
    state.metadata = await fetchMetadata();
    renderSidebarMetadata();
    const defaultPreset = state.metadata.presets?.[0];
    if (defaultPreset) {
      dom.rawInput.value = defaultPreset.text;
    }
    updateRawCounter();
    await executePipeline();
    // Pre-populate the Token Inspector with an interesting negative sentiment verb example.
    state.tokenInspectResult = await inspectSingleToken({
      token: state.tokenInspectInput,
      task_mode: "sentiment",
      use_placeholders: true,
      anonymize_pii: true,
    });
    renderTools();
  } catch (err) {
    showError(err.message);
  }
}

init();
