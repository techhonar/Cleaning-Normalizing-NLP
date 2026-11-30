/**
 * renderers.js builds all visual cards, token chips, charts, and tables safely.
 *
 * VERY IMPORTANT SECURITY & CORRECTNESS RULE:
 * Notice we NEVER build UI strings with `innerHTML` on user text!
 * Why? Because NLP inputs often contain HTML tags like `<p>`, `<script>`, or placeholders
 * like `<NUM>` and `<URL>`. If we used `innerHTML`, `<URL>` would vanish like an unknown
 * HTML tag and `<script>` could run code (an XSS bug).
 * By using `document.createTextNode(...)` inside our `el()` helper, `<NUM>` and `<p>`
 * always render literally and 100% safely!
 */

import { t } from "./i18n.js";

// Unicode Zero-Width Non-Joiner (نیم‌فاصله) used in Persian words like کتاب‌ها and می‌روم.
const ZWNJ = "\u200c";

/** Tiny DOM builder helper: creates `<tag>`, sets attributes/events, and appends safe child nodes. */
export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (val === undefined || val === null) continue;
    if (key === "className") {
      node.className = val;
    } else if (key === "dataset") {
      for (const [dk, dv] of Object.entries(val)) {
        node.dataset[dk] = String(dv);
      }
    } else if (key.startsWith("on") && typeof val === "function") {
      // Convert e.g. `onClick` -> `addEventListener("click", val)`
      node.addEventListener(key.slice(2).toLowerCase(), val);
    } else {
      node.setAttribute(key, String(val));
    }
  }
  const items = Array.isArray(children) ? children : [children];
  for (const child of items) {
    if (child === null || child === undefined) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

/**
 * Append text to a container while optionally highlighting hidden ZWNJ (\u200c) characters.
 * Instead of modifying the underlying data string, we split by `\u200c` only when drawing
 * on screen—so copying text still copies real invisible `\u200c`!
 */
export function appendZwnjText(container, text, showZwnj) {
  const str = String(text ?? "");
  if (!showZwnj || !str.includes(ZWNJ)) {
    container.appendChild(document.createTextNode(str));
    return;
  }
  const parts = str.split(ZWNJ);
  parts.forEach((part, idx) => {
    if (part) {
      container.appendChild(document.createTextNode(part));
    }
    if (idx < parts.length - 1) {
      const marker = el(
        "span",
        {
          className: "zwnj-dot",
          title: "ZWNJ (U+200C / نیم‌فاصله)",
        },
        "·"
      );
      container.appendChild(marker);
    }
  });
}

function makeZwnjSpan(text, showZwnj, className = "") {
  const span = el("span", className ? { className } : {});
  appendZwnjText(span, text, showZwnj);
  return span;
}

/** Render mini diagnostic pills above the editor (ZWNJ count, Arabic letters, diacritics, fake ZWNJs). */
export function renderNoiseBadges(container, result, lang) {
  container.replaceChildren();
  if (!result?.ui_meta) return;
  const m = result.ui_meta;
  const items = [
    { key: "zwnjLabel", count: m.normalized_zwnj_count, warn: false },
    { key: "arabicLabel", count: m.raw_arabic_variants_count, warn: m.raw_arabic_variants_count > 0 },
    { key: "diacriticsLabel", count: m.raw_diacritics_count, warn: m.raw_diacritics_count > 0 },
    { key: "fakeZwnjLabel", count: m.raw_fake_zwnj_count, warn: m.raw_fake_zwnj_count > 0 },
    { key: "invisibleLabel", count: m.raw_invisible_count, warn: m.raw_invisible_count > 0 },
  ];
  for (const item of items) {
    if (item.count > 0 || item.key === "zwnjLabel") {
      container.appendChild(
        el(
          "span",
          { className: `noise-badge ${item.warn ? "warn" : ""}` },
          `${t(item.key, lang)}: ${item.count}`
        )
      );
    }
  }
}

/** Render the 4 top KPI summary cards (tokens, vocab compression, sentence count, idempotency). */
export function renderKpiStrip(container, result, lang) {
  container.replaceChildren();
  if (!result) return;
  const st = result.stats;
  const meta = result.ui_meta;
  const isNer = result.mode === "ner";
  const finalVocab = isNer ? st.final_vocab_size : st.lemma_vocab_size;

  const cards = [
    {
      label: t("kpiTokens", lang),
      value: `${st.final_token_count} → ${st.content_token_count}`,
      pill: isNer ? "NER" : `-${meta.token_reduction_pct}%`,
      pillClass: isNer ? "delta-neutral" : "delta-good",
      sub: `${t("wordsRaw", lang)}: ${st.raw_token_count}`,
    },
    {
      label: t("kpiVocab", lang),
      value: `${st.raw_vocab_size} → ${finalVocab}`,
      pill: `-${meta.vocab_reduction_pct}%`,
      pillClass: meta.vocab_reduction_pct > 0 ? "delta-good" : "delta-neutral",
      sub: isNer
        ? `${st.final_vocab_size} ${t("typesUnit", lang)}`
        : `Stem: ${st.stem_vocab_size} | Lemma: ${st.lemma_vocab_size}`,
    },
    {
      label: t("kpiSentences", lang),
      value: String(st.sentence_count),
      pill: result.mode.toUpperCase(),
      pillClass: "delta-neutral",
      sub: `${meta.raw_char_count} → ${meta.normalized_char_count} ${t("chars", lang)}`,
    },
    {
      label: t("kpiIdempotency", lang),
      value: st.is_idempotent ? "✅" : "❌",
      pill: st.is_idempotent ? t("idempotentPass", lang) : t("idempotentFail", lang),
      pillClass: st.is_idempotent ? "delta-good" : "delta-bad",
      sub: "Stages 2–3",
    },
  ];

  for (const c of cards) {
    container.appendChild(
      el("div", { className: "kpi-card" }, [
        el("div", { className: "kpi-label" }, c.label),
        el("div", { className: "kpi-value" }, [
          el("span", {}, c.value),
          el("span", { className: `delta-pill ${c.pillClass}` }, c.pill),
        ]),
        el("div", { className: "kpi-sub" }, c.sub),
      ])
    );
  }
}

/** Render the Audit & Evidence cards under Stages 2 and 3 showing which rules fired and why. */
function renderAuditSection(auditEntries, stage, lang, showZwnj) {
  const entries = (auditEntries || []).filter((e) => e.stage === stage);
  const box = el("div", { className: "audit-box" });
  box.appendChild(el("h4", { className: "audit-title" }, t("auditHeading", lang)));

  if (!entries.length) {
    box.appendChild(el("div", { className: "ex-privacy" }, t("noAuditChanges", lang)));
    return box;
  }

  const grid = el("div", { className: "audit-grid" });
  for (const entry of entries) {
    const card = el("div", { className: "audit-item" });
    card.appendChild(
      el("div", { className: "audit-item-head" }, [
        el("span", { className: "audit-rule-name" }, entry.rule),
        el("span", { className: "audit-count" }, `×${entry.count}`),
      ])
    );

    const exList = el("div", { className: "audit-examples" });
    if (entry.examples && entry.examples.length) {
      for (const [before, after] of entry.examples) {
        const beforeSpan = makeZwnjSpan(before, showZwnj, "ex-before");
        const afterSpan = makeZwnjSpan(after, showZwnj, "ex-after");
        exList.appendChild(
          el("div", { className: "audit-example-row" }, [
            beforeSpan,
            el("span", {}, "→"),
            afterSpan,
          ])
        );
      }
    } else {
      // Sensitive rules (emails, phones, @mentions) leave examples empty on purpose for privacy.
      exList.appendChild(el("div", { className: "ex-privacy" }, t("piiHiddenNotice", lang)));
    }
    card.appendChild(exList);
    grid.appendChild(card);
  }

  box.appendChild(grid);
  return box;
}

function createCopyBtn(textToCopy, onCopy, lang) {
  return el(
    "button",
    {
      type: "button",
      className: "btn btn-ghost btn-xs",
      onClick: () => onCopy(textToCopy),
    },
    t("copyBtn", lang)
  );
}

/** Build a clickable token chip; clicking any token anywhere jumps straight to the Token Inspector. */
function makeTokenChip(token, kind, showZwnj, onInspectToken, extraClass = "") {
  const chip = el("button", {
    type: "button",
    className: `token-chip kind-${kind} ${extraClass}`.trim(),
    title: `${kind} — click to inspect`,
    onClick: () => onInspectToken(token),
  });
  appendZwnjText(chip, token, showZwnj);
  return chip;
}

/** Tab 1: Render Stages 2 through 6 vertically so you can trace every step of the NLP pipeline. */
export function renderStagesPanel(container, result, { lang, showZwnj, onCopy, onInspectToken }) {
  container.replaceChildren();
  if (!result) return;

  const st = result.stats;
  const meta = result.ui_meta;
  const isNer = result.mode === "ner";

  // Stage 2: Cleaning (HTML tags, invisible chars, PII, URLs, hashtags)
  const cleanBox = el("div", { className: "text-output-box" });
  appendZwnjText(cleanBox, meta.cleaned_display, showZwnj);
  container.appendChild(
    el("article", { className: "stage-card" }, [
      el("div", { className: "stage-header" }, [
        el("div", { className: "stage-title-wrap" }, [
          el("span", { className: "stage-num" }, "۲"),
          el("h3", { className: "stage-title" }, t("stage2Title", lang)),
        ]),
        el("div", { className: "stage-meta" }, [
          createCopyBtn(result.cleaned_text, onCopy, lang),
        ]),
      ]),
      el("div", { className: "stage-body" }, [
        cleanBox,
        renderAuditSection(result.audit, "cleaning", lang, showZwnj),
      ]),
    ])
  );

  // Stage 3: Normalization (NFKC, Persian letters/digits, repeats, ZWNJ spacing, punctuation)
  const normBox = el("div", { className: "text-output-box" });
  appendZwnjText(normBox, result.normalized_text, showZwnj);
  container.appendChild(
    el("article", { className: "stage-card" }, [
      el("div", { className: "stage-header" }, [
        el("div", { className: "stage-title-wrap" }, [
          el("span", { className: "stage-num" }, "۳"),
          el("h3", { className: "stage-title" }, t("stage3Title", lang)),
        ]),
        el("div", { className: "stage-meta" }, [
          el(
            "span",
            { className: `delta-pill ${st.is_idempotent ? "delta-good" : "delta-bad"}` },
            st.is_idempotent ? t("idempotentPass", lang) : t("idempotentFail", lang)
          ),
          createCopyBtn(result.normalized_text, onCopy, lang),
        ]),
      ]),
      el("div", { className: "stage-body" }, [
        normBox,
        renderAuditSection(result.audit, "normalization", lang, showZwnj),
      ]),
    ])
  );

  // Stage 4: Tokenization (Sentences + full list of color-coded Word Tokens)
  const sentencesWrap = el("div", { className: "sentence-list" });
  result.sentences.forEach((sent, idx) => {
    const sentTokens = result.tokens_per_sentence?.[idx] || [];
    const sentText = makeZwnjSpan(sent, showZwnj);
    const miniChips = el("div", { className: "token-cloud" });
    for (const tok of sentTokens) {
      miniChips.appendChild(makeTokenChip(tok, tok.includes(ZWNJ) ? "zwnj_word" : "word", showZwnj, onInspectToken));
    }
    sentencesWrap.appendChild(
      el("div", { className: "sentence-row" }, [
        el("div", { className: "sentence-head" }, [
          el("span", { className: "sentence-idx" }, `#${idx + 1}`),
          sentText,
        ]),
        miniChips,
      ])
    );
  });

  const allTokensCloud = el("div", { className: "token-cloud" });
  result.word_tokens.forEach((tok, idx) => {
    const kind = meta.token_kinds[idx] || "word";
    allTokensCloud.appendChild(makeTokenChip(tok, kind, showZwnj, onInspectToken));
  });

  container.appendChild(
    el("article", { className: "stage-card" }, [
      el("div", { className: "stage-header" }, [
        el("div", { className: "stage-title-wrap" }, [
          el("span", { className: "stage-num" }, "۴"),
          el("h3", { className: "stage-title" }, t("stage4Title", lang)),
        ]),
        el("div", { className: "stage-meta" }, [
          el("span", { className: "delta-pill delta-neutral" }, `${st.sentence_count} | ${st.final_token_count} ${t("tokensUnit", lang)}`),
        ]),
      ]),
      el("div", { className: "stage-body" }, [
        el("h4", { className: "audit-title" }, t("sentencesHeading", lang)),
        sentencesWrap,
        el("h4", { className: "audit-title" }, t("wordTokensHeading", lang)),
        allTokensCloud,
      ]),
    ])
  );

  // Stage 5: Stopword Removal (skipped in NER mode)
  const stage5Body = el("div", { className: "stage-body" });
  if (isNer) {
    stage5Body.appendChild(el("div", { className: "alert alert-info" }, t("nerSkipStage5", lang)));
  } else {
    const keptCloud = el("div", { className: "token-cloud" });
    for (const tok of result.content_tokens) {
      keptCloud.appendChild(makeTokenChip(tok, tok.includes(ZWNJ) ? "zwnj_word" : "word", showZwnj, onInspectToken));
    }
    const removedCloud = el("div", { className: "token-cloud" });
    for (const item of meta.removed_summary) {
      const label = item.count > 1 ? `${item.token} (×${item.count})` : item.token;
      removedCloud.appendChild(
        el(
          "button",
          {
            type: "button",
            className: "token-chip kind-removed",
            onClick: () => onInspectToken(item.token),
          },
          makeZwnjSpan(label, showZwnj)
        )
      );
    }
    stage5Body.append(
      el("h4", { className: "audit-title" }, `${t("keptTokensHeading", lang)} (${result.content_tokens.length})`),
      keptCloud,
      el("h4", { className: "audit-title" }, `${t("removedTokensHeading", lang)} (${result.removed_stopwords.length})`),
      removedCloud
    );
  }
  container.appendChild(
    el("article", { className: "stage-card" }, [
      el("div", { className: "stage-header" }, [
        el("div", { className: "stage-title-wrap" }, [
          el("span", { className: "stage-num" }, "۵"),
          el("h3", { className: "stage-title" }, t("stage5Title", lang)),
        ]),
        el("div", { className: "stage-meta" }, [
          el("span", { className: "delta-pill delta-good" }, `${st.final_token_count} → ${st.content_token_count}`),
        ]),
      ]),
      stage5Body,
    ])
  );

  // Stage 6: Stemming & Lemmatization (also skipped in NER mode)
  const stage6Body = el("div", { className: "stage-body" });
  if (isNer) {
    stage6Body.appendChild(el("div", { className: "alert alert-info" }, t("nerSkipStage6", lang)));
  } else {
    stage6Body.appendChild(el("h4", { className: "audit-title" }, t("changedMappingsHeading", lang)));
    if (!meta.changed_mappings.length) {
      stage6Body.appendChild(el("div", { className: "ex-privacy" }, t("noWordChanged", lang)));
    } else {
      const tbody = el("tbody");
      for (const m of meta.changed_mappings) {
        const row = el("tr", { className: "clickable-row", onClick: () => onInspectToken(m.token) }, [
          el("td", { className: "rtl-cell" }, makeZwnjSpan(m.token, showZwnj)),
          el("td", { className: "rtl-cell" }, makeZwnjSpan(m.stem, showZwnj)),
          el("td", { className: "rtl-cell" }, [
            makeZwnjSpan(m.lemma, showZwnj),
            // Highlight words where dictionary lemmatization improved upon rule-based stemming!
            m.stem_differs_from_lemma
              ? el("span", { className: "delta-pill delta-neutral", style: "margin-inline-start:6px" }, "Dict")
              : null,
          ]),
        ]);
        tbody.appendChild(row);
      }
      stage6Body.appendChild(
        el("div", { className: "table-wrap" }, [
          el("table", { className: "data-table" }, [
            el("thead", {}, [
              el("tr", {}, [
                el("th", {}, t("colToken", lang)),
                el("th", {}, t("colStem", lang)),
                el("th", {}, t("colLemma", lang)),
              ]),
            ]),
            tbody,
          ]),
        ])
      );
    }

    const lemmasCloud = el("div", { className: "token-cloud" });
    for (const lem of result.lemmas) {
      lemmasCloud.appendChild(makeTokenChip(lem, "lemma", showZwnj, onInspectToken));
    }
    const stemsCloud = el("div", { className: "token-cloud" });
    for (const stm of result.stems) {
      stemsCloud.appendChild(makeTokenChip(stm, "word", showZwnj, onInspectToken));
    }

    stage6Body.append(
      el("h4", { className: "audit-title" }, `${t("finalLemmasHeading", lang)} (${result.lemmas.length})`),
      lemmasCloud,
      el("h4", { className: "audit-title" }, `${t("finalStemsHeading", lang)} (${result.stems.length})`),
      stemsCloud
    );
  }

  container.appendChild(
    el("article", { className: "stage-card" }, [
      el("div", { className: "stage-header" }, [
        el("div", { className: "stage-title-wrap" }, [
          el("span", { className: "stage-num" }, "۶"),
          el("h3", { className: "stage-title" }, t("stage6Title", lang)),
        ]),
        el("div", { className: "stage-meta" }, [
          createCopyBtn(result.lemmas.join(" "), onCopy, lang),
        ]),
      ]),
      stage6Body,
    ])
  );
}

/** Tab 2: Render the Token/Vocabulary reduction bar chart + searchable/filterable token table. */
export function renderTokensPanel(container, result, state, handlers) {
  container.replaceChildren();
  if (!result) return;
  const { lang, showZwnj, tokenSearch, tokenFilter } = state;
  const st = result.stats;
  const meta = result.ui_meta;

  // 1. Reduction Bar Chart across stages (blue = total tokens, green = unique vocabulary types)
  const maxTokens = Math.max(st.raw_token_count, st.final_token_count, 1);
  const maxVocab = Math.max(st.raw_vocab_size, st.final_vocab_size, 1);
  const stages = [
    { label: "1. Raw split()", tokens: st.raw_token_count, vocab: st.raw_vocab_size },
    { label: "4. Tokenization", tokens: st.final_token_count, vocab: st.final_vocab_size },
    { label: "5. Stopword Removal", tokens: st.content_token_count, vocab: st.content_vocab_size },
    { label: "6. Stemming", tokens: st.content_token_count, vocab: st.stem_vocab_size },
    { label: "6. Lemmatization", tokens: st.content_token_count, vocab: st.lemma_vocab_size },
  ];

  const funnelList = el("div", { className: "funnel-list" });
  for (const row of stages) {
    const tokPct = Math.round((row.tokens / maxTokens) * 100);
    const vocPct = Math.round((row.vocab / maxVocab) * 100);
    funnelList.appendChild(
      el("div", { className: "funnel-row" }, [
        el("strong", {}, row.label),
        el("div", { style: "display:flex;flex-direction:column;gap:4px;" }, [
          el("div", { className: "funnel-bar-track", title: `${row.tokens} ${t("tokensUnit", lang)}` }, [
            el("div", { className: "funnel-bar-fill", style: `width:${tokPct}%` }),
          ]),
          el("div", { className: "funnel-bar-track", title: `${row.vocab} ${t("typesUnit", lang)}` }, [
            el("div", { className: "funnel-bar-fill vocab", style: `width:${vocPct}%` }),
          ]),
        ]),
        el("div", { className: "mono" }, `${row.tokens} tok / ${row.vocab} typ`),
      ])
    );
  }
  container.appendChild(
    el("section", { className: "card" }, [
      el("h3", { className: "card-heading" }, t("stageAnalyticsTitle", lang)),
      funnelList,
    ])
  );

  // 2. Filterable Token Table
  const filters = [
    { id: "all", label: t("filterAll", lang) },
    { id: "kept", label: t("filterKept", lang) },
    { id: "removed", label: t("filterRemoved", lang) },
    { id: "changed", label: t("filterChanged", lang) },
    { id: "zwnj", label: t("filterZwnj", lang) },
  ];

  const searchInput = el("input", {
    id: "token-search-input",
    type: "search",
    className: "text-input",
    value: tokenSearch,
    placeholder: t("searchTokensPlaceholder", lang),
    onInput: (e) => handlers.onTokenSearch(e.target.value),
  });

  const pills = el("div", { className: "filter-pills" });
  for (const f of filters) {
    pills.appendChild(
      el(
        "button",
        {
          type: "button",
          className: `filter-pill ${tokenFilter === f.id ? "active" : ""}`,
          onClick: () => handlers.onTokenFilter(f.id),
        },
        f.label
      )
    );
  }

  const query = tokenSearch.trim().toLowerCase();
  const rows = result.token_table
    .map((row, idx) => ({ ...row, kind: meta.token_kinds[idx] || "word" }))
    .filter((row) => {
      if (tokenFilter === "kept" && row.removed) return false;
      if (tokenFilter === "removed" && !row.removed) return false;
      if (tokenFilter === "changed" && (row.removed || (row.stem === row.token && row.lemma === row.token))) return false;
      if (tokenFilter === "zwnj" && !row.token.includes(ZWNJ)) return false;
      if (query) {
        const hay = `${row.token} ${row.stem || ""} ${row.lemma || ""}`.toLowerCase();
        if (!hay.includes(query)) return false;
      }
      return true;
    });

  const tbody = el("tbody");
  for (const row of rows) {
    tbody.appendChild(
      el(
        "tr",
        { className: "clickable-row", onClick: () => handlers.onInspectToken(row.token) },
        [
          el("td", { className: "mono" }, String(row.position)),
          el("td", { className: "rtl-cell" }, makeZwnjSpan(row.token, showZwnj)),
          el("td", { className: "mono" }, row.kind),
          el(
            "td",
            {},
            el(
              "span",
              { className: `delta-pill ${row.removed ? "delta-bad" : "delta-good"}` },
              row.removed ? t("statusRemoved", lang) : t("statusKept", lang)
            )
          ),
          el("td", { className: "rtl-cell" }, row.stem ? makeZwnjSpan(row.stem, showZwnj) : "—"),
          el("td", { className: "rtl-cell" }, row.lemma ? makeZwnjSpan(row.lemma, showZwnj) : "—"),
        ]
      )
    );
  }

  container.appendChild(
    el("section", { className: "card" }, [
      el("div", { className: "filter-bar", style: "margin-bottom:12px;" }, [searchInput, pills]),
      el("div", { className: "table-wrap" }, [
        el("table", { className: "data-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", {}, t("colPosition", lang)),
              el("th", {}, t("colToken", lang)),
              el("th", {}, t("colKind", lang)),
              el("th", {}, t("colStatus", lang)),
              el("th", {}, t("colStem", lang)),
              el("th", {}, t("colLemma", lang)),
            ]),
          ]),
          tbody,
        ]),
      ]),
    ])
  );
}

/** Tab 3: Render a 2x2 comparison grid showing how general, sentiment, topic, and ner differ. */
export function renderComparePanel(container, compareData, activeMode, { lang, showZwnj, onSelectMode, onCopy }) {
  container.replaceChildren();
  if (!compareData) {
    container.appendChild(
      el("section", { className: "card empty-state" }, t("compareEmptyHint", lang))
    );
    return;
  }

  const grid = el("div", { className: "compare-grid" });
  for (const modeId of ["general", "sentiment", "topic", "ner"]) {
    const res = compareData.modes[modeId];
    if (!res) continue;
    const st = res.stats;
    const normBox = el("div", { className: "text-output-box" });
    appendZwnjText(normBox, res.normalized_text, showZwnj);

    const lemmasCloud = el("div", { className: "token-cloud" });
    for (const tok of res.lemmas.slice(0, 35)) {
      lemmasCloud.appendChild(el("span", { className: "token-chip kind-lemma" }, makeZwnjSpan(tok, showZwnj)));
    }
    if (res.lemmas.length > 35) {
      lemmasCloud.appendChild(el("span", { className: "token-chip" }, `+${res.lemmas.length - 35}`));
    }

    grid.appendChild(
      el("article", { className: `compare-card ${activeMode === modeId ? "active-mode" : ""}` }, [
        el("div", { className: "editor-header", style: "margin:0" }, [
          el("div", { style: "display:flex;align-items:center;gap:8px;" }, [
            el("span", { className: "mode-code" }, modeId),
            el(
              "span",
              { className: `delta-pill ${st.is_idempotent ? "delta-good" : "delta-bad"}` },
              st.is_idempotent ? "✅ Idempotent" : "❌"
            ),
          ]),
          el("div", { style: "display:flex;gap:6px;" }, [
            createCopyBtn(res.normalized_text, onCopy, lang),
            el(
              "button",
              {
                type: "button",
                className: "btn btn-secondary btn-xs",
                onClick: () => onSelectMode(modeId),
              },
              modeId === activeMode ? "Active" : "Use"
            ),
          ]),
        ]),
        el(
          "div",
          { className: "editor-metrics" },
          `Tokens: ${st.final_token_count} → ${st.content_token_count} | Lemma Vocab: ${st.lemma_vocab_size} | Sentences: ${st.sentence_count}`
        ),
        normBox,
        el("h4", { className: "audit-title", style: "margin:4px 0 0" }, t("finalLemmasHeading", lang)),
        lemmasCloud,
      ])
    );
  }
  container.appendChild(grid);
}

/** Tab 4: Render the Single-Token Inspector and Multi-Document Batch Corpus Processor. */
export function renderToolsPanel(container, state, handlers) {
  container.replaceChildren();
  const { lang, showZwnj, tokenInspectInput, tokenInspectResult, batchTextInput, batchColumn, batchResult } = state;

  // 1. Single-Token Deep Inspector
  const inspectorCard = el("section", { className: "card" }, [
    el("h3", { className: "card-heading" }, t("tokenInspectorTitle", lang)),
    el(
      "form",
      {
        className: "inspector-form",
        onSubmit: (e) => {
          e.preventDefault();
          const inp = e.target.querySelector("input");
          handlers.onInspectToken(inp.value);
        },
      },
      [
        el("input", {
          id: "token-inspector-input",
          type: "text",
          className: "text-input rtl-cell",
          dir: "rtl",
          value: tokenInspectInput,
          placeholder: t("tokenInspectorPlaceholder", lang),
        }),
        el("button", { type: "submit", className: "btn btn-primary" }, t("inspectBtn", lang)),
      ]
    ),
  ]);

  if (tokenInspectResult) {
    const r = tokenInspectResult;
    const statsGrid = el("div", { className: "inspector-result-grid" }, [
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Normalized Target"),
        el("div", { className: "mini-stat-value rtl-cell" }, makeZwnjSpan(r.target || "—", showZwnj)),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, t("colStem", lang)),
        el("div", { className: "mini-stat-value rtl-cell" }, makeZwnjSpan(r.stem || "—", showZwnj)),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, t("colLemma", lang)),
        el("div", { className: "mini-stat-value rtl-cell" }, makeZwnjSpan(r.lemma || "—", showZwnj)),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Stage 5 Status"),
        el(
          "div",
          { className: "mini-stat-value" },
          r.stages_5_6_skipped
            ? "Skipped (NER)"
            : r.removed_in_stage5
            ? t("statusRemoved", lang)
            : t("statusKept", lang)
        ),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "ZWNJ Parts"),
        el("div", { className: "mini-stat-value rtl-cell" }, (r.zwnj_parts || []).join(" + ") || "—"),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Verb / Plural Dictionary"),
        el(
          "div",
          { className: "mini-stat-value" },
          r.verb_analysis
            ? `${r.verb_analysis.infinitive} (${r.verb_analysis.negative ? "neg" : "pos"})`
            : r.is_irregular_plural
            ? "Broken Plural"
            : r.kept_for_sentiment
            ? "Sentiment Keep"
            : "Rule-based"
        ),
      ]),
    ]);
    inspectorCard.appendChild(statsGrid);
  }

  // 2. Batch / Corpus File Processor
  const batchTextarea = el("textarea", {
    id: "batch-textarea",
    className: "raw-textarea",
    dir: "rtl",
    rows: "5",
    placeholder: "سلاااام به همه!\nکتاب‌ها را مطالعه می‌کنم.\nبرای اطلاعات بیشتر به https://example.com بروید.",
    onInput: (e) => handlers.onBatchTextChange(e.target.value),
  });
  batchTextarea.value = batchTextInput;

  const colInput = el("input", {
    type: "text",
    className: "text-input",
    value: batchColumn,
    placeholder: t("batchTextColumnPlaceholder", lang),
    onInput: (e) => handlers.onBatchColumnChange(e.target.value),
  });

  const uploadInput = el("input", {
    type: "file",
    accept: ".txt,.csv,.jsonl,text/plain,text/csv,application/json",
    hidden: "true",
    onChange: (e) => {
      const file = e.target.files?.[0];
      if (file) handlers.onBatchUpload(file);
      // Clear file input value so selecting the same file twice still fires `change`.
      e.target.value = "";
    },
  });

  const batchCard = el("section", { className: "card" }, [
    el("h3", { className: "card-heading" }, t("batchTitle", lang)),
    el("p", { className: "brand-subtitle", style: "margin-bottom:10px" }, t("batchDesc", lang)),
    batchTextarea,
    el("div", { className: "editor-footer" }, [
      el("div", { style: "display:flex;flex-wrap:wrap;gap:8px;align-items:center" }, [
        colInput,
        el("label", { className: "btn btn-secondary btn-sm" }, [
          t("batchUploadBtn", lang),
          uploadInput,
        ]),
      ]),
      el("div", { style: "display:flex;flex-wrap:wrap;gap:8px" }, [
        el(
          "button",
          {
            type: "button",
            className: "btn btn-secondary btn-sm",
            onClick: () => handlers.onBatchExport("json"),
          },
          t("batchExportJson", lang)
        ),
        el(
          "button",
          {
            type: "button",
            className: "btn btn-secondary btn-sm",
            onClick: () => handlers.onBatchExport("csv"),
          },
          t("batchExportCsv", lang)
        ),
        el(
          "button",
          {
            type: "button",
            className: "btn btn-primary",
            onClick: () => handlers.onRunBatch(),
          },
          t("batchRunBtn", lang)
        ),
      ]),
    ]),
  ]);

  if (batchResult) {
    const s = batchResult.summary;
    const summaryGrid = el("div", { className: "inspector-result-grid" }, [
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Documents"),
        el("div", { className: "mini-stat-value" }, String(s.document_count)),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Corpus Vocab Compression"),
        el(
          "div",
          { className: "mini-stat-value" },
          `${s.corpus_raw_vocab} → ${s.corpus_final_vocab} (-${s.corpus_vocab_reduction_pct}%)`
        ),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Tokens (Raw → Content)"),
        el("div", { className: "mini-stat-value" }, `${s.total_raw_tokens} → ${s.total_content_tokens}`),
      ]),
      el("div", { className: "mini-stat" }, [
        el("div", { className: "mini-stat-label" }, "Idempotency"),
        el(
          "div",
          { className: "mini-stat-value" },
          `${s.idempotent_count}/${s.document_count} ${s.all_idempotent ? "✅" : "⚠️"}`
        ),
      ]),
    ]);

    const topLemmasCloud = el("div", { className: "token-cloud", style: "margin-top:10px" });
    for (const item of s.top_lemmas || []) {
      topLemmasCloud.appendChild(
        el("span", { className: "token-chip kind-lemma" }, `${item.token} (×${item.count})`)
      );
    }

    const docTbody = el("tbody");
    // Cap table preview at 100 rows in the browser so huge files stay snappy (CSV/JSON export still includes all!).
    for (const doc of (batchResult.documents || []).slice(0, 100)) {
      docTbody.appendChild(
        el("tr", {}, [
          el("td", { className: "mono" }, doc.id),
          el("td", { className: "rtl-cell" }, makeZwnjSpan(doc.normalized_text, showZwnj)),
          el("td", { className: "rtl-cell" }, makeZwnjSpan((doc.lemmas || []).join(" | "), showZwnj)),
          el("td", { className: "mono" }, `${doc.stats.final_token_count} → ${doc.stats.content_token_count}`),
        ])
      );
    }

    batchCard.append(
      summaryGrid,
      el("h4", { className: "audit-title", style: "margin-top:14px" }, "Top Corpus Lemmas"),
      topLemmasCloud,
      el("div", { className: "table-wrap", style: "margin-top:12px" }, [
        el("table", { className: "data-table" }, [
          el("thead", {}, [
            el("tr", {}, [
              el("th", {}, "ID"),
              el("th", {}, "Normalized"),
              el("th", {}, "Final Lemmas"),
              el("th", {}, "Tokens"),
            ]),
          ]),
          docTbody,
        ]),
      ])
    );
  }

  container.appendChild(el("div", { className: "tools-grid" }, [inspectorCard, batchCard]));
}
