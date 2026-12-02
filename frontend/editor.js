"use strict";

/*
 * Humaniser Editor — the competitor-parity workspace.
 *
 * The document is held as an array of sentences. Every action (Improve,
 * Rewrite, Shorten, Cite) replaces one sentence, so the surrounding text is
 * never re-paraphrased behind the writer's back. Analysis is always re-run on
 * the current text, which is why the score card and the findings list can
 * never drift out of sync with what is on screen.
 */

const EditorAPI = "/api/v1";
const ed = {
  sentences: [],        // [{ text, label, score }]
  phrases: [],          // [{ sentence, start, end }] relative to each sentence
  quotes: [],           // [[start, end], ...] relative to each sentence
  synonyms: [],         // [{sentence, start, end, word, alternatives}]
  activeIndex: null,
  report: null,
  busy: false,
  history: [],          // snapshots of sentences, newest last
  deepReady: false,     // local generative model reachable and enabled
  deepPlan: null,       // last sentence selection shown to the writer
};

const eq = (selector) => document.querySelector(selector);

function edEscape(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

async function edApi(path, body) {
  const response = await fetch(EditorAPI + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  return response.json();
}

function edToast(message) {
  const el = eq("#toast");
  if (!el) return;
  el.textContent = message;
  el.hidden = false;
  clearTimeout(edToast.timer);
  edToast.timer = setTimeout(() => { el.hidden = true; }, 3600);
}

function edLog(message, detail) {
  const log = eq("#editor-log");
  if (!log) return;
  const item = document.createElement("div");
  item.className = "log-item";
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  item.innerHTML = `<div class="t">${edEscape(time)}</div>${edEscape(message)}` +
    (detail ? `<div class="t">${edEscape(detail)}</div>` : "");
  log.prepend(item);
  while (log.children.length > 40) log.lastChild.remove();
}

/* ------------- rendering ------------- */

function edSentenceHtml(sentence, index) {
  const marks = ed.synonyms
    .filter((item) => item.sentence === index)
    .map((item) => ({ start: item.start, end: item.end, cls: "syn" }));
  ed.phrases.filter((p) => p.sentence === index).forEach((p) => marks.push({ ...p, cls: "tell" }));
  ed.quotes.filter((q) => q.sentence === index).forEach((q) => marks.push({ ...q, cls: "quoted" }));
  // A formulaic phrase wins over a single-word synonym marker on overlap.
  marks.sort((a, b) => a.start - b.start || b.end - a.end);

  let html = "";
  let cursor = 0;
  marks.forEach((mark) => {
    const start = Math.max(mark.start, cursor);
    if (start >= mark.end || mark.end > sentence.length) return;
    html += edEscape(sentence.slice(cursor, start));
    if (mark.cls === "syn") {
      html += `<span class="syn" data-syn="${mark.start}" data-syn-end="${mark.end}">${edEscape(sentence.slice(start, mark.end))}</span>`;
    } else if (mark.cls === "quoted") {
      html += `<mark class="quoted">${edEscape(sentence.slice(start, mark.end))}</mark>`;
    } else {
      html += `<mark class="tell">${edEscape(sentence.slice(start, mark.end))}</mark>`;
    }
    cursor = mark.end;
  });
  html += edEscape(sentence.slice(cursor));
  return html;
}

function edRender() {
  const surface = eq("#editor-surface");
  if (!surface) return;
  if (!ed.sentences.length) {
    surface.textContent = "";
    return;
  }
  surface.innerHTML = ed.sentences.map((sentence, index) => {
    const kind = sentence.label === "ai" ? "flagged" : sentence.label === "mixed" ? "watch" : "human";
    return `<span class="sentence ${kind}" data-index="${index}">${edSentenceHtml(sentence.text, index)}</span>`;
  }).join(" ");
  edUpdateStats();
}

function edUpdateStats() {
  const text = ed.sentences.map((s) => s.text).join(" ");
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const flagged = ed.sentences.filter((s) => s.label === "ai").length;
  eq("#editor-stats").textContent = `${words} words · ${ed.sentences.length} sentences` +
    (ed.report ? ` · ${flagged} flagged` : "");
}

function edPlainText() {
  return ed.sentences.map((sentence) => sentence.text).join(" ");
}

/* ------------- analysis ------------- */

function edMapPhrases(text, readiness) {
  const offsets = [];
  let cursor = 0;
  ed.sentences.forEach((sentence) => {
    const start = text.indexOf(sentence.text, cursor);
    const safeStart = start === -1 ? cursor : start;
    offsets.push([safeStart, safeStart + sentence.text.length]);
    cursor = safeStart + sentence.text.length;
  });
  const map = (start, end) => {
    for (let index = 0; index < offsets.length; index += 1) {
      const [from, to] = offsets[index];
      if (start >= from && start < to) {
        return { sentence: index, start: start - from, end: Math.min(end - from, to - from) };
      }
    }
    return null;
  };
  ed.phrases = ((readiness && readiness.phrases && readiness.phrases.matches) || [])
    .map((item) => map(item.start, item.end)).filter(Boolean);
  ed.quotes = [];
  return map;
}

async function edAnalyse(silent) {
  const text = edPlainText().trim();
  if (!text) {
    edToast("Write or paste some text first.");
    return;
  }
  eq("#btn-editor-analyse").disabled = true;
  try {
    const report = await edApi("/detect", { text, include_sentences: true });
    ed.report = report;
    ed.sentences = (report.sentences || []).map((item) => ({
      text: item.text.trim(), label: item.label, score: item.score,
    }));
    const canonical = edPlainText();
    const map = edMapPhrases(canonical, report.readiness);
    try {
      const quoteReport = await edApi("/quotes", { text: canonical });
      ed.quotes = (quoteReport.quotes || [])
        .map((passage) => map(passage.start, passage.end)).filter(Boolean);
    } catch (_) {
      ed.quotes = [];
    }
    ed.synonyms = [];
    try {
      const syn = await edApi("/synonyms", { text: canonical, limit: 5 });
      ed.synonyms = (syn.words || [])
        .map((item) => {
          const mapped = map(item.start, item.end);
          return mapped ? { ...mapped, word: item.word, alternatives: item.alternatives } : null;
        })
        .filter(Boolean);
    } catch (_) {
      ed.synonyms = [];
    }
    edRender();
    edRenderScore(report);
    edRenderFindings(report.readiness);
    if (ed.activeIndex !== null && ed.activeIndex < ed.sentences.length) {
      const keep = eq("#editor-surface").querySelector(`.sentence[data-index="${ed.activeIndex}"]`);
      if (keep) keep.classList.add("active");
      edUpdateSelectionLabel();
    } else if (ed.sentences.length) {
      ed.activeIndex = 0;
      edUpdateSelectionLabel();
    }
    edRenderGrammar(report.readiness ? await edGrammar(true) : null);
    if (!silent) {
      edLog(
        `Analysed ${ed.sentences.length} sentences`,
        `score ${report.score.toFixed(0)}% · ${report.readiness.high_count} high-priority finding(s)`
      );
    }
  } catch (error) {
    edToast(error.message);
  } finally {
    eq("#btn-editor-analyse").disabled = false;
  }
}

function edRenderScore(report) {
  eq("#editor-score-empty").hidden = true;
  eq("#editor-score-card").hidden = false;
  const score = report.score;
  const band = score >= 70 ? "ai" : score >= 45 ? "mixed" : "human";
  const gauge = eq("#gauge-fill");
  const length = 157;
  gauge.setAttribute("class", `gauge-fill ${band}`);
  gauge.style.strokeDashoffset = String(length - (length * Math.min(100, Math.max(0, score))) / 100);
  eq("#editor-score").textContent = `${score.toFixed(0)}%`;
  eq("#editor-category").textContent = report.category;
  eq("#editor-model").textContent = `${report.model.name} ${report.model.version}`;

  const probs = report.probabilities || {};
  const rows = [
    ["AI-generated", probs.ai_generated ?? 0, "ai", "#dc2626"],
    ["AI-refined / paraphrased", probs.ai_assisted_or_paraphrased ?? 0, "refined", "#b9770e"],
    ["Human-written", probs.likely_human ?? 0, "human", "#1e8449"],
  ];
  eq("#editor-split").innerHTML = rows.map(([label, value, cls, colour]) => `
    <div class="split-item ${cls}">
      <div class="k">${edEscape(label)}</div>
      <div class="v">${Number(value).toFixed(0)}%</div>
      <div class="bar"><span style="width:${Math.min(100, Math.max(0, Number(value)))}%;background:${colour}"></span></div>
    </div>`).join("");

  const uncertainty = report.uncertainty || {};
  eq("#editor-uncertainty").textContent =
    `Confidence: ${uncertainty.confidence || "n/a"} · range ${Number(uncertainty.lower_bound || 0).toFixed(0)}–` +
    `${Number(uncertainty.upper_bound || 0).toFixed(0)}%. ${uncertainty.note || ""}`;
}

function edRenderFindings(readiness) {
  const container = eq("#editor-findings");
  if (!readiness || !readiness.findings || !readiness.findings.length) {
    container.innerHTML = '<p class="muted">No findings. Nothing in the audit stands out.</p>';
    eq("#editor-findings-count").textContent = "clean";
    return;
  }
  eq("#editor-findings-count").textContent = `${readiness.findings.length} finding(s)`;
  container.innerHTML = readiness.findings.map((finding) => `
    <div class="finding ${edEscape(finding.severity)}">
      <div class="finding-head">
        <span>${edEscape(finding.title)}</span>
        <span class="sev">${edEscape(finding.severity)}</span>
      </div>
      <div class="action">${edEscape(finding.action)}</div>
      <div class="detail">${edEscape(finding.detail)}</div>
      <div class="finding-actions">
        <button class="btn" data-fix-finding="${edEscape(finding.key)}" data-fix-severity="${edEscape(finding.severity)}">Fix these</button>
      </div>
    </div>`).join("");
}

/* ------------- floating toolbar ------------- */

function edHideToolbar() {
  eq("#floating-toolbar").hidden = true;
  document.querySelectorAll(".doc-surface .sentence.active")
    .forEach((el) => el.classList.remove("active"));
}

function edSentenceUnder(node) {
  const element = node && node.nodeType === 1 ? node : node && node.parentElement;
  return element ? element.closest(".sentence") : null;
}

/**
 * Show the sentence actions.
 *
 * A plain click counts: requiring a text selection meant most people never saw
 * the toolbar at all, so Improve/Rewrite/Continue looked like dead buttons.
 * When text is selected the toolbar follows the selection; otherwise it sits
 * over the sentence that was clicked.
 */
function edShowToolbar(useSelection = true) {
  const surface = eq("#editor-surface");
  if (!surface) return;
  const toolbar = eq("#floating-toolbar");
  const selection = window.getSelection();
  let sentenceEl = null;
  let rect = null;

  if (useSelection && selection && selection.rangeCount && !selection.isCollapsed) {
    if (surface.contains(selection.anchorNode)) {
      sentenceEl = edSentenceUnder(selection.anchorNode);
      rect = selection.getRangeAt(0).getBoundingClientRect();
    }
  }
  if (!sentenceEl && ed.activeIndex !== null) {
    sentenceEl = surface.querySelector(`.sentence[data-index="${ed.activeIndex}"]`);
  }
  if (!sentenceEl) { edHideToolbar(); return; }
  if (!rect) rect = sentenceEl.getBoundingClientRect();
  if (!rect || (!rect.width && !rect.height)) rect = sentenceEl.getBoundingClientRect();

  document.querySelectorAll(".doc-surface .sentence.active")
    .forEach((el) => el.classList.remove("active"));
  sentenceEl.classList.add("active");
  ed.activeIndex = Number(sentenceEl.dataset.index);

  const wrap = surface.parentElement.getBoundingClientRect();
  toolbar.hidden = false;
  const width = toolbar.offsetWidth || 520;
  const left = Math.min(
    Math.max(rect.left - wrap.left + Math.min(rect.width, 360) / 2, width / 2 + 8),
    Math.max(wrap.width - width / 2 - 8, width / 2 + 8)
  );
  toolbar.style.left = `${left}px`;
  toolbar.style.top = `${Math.max(rect.top - wrap.top - 8, 38)}px`;
  edUpdateSelectionLabel();
}

function edUpdateSelectionLabel() {
  const label = eq("#editor-selection-label");
  if (!label) return;
  if (ed.activeIndex === null) {
    label.textContent = "Click a sentence to act on it.";
    return;
  }
  const sentence = ed.sentences[ed.activeIndex];
  const preview = sentence ? sentence.text.slice(0, 90) : "";
  label.innerHTML = `Editing <strong>sentence ${ed.activeIndex + 1}</strong>` +
    (preview ? ` — “${edEscape(preview)}${(sentence.text || "").length > 90 ? "…" : ""}”` : "");
}

/* ------------- undo ------------- */

/*
 * Every destructive action (whole-draft Improve, tone rewrite, grammar repair,
 * sentence rewrite) pushes a snapshot first, so a rewrite the writer dislikes
 * costs one click to undo rather than a re-paste. Snapshots are capped: the
 * point is a safety net, not a document history service.
 */
const ED_HISTORY_LIMIT = 20;

function edSnapshot() {
  if (!ed.sentences.length) return;
  const current = JSON.stringify(ed.sentences.map((item) => item.text));
  const last = ed.history[ed.history.length - 1];
  if (last && JSON.stringify(last.map((item) => item.text)) === current) return;
  ed.history.push(ed.sentences.map((item) => ({ ...item })));
  if (ed.history.length > ED_HISTORY_LIMIT) ed.history.shift();
  edUpdateUndoButton();
}

function edUpdateUndoButton() {
  const button = eq("#btn-editor-undo");
  if (!button) return;
  const depth = ed.history.length;
  button.disabled = depth === 0 || ed.busy;
  button.textContent = depth ? `Undo (${depth})` : "Undo";
  button.title = depth
    ? "Restore the text as it was before the last action"
    : "Nothing to undo yet.";
}

async function edUndo() {
  if (ed.busy || !ed.history.length) {
    edToast("Nothing to undo yet.");
    return;
  }
  ed.busy = true;
  try {
    ed.sentences = ed.history.pop();
    ed.activeIndex = null;
    edRender();
    edUpdateUndoButton();
    await edAnalyse(true);
    edLog("Undid the last action", `${ed.history.length} step(s) still available`);
  } catch (error) {
    edToast(error.message);
  } finally {
    ed.busy = false;
    edUpdateUndoButton();
  }
}

async function edReplaceSentence(index, text, label) {
  if (!text || !text.trim()) return;
  const unchanged = ed.sentences[index] && ed.sentences[index].text.trim() === text.trim();
  if (!unchanged) edSnapshot();
  ed.sentences[index] = { text: text.trim(), label: label || "human", score: 0 };
  edRender();
  await edAnalyse(true);
}

async function edAction(action) {
  if (ed.busy) return;
  const index = ed.activeIndex;
  if (index === null || !ed.sentences[index]) {
    edToast("Select a sentence first.");
    return;
  }
  const sentence = ed.sentences[index].text;
  const toolbar = eq("#floating-toolbar");
  [...toolbar.querySelectorAll("button")].forEach((b) => { b.disabled = true; });
  ed.busy = true;
  try {
    if (action === "improve" || action === "rewrite" || action === "shorten") {
      if (action === "improve") {
        const result = await edApi("/coach", {
          text: sentence, max_attempts: 3, min_severity: "medium", rewrite_level: "balanced",
        });
        const before = result.source.detector_score;
        const after = result.final.detector_score;
        await edReplaceSentence(index, result.final.text, "human");
        edLog(
          `Improved sentence ${index + 1} (${result.stop_reason})`,
          `local score ${before.toFixed(0)}% → ${after.toFixed(0)}% · ${result.attempts.length} pass(es)`
        );
        if (result.stop_reason === "no_change") {
          edToast("That sentence was already as plain as this engine can make it without changing the facts.");
        }
      } else if (action === "rewrite") {
        const mode = "human_written";
        const result = await edApi("/write", {
          text: sentence, mode, rewrite_level: "max", seed: Math.floor(Math.random() * 9999),
        });
        await edReplaceSentence(index, result.text, "human");
        edLog(`Rewrote sentence ${index + 1}`, "one pass · original meaning preserved where possible");
      } else {
        const result = await edApi("/write", { text: sentence, mode: "shorten" });
        await edReplaceSentence(index, result.text, "human");
        edLog(`Shortened sentence ${index + 1}`, "removed padding, kept the claim");
      }
    } else if (action === "cite") {
      const quoted = /^["“]/.test(sentence) ? sentence : `“${sentence.replace(/[.!?]+$/, "")}”`;
      const citation = ed.sentences[index].text.includes("(") ? "" : " (Author, Year, p. __)";
      ed.sentences[index] = { text: quoted + citation, label: "human", score: 0 };
      edRender();
      await edAnalyse(true);
      edLog(`Marked sentence ${index + 1} as a quotation`, "fill in Author, Year and page before submission");
    } else if (action === "continue") {
      const scaffold = await edApi("/continue", { text: sentence, context: edPlainText() });
      ed.sentences.splice(index + 1, 0, {
        text: scaffold.opener.includes("…") ? scaffold.opener : `${scaffold.opener} …`,
        label: "human", score: 0,
      });
      edRender();
      edLog(
        `Inserted a continuation scaffold — ${scaffold.gaps.length ? "evidence gaps: " + scaffold.gaps.join(", ") : "no evidence gaps"}`,
        scaffold.note
      );
      edLog("Other openers available", scaffold.openers.join(" · "));
      edToast("Scaffold added — write the substance yourself; this engine has no generative model.");
    } else if (action === "check-plagiarism") {
      await edCheckPlagiarism();
    }
  } catch (error) {
    edToast(error.message);
  } finally {
    ed.busy = false;
    [...toolbar.querySelectorAll("button")].forEach((b) => { b.disabled = false; });
    // The action rewrote or re-quoted that sentence, so re-anchor on it: the
    // writer can chain Improve -> Shorten without hunting for the sentence
    // again, which is the whole point of the toolbar. Only hide it when the
    // action destroyed the sentence positions (whole-draft actions).
    if (ed.activeIndex !== null && ed.sentences[ed.activeIndex]) {
      edShowToolbar(false);
      edUpdateSelectionLabel();
    } else {
      edHideToolbar();
    }
  }
}

/* ------------- plagiarism ------------- */

function edParseSources() {
  const raw = eq("#editor-sources").value;
  return raw.split(/^\s*---\s*$/m)
    .map((chunk, index) => ({ name: `pasted-${index + 1}`, text: chunk.trim() }))
    .filter((source) => source.text.length > 40);
}

async function edCheckPlagiarism() {
  const text = edPlainText().trim();
  if (!text) { edToast("Write something first."); return; }
  const sources = edParseSources();
  const folder = eq("#editor-source-folder").value.trim();
  if (!sources.length && !folder) {
    eq("#editor-plagiarism-result").innerHTML =
      '<p class="muted">Paste at least one source (or a folder) to compare against.</p>';
    return;
  }
  const body = { text, sources };
  if (folder) body.folder = folder;
  try {
    const result = await edApi("/plagiarism/check", body);
    eq("#editor-plagiarism-result").innerHTML = `
      <div style="margin-top:10px">
        <span class="level-badge ${edEscape(result.level)}">${edEscape(result.level)} overlap</span>
        <strong style="margin-left:8px">${result.overall_similarity}%</strong>
        <span class="muted">· longest run ${result.longest_match_words} words · ${result.sources_checked} source(s)</span>
      </div>` + (result.matches.length ? result.matches.map((match) => `
        <div class="plag-hit">
          <div><strong>${edEscape(match.source)}</strong> — ${match.similarity}% match, ${match.matched_words} words</div>
          <div class="excerpt">“${edEscape(match.excerpt_text || match.excerpt)}”</div>
        </div>`).join("") : '<p class="muted" style="margin-top:8px">No runs of 8+ shared words found.</p>');
    edLog("Originality check complete", `${result.overall_similarity}% overlap against ${result.sources_checked} source(s)`);
  } catch (error) {
    edToast(error.message);
  }
}

/* ------------- wiring ------------- */

function edInit() {
  const surface = eq("#editor-surface");
  if (!surface || surface.dataset.bound) return;
  surface.dataset.bound = "1";

  let timer = null;
  surface.addEventListener("input", () => {
    // Free typing invalidates the sentence map; keep the text and drop the marks.
    clearTimeout(timer);
    timer = setTimeout(() => {
      const text = (surface.innerText ?? surface.textContent ?? "").trim();
      ed.sentences = text ? [{ text, label: "human", score: 0 }] : [];
      ed.report = null;
      ed.phrases = [];
      ed.quotes = [];
      edUpdateStats();
      eq("#editor-score-card").hidden = true;
      eq("#editor-score-empty").hidden = false;
      eq("#editor-findings").innerHTML =
        '<p class="muted">Press <strong>Analyse draft</strong> to audit this text.</p>';
    }, 700);
  });

  document.addEventListener("mouseup", (event) => {
    if (eq("#page-editor") && !eq("#page-editor").classList.contains("active")) return;
    if (eq("#floating-toolbar").contains(event.target)) return;
    if (!surface.contains(event.target)) return;
    setTimeout(() => edShowToolbar(true), 0);
  });
  document.addEventListener("keyup", (event) => {
    if (event.key.startsWith("Arrow") || event.key === "Shift") {
      if (eq("#page-editor") && eq("#page-editor").classList.contains("active")) {
        setTimeout(() => edShowToolbar(true), 0);
      }
    }
  });
  document.addEventListener("mousedown", (event) => {
    if (!eq("#floating-toolbar").contains(event.target) && !surface.contains(event.target)) edHideToolbar();
  });

  surface.addEventListener("click", (event) => {
    const sentenceEl = event.target.closest(".sentence");
    if (sentenceEl && !event.target.closest("[data-syn]")) {
      ed.activeIndex = Number(sentenceEl.dataset.index);
      edShowToolbar(false);
      return;
    }
    const target = event.target.closest("[data-syn]");
    if (!target) { eq("#synonym-popover").hidden = true; return; }
    const synSentence = target.closest(".sentence");
    if (!synSentence) return;
    const index = Number(synSentence.dataset.index);
    const start = Number(target.dataset.syn);
    const entry = ed.synonyms.find(
      (item) => item.sentence === index && item.start === start
    );
    if (!entry) return;
    edShowSynonyms(entry, target);
  });

  eq("#synonym-popover").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-syn-word]");
    if (!button) return;
    edApplySynonym(button.dataset.synSentence, button.dataset.synStart, button.dataset.synEnd, button.dataset.synWord);
  });

  eq("#btn-editor-improve-sentence").addEventListener("click", () => {
    if (ed.activeIndex === null) { edToast("Click a sentence first."); return; }
    edAction("improve");
  });
  eq("#btn-editor-grammar").addEventListener("click", () => edFixGrammar());
  eq("#btn-editor-grammar-panel").addEventListener("click", async () => {
    const button = eq("#btn-editor-grammar-panel");
    button.disabled = true;
    try {
      edRenderGrammar(await edGrammar(false));
    } finally {
      button.disabled = false;
    }
  });
  eq("#btn-editor-retone").addEventListener("click", () => edRetone());
  eq("#floating-toolbar").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (button) edAction(button.dataset.action);
  });

  document.addEventListener("click", (event) => {
    const fixButton = event.target.closest("[data-fix-finding]");
    if (!fixButton) return;
    const minSeverity = fixButton.dataset.fixSeverity === "high" ? "high" : "medium";
    eq("#btn-editor-clear").click();
    edGlobalFix(minSeverity);
  });

  eq("#btn-editor-undo").addEventListener("click", edUndo);
  eq("#btn-editor-analyse").addEventListener("click", () => edAnalyse(false));
  eq("#btn-editor-improve-all").addEventListener("click", () => edGlobalFix("medium"));
  eq("#btn-editor-clear").addEventListener("click", () => {
    ed.phrases = [];
    ed.quotes = [];
    edRender();
  });
  eq("#btn-editor-plagiarism").addEventListener("click", edCheckPlagiarism);
  eq("#btn-editor-copy").addEventListener("click", async () => {
    await navigator.clipboard.writeText(edPlainText());
    edToast("Copied to clipboard.");
  });
  eq("#btn-editor-download").addEventListener("click", () => {
    const blob = new Blob([edPlainText()], { type: "text/plain;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "draft.txt";
    link.click();
    URL.revokeObjectURL(link.href);
  });
}

async function edGlobalFix(minSeverity) {
  const text = edPlainText().trim();
  if (!text) { edToast("Write something first."); return; }
  const button = eq("#btn-editor-improve-all");
  button.disabled = true;
  button.textContent = "Working…";
  ed.busy = true;
  try {
    const result = await edApi("/coach", {
      text, max_attempts: 4, min_severity: minSeverity, rewrite_level: "balanced",
    });
    const changed = result.final.text.trim() !== text;
    if (changed) edSnapshot();
    ed.sentences = [{ text: result.final.text, label: "human", score: 0 }];
    edRender();
    await edAnalyse(true);
    edLog(
      `Improved whole draft (${result.stop_reason})`,
      `${result.attempts.length} pass(es) · local score ${result.source.detector_score.toFixed(0)}% → ` +
      `${result.final.detector_score.toFixed(0)}% · high findings ` +
      `${result.source.readiness.high_count} → ${result.final.readiness.high_count}`
    );
  } catch (error) {
    edToast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Improve whole text";
    ed.busy = false;
    edUpdateUndoButton();
  }
}

document.addEventListener("DOMContentLoaded", edInit);
document.addEventListener("DOMContentLoaded", edUpdateUndoButton);
if (document.readyState !== "loading") edInit();



/* ------------- deep humanize (local LLM) ------------- */

/*
 * Optional second path. The deterministic engine rewrites everything; the
 * local model only touches the sentences that score as AI-like. The switch is
 * disabled until /deep/status reports a reachable model, and the sentence
 * selection is shown before anything is sent, so the writer always knows what
 * left the machine-code path and entered the model.
 */

async function edDeepStatus() {
  const box = eq("#editor-deep-note");
  const toggle = eq("#editor-deep");
  const button = eq("#btn-editor-deep");
  const wrap = eq("#deep-toggle-wrap");
  try {
    const data = await fetch(`${EditorAPI}/deep/status`).then((response) => response.json());
    ed.deepReady = Boolean(data.ready);
    toggle.disabled = !data.ready;
    toggle.checked = false;
    button.disabled = !data.ready;
    wrap.classList.toggle("ready", Boolean(data.ready));
    if (data.ready) {
      box.hidden = true;
      wrap.title = `Rewrites only sentences over ${data.sentence_threshold}% using ${data.backend} (${data.health.model || data.mode}), running locally`;
    } else {
      box.hidden = false;
      box.innerHTML = `<strong>Deep Humanize is off.</strong> ${edEscape((data.reasons || []).join(" "))} ` +
        "The deterministic modes above need no model.";
    }
    return data;
  } catch (error) {
    ed.deepReady = false;
    toggle.disabled = true;
    button.disabled = true;
    box.hidden = false;
    box.innerHTML = `<strong>Deep Humanize is off.</strong> ${edEscape(error.message)}`;
    return null;
  }
}

async function edDeepPlan(text) {
  return edApi("/deep/plan", { text });
}

async function edDeepRewrite() {
  const text = edPlainText().trim();
  if (!text) { edToast("Write something first."); return; }
  if (!ed.deepReady) { edToast("Deep Humanize is not available."); return; }
  const button = eq("#btn-editor-deep");
  const deepMode = eq("#editor-tone");
  // Deep rewrite follows the tone select when one is chosen, so "Academic +
  // Deep" is a real combination rather than two unrelated controls.
  const mode = deepMode && deepMode.value ? deepMode.value : "human_written";
  button.disabled = true;
  button.textContent = "Running model…";
  ed.busy = true;
  try {
    // Show the selection first so a long local run is not a black box.
    const plan = await edDeepPlan(text);
    ed.deepPlan = plan;
    const chosen = plan.selected.length;
    const aboveThreshold = plan.sentences.filter((row) => row.selected).length;
    if (!chosen) {
      edLog(
        "Deep Humanize: nothing to send",
        `no sentence was over ${plan.threshold}% (highest ${Math.max(0, ...plan.sentences.map((row) => row.score)).toFixed(0)}%)`
      );
      edToast("No sentence scored high enough for the local model.");
      return;
    }
    if (aboveThreshold > chosen) {
      edToast(`Sending the first ${chosen} of ${aboveThreshold} qualifying sentences.`);
    }
    const result = await edApi("/deep/rewrite", {
      text, mode, threshold: plan.threshold, max_sentences: plan.cap, seed: 42,
    });
    edSnapshot();
    ed.sentences = [{ text: result.text, label: "human", score: 0 }];
    edRender();
    await edAnalyse(true);
    edLog(
      `Deep Humanize: rewrote ${result.stats.accepted} of ${result.stats.requested} selected sentence(s)`,
      `${result.backend} · local score ${result.stats.score_before.toFixed(0)}% → ${result.stats.score_after.toFixed(0)}% · ` +
      `${result.stats.rejected} rewrite(s) rejected by the preservation checks`
    );
    const rejected = result.rewrites.filter((item) => !item.accepted);
    if (rejected.length) {
      edLog(
        "Rewrites rejected (engine version kept)",
        rejected.slice(0, 3).map((item) => `sentence ${item.index + 1}: ${item.reasons.join("; ")}`).join(" | ")
      );
    }
  } catch (error) {
    edToast(error.message);
  } finally {
    ed.busy = false;
    button.disabled = !ed.deepReady;
    button.textContent = "Deep rewrite";
    edUpdateUndoButton();
  }
}

function edBindDeep() {
  eq("#editor-deep").addEventListener("change", (event) => {
    const on = event.target.checked;
    eq("#btn-editor-deep").disabled = !on || !ed.deepReady;
    if (on) edToast("Deep Humanize armed: Deep rewrite sends only the sentences it lists.");
  });
  eq("#btn-editor-deep").addEventListener("click", edDeepRewrite);
}

function edInitDeep() {
  edBindDeep();
  edDeepStatus();
}

document.addEventListener("DOMContentLoaded", edInitDeep);
if (document.readyState !== "loading") edInitDeep();

/* ------------- synonyms, grammar, tone ------------- */

function edShowSynonyms(entry, anchor) {
  const popover = eq("#synonym-popover");
  const wrap = eq("#editor-surface").parentElement.getBoundingClientRect();
  const rect = anchor.getBoundingClientRect();
  popover.innerHTML = `
    <div class="syn-head">${edEscape(entry.word)} <span class="muted">${edEscape(entry.word ? "" : "")}</span></div>
    ${entry.alternatives.map((word) => `
      <button data-syn-word="${edEscape(word)}" data-syn-sentence="${entry.sentence}"
              data-syn-start="${entry.start}" data-syn-end="${entry.end}">${edEscape(word)}</button>`).join("")}
  `;
  popover.hidden = false;
  popover.style.left = `${Math.min(Math.max(rect.left - wrap.left, 10), wrap.width - 220)}px`;
  popover.style.top = `${rect.bottom - wrap.top + 6}px`;
}

async function edApplySynonym(sentenceIndex, start, end, word) {
  const index = Number(sentenceIndex);
  const sentence = ed.sentences[index];
  if (!sentence) return;
  const from = Number(start);
  const to = Number(end);
  const replacement = word;
  // "An important issue" -> "An key issue" is wrong: fix the article too.
  // Offsets are shifted by one character when "a" becomes "an" and vice versa,
  // so both edits are applied in a single splice from the article onwards.
  const before = sentence.text.slice(0, from);
  const rest = sentence.text.slice(to);
  const article = /(\b[Aa]n?)(\s+)$/.exec(before);
  if (article) {
    const wantsAn = /^[aeiou]/i.test(replacement) && !/^(uni|use|user|one|eu)/i.test(replacement);
    const expected = wantsAn ? "an" : "a";
    const actual = article[1].toLowerCase();
    if (actual !== expected) {
      const isCapital = article[1][0] === article[1][0].toUpperCase();
      const fixed = isCapital ? expected[0].toUpperCase() + expected.slice(1) : expected;
      const start = before.length - article[0].length;
      sentence.text = sentence.text.slice(0, start) + fixed + " " + replacement + rest;
      edRender();
      eq("#synonym-popover").hidden = true;
      await edAnalyse(true);
      edLog(`Replaced a word in sentence ${index + 1}`, `now "${replacement}" with the article corrected`);
      return;
    }
  }
  sentence.text = sentence.text.slice(0, from) + replacement + sentence.text.slice(to);
  edRender();
  eq("#synonym-popover").hidden = true;
  await edAnalyse(true);
  edLog(`Replaced a word in sentence ${index + 1}`, `now "${replacement}" — picked by you, not by the engine`);
}

async function edGrammar(quiet) {
  const text = edPlainText().trim();
  if (!text) return null;
  try {
    const result = await edApi("/grammar/check", { text });
    if (!quiet) eq("#editor-grammar").innerHTML = edGrammarHtml(result);
    return result;
  } catch (error) {
    if (!quiet) edToast(error.message);
    return null;
  }
}

function edGrammarHtml(result) {
  if (!result) return '<p class="muted">Nothing checked yet.</p>';
  if (!result.issues.length) {
    return `<p class="muted">No grammar defects found (${result.issue_count} issues).</p>`;
  }
  return `<div class="split-item"><div class="k">Defects</div><div class="v">${result.issue_count}</div></div>` +
    result.issues.map((issue) => `
      <div class="finding ${issue.severity === "error" ? "high" : "medium"}">
        <div class="finding-head"><span>${edEscape(issue.rule.replace(/_/g, " "))}</span>
          <span class="sev">${edEscape(issue.severity)}</span></div>
        <div class="action">${edEscape(issue.message)}</div>
      </div>`).join("");
}

function edRenderGrammar(result) {
  if (result) eq("#editor-grammar").innerHTML = edGrammarHtml(result);
}

async function edFixGrammar() {
  const text = edPlainText().trim();
  if (!text) { edToast("Write something first."); return; }
  const button = eq("#btn-editor-grammar");
  button.disabled = true;
  try {
    const result = await edApi("/grammar/fix", { text });
    edSnapshot();
    ed.sentences = [{ text: result.text, label: "human", score: 0 }];
    edRender();
    await edAnalyse(true);
    eq("#editor-grammar").innerHTML = edGrammarHtml(await edApi("/grammar/check", { text: result.text }));
    edLog(
      `Grammar repaired: ${result.before.issue_count} → ${result.after.issue_count} defects`,
      result.applied.map((item) => `${item.original || "(inserted)"} → ${item.replacement || "(removed)"}`).join("; ")
    );
    if (!result.applied.length) edToast("No unambiguous repairs to apply.");
  } catch (error) {
    edToast(error.message);
  } finally {
    button.disabled = false;
  }
}

async function edLoadTones() {
  const select = eq("#editor-tone");
  if (!select || select.dataset.loaded) return;
  try {
    const data = await fetch(`${EditorAPI}/tones`).then((response) => response.json());
    select.innerHTML = data.presets.map((preset) => `
      <option value="${edEscape(preset.key)}" title="${edEscape(preset.summary)}">${edEscape(preset.label)}</option>`).join("");
    select.dataset.loaded = "1";
  } catch (_) { /* the server is not up yet */ }
}

async function edRetone() {
  const text = edPlainText().trim();
  if (!text) { edToast("Write something first."); return; }
  const preset = eq("#editor-tone").value || "natural";
  const button = eq("#btn-editor-retone");
  button.disabled = true;
  button.textContent = "Rewriting…";
  try {
    const result = await edApi("/retone", { text, preset, max_attempts: 2 });
    edSnapshot();
    ed.sentences = [{ text: result.final.text, label: "human", score: 0 }];
    edRender();
    await edAnalyse(true);
    edLog(
      `Rewrote to ${result.preset.label} (${result.stop_reason})`,
      `local score ${result.source.detector_score.toFixed(0)}% → ${result.final.detector_score.toFixed(0)}% · ` +
      `grammar ${result.grammar.before} → ${result.grammar.after}`
    );
  } catch (error) {
    edToast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Rewrite to tone";
  }
}

document.addEventListener("DOMContentLoaded", edLoadTones);
if (document.readyState !== "loading") edLoadTones();
