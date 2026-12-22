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
  activeIndex: null,
  report: null,
  busy: false,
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
  const marks = [];
  ed.phrases.filter((p) => p.sentence === index).forEach((p) => marks.push({ ...p, cls: "tell" }));
  ed.quotes.filter((q) => q.sentence === index).forEach((q) => marks.push({ ...q, cls: "quoted" }));
  marks.sort((a, b) => a.start - b.start);

  let html = "";
  let cursor = 0;
  marks.forEach((mark) => {
    const start = Math.max(mark.start, cursor);
    if (start >= mark.end || mark.end > sentence.length) return;
    html += edEscape(sentence.slice(cursor, start));
    html += `<mark class="${mark.cls}">${edEscape(sentence.slice(start, mark.end))}</mark>`;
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
    edRender();
    edRenderScore(report);
    edRenderFindings(report.readiness);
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

function edShowToolbar() {
  const selection = window.getSelection();
  if (!selection || !selection.rangeCount || selection.isCollapsed) {
    edHideToolbar();
    return;
  }
  const surface = eq("#editor-surface");
  if (!surface.contains(selection.anchorNode)) return;
  const anchor = selection.anchorNode.nodeType === 1
    ? selection.anchorNode
    : selection.anchorNode.parentElement;
  const sentenceEl = anchor.closest(".sentence");
  if (!sentenceEl) { edHideToolbar(); return; }

  document.querySelectorAll(".doc-surface .sentence.active")
    .forEach((el) => el.classList.remove("active"));
  sentenceEl.classList.add("active");
  ed.activeIndex = Number(sentenceEl.dataset.index);

  const toolbar = eq("#floating-toolbar");
  const wrap = surface.parentElement.getBoundingClientRect();
  const rect = selection.getRangeAt(0).getBoundingClientRect();
  toolbar.hidden = false;
  const left = Math.min(Math.max(rect.left - wrap.left + rect.width / 2, 130), wrap.width - 130);
  toolbar.style.left = `${left}px`;
  toolbar.style.top = `${Math.max(rect.top - wrap.top - 8, 34)}px`;
}

async function edReplaceSentence(index, text, label) {
  if (!text || !text.trim()) return;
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
    edHideToolbar();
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
    setTimeout(edShowToolbar, 0);
  });
  document.addEventListener("keyup", (event) => {
    if (event.key.startsWith("Arrow") || event.key === "Shift") {
      if (eq("#page-editor") && eq("#page-editor").classList.contains("active")) setTimeout(edShowToolbar, 0);
    }
  });
  document.addEventListener("mousedown", (event) => {
    if (!eq("#floating-toolbar").contains(event.target) && !surface.contains(event.target)) edHideToolbar();
  });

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
  try {
    const result = await edApi("/coach", {
      text, max_attempts: 4, min_severity: minSeverity, rewrite_level: "balanced",
    });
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
  }
}

document.addEventListener("DOMContentLoaded", edInit);
if (document.readyState !== "loading") edInit();
