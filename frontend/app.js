"use strict";

const API = "/api/v1";
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
}[c]));

let appConfig = null;
let currentReport = null;
let currentDocument = null;

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 3200);
}

async function api(path, options = {}) {
  const config = { ...options, headers: { ...(options.headers || {}) } };
  if (config.body && !(config.body instanceof FormData)) {
    config.headers["Content-Type"] = "application/json";
    config.body = JSON.stringify(config.body);
  }
  const response = await fetch(API + path, config);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response.text();
}

const PAGE_TITLES = {
  dashboard: ["Dashboard", "Local writing, detection and quality assurance"],
  editor: ["Humaniser Editor", "Competitor-style editor: highlighted tells, score card and one-click fixes"],
  writing: ["AI Writing Studio", "Generate and transform text with configurable modes"],
  "writing-tools": ["Writing Tools", "Grammar, summaries, translation and continuation using local AI"],
  detector: ["AI Detector", "Independent linguistic analysis with uncertainty"],
  paraphrase: ["Paraphrasing", "Sentence and paragraph rewriting"],
  academic: ["Academic Writing", "Scholarly refinement with citation protection"],
  comparison: ["Comparison Studio", "Compare versions and check meaning preservation"],
  documents: ["Document Studio", "Upload, process and export documents"],
  history: ["History", "Previous writing and detection sessions"],
  settings: ["Settings", "Language, writing and privacy preferences"],
  models: ["Model Management", "Local engines, adapters and robustness evaluation"],
};

function showPage(page) {
  $$(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${page}`));
  $$(".nav-item").forEach((el) => el.classList.toggle("active", el.dataset.page === page));
  const [title, subtitle] = PAGE_TITLES[page] || ["HumaniseAI", ""];
  $("#page-title").textContent = title;
  $("#page-subtitle").textContent = subtitle;
  if (page === "dashboard") loadDashboard();
  if (page === "documents") loadDocuments();
  if (page === "history") loadHistory();
  if (page === "models") loadModels();
  if (page === "settings") loadStyles();
}

function writingPayload(text) {
  return {
    text,
    mode: $("#write-mode").value,
    custom_style: $("#custom-style").checked,
    custom_instructions: $("#custom-instructions").value,
    rewrite_level: $("#write-intensity").value,
    writing_level: $("#write-level").value,
    tone: $("#write-tone").value,
    language: $("#write-language").value,
    preserve_meaning: $("#preserve-meaning").checked,
    preserve_citations: $("#preserve-citations").checked,
    preserve_structure: $("#preserve-structure").checked,
    preserve_technical_terms: $("#preserve-terms").checked,
    use_local_llm: $("#use-local-llm").checked,
    llm_model: $("#local-llm-model").value.trim() || null,
    seed: Number($("#write-seed").value || 42),
  };
}

function renderQuality(target, quality) {
  if (!quality) { target.innerHTML = ""; return; }
  const summary = quality.summary || {};
  const statusClass = summary.status === "pass" ? "pass" : summary.status === "fail" ? "fail" : "review";
  target.innerHTML = `<div class="checks">` + quality.checks.map((check) => `
    <div class="check-row ${check.status === "pass" ? "pass" : check.severity === "error" ? "error" : "warn"}">
      <strong>${esc(check.check.replace(/_/g, " "))}</strong> — ${esc(check.message)}
      ${check.evidence && check.evidence.length ? `<div class="evidence">${check.evidence.map(esc).join("; ")}</div>` : ""}
    </div>`).join("") + `</div>`;
  return statusClass;
}

function renderChanges(changes) {
  if (!changes || !changes.length) return '<p class="muted">No changes applied.</p>';
  const rows = changes.map((change) => `<tr><td>${esc(change.transform)}</td><td>${esc(change.source)}</td><td>${esc(change.target || "—")}</td><td>${change.count}</td></tr>`).join("");
  return `<table><thead><tr><th>Transform</th><th>Source</th><th>Target</th><th>Count</th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function transform() {
  const text = $("#write-input").value;
  if (!text.trim()) return toast("Enter some text first.");
  $("#btn-transform").disabled = true;
  try {
    const result = await api("/write", { method: "POST", body: writingPayload(text) });
    $("#write-output").value = result.text;
    const status = result.quality.summary.status;
    $("#quality-status").className = `badge ${status === "pass" ? "pass" : status === "fail" ? "fail" : "review"}`;
    $("#quality-status").textContent = status.toUpperCase();
    const qualitySummary = `${result.quality.summary.warnings} warning(s), ${result.quality.summary.errors} error(s) · ${result.duration_ms} ms${result.cached ? " · cached" : ""}`;
    $("#quality-summary").textContent = result.warnings && result.warnings.length
      ? qualitySummary + " · " + result.warnings.join(" · ")
      : qualitySummary;
    renderQuality($("#quality-checks"), result.quality);
    $("#changes-table").innerHTML = renderChanges(result.changes);
  } catch (error) { toast(error.message); }
  finally { $("#btn-transform").disabled = false; }
}

async function runLocalTool(task) {
  const text = $("#tools-input").value.trim();
  if (!text) return toast("Enter text first.");
  const model = $("#local-llm-model")?.value.trim() || null;
  const routes = {
    grammar: ["/tools/grammar", { text, llm_model: model }],
    summarize: ["/tools/summarize", { text, length: $("#tools-summary-length").value, llm_model: model }],
    translate: ["/tools/translate", { text, target_language: $("#tools-target-language").value.trim(), llm_model: model }],
    continue: ["/tools/continue", { text, context: $("#tools-context").value, llm_model: model }],
  };
  if (task === "translate" && !routes.translate[1].target_language) {
    return toast("Enter the target language.");
  }
  const button = document.getElementById("btn-tool-" + task);
  if (button) button.disabled = true;
  $("#tools-status").textContent = "Running locally. This may take a few moments…";
  try {
    const [endpoint, body] = routes[task];
    const result = await api(endpoint, { method: "POST", body });
    $("#tools-output").value = result.text;
    $("#tools-status").textContent = result.task.toUpperCase() + " · " + result.model + " · " + result.review_note;
  } catch (error) {
    $("#tools-status").textContent = error.message;
    toast(error.message);
  } finally {
    if (button) button.disabled = false;
  }
}

async function detect() {
  const text = $("#detect-input").value;
  if (!text.trim()) return toast("Paste text to analyse.");
  $("#btn-detect").disabled = true;
  try {
    const report = await api("/detect", { method: "POST", body: { text } });
    currentReport = report;
    $("#detect-empty").hidden = true;
    $("#detect-result").hidden = false;
    $("#btn-report").disabled = false;
    $("#btn-report-pdf").disabled = false;
    const scoreClass = report.score >= 70 ? "ai" : report.score >= 45 ? "mixed" : "human";
    $("#detect-score").className = `score ${scoreClass}`;
    $("#detect-score").textContent = `${report.score.toFixed(0)}%`;
    $("#detect-category").textContent = report.category;
    $("#detect-confidence").textContent = `${report.uncertainty.confidence.toUpperCase()} CONFIDENCE`;
    const p = report.probabilities;
    const bars = [
      ["AI-generated", p.ai_generated, "#c0392b"],
      ["AI-assisted / paraphrased", p.ai_assisted_or_paraphrased, "#b9770e"],
      ["Likely human", p.likely_human, "#1e8449"],
    ];
    $("#detect-bars").innerHTML = bars.map(([label, value, colour]) => `
      <div class="bar-row"><span class="bar-label">${label}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${value}%;background:${colour}"></span></span>
      <span class="bar-value">${value.toFixed(1)}%</span></div>`).join("");
    $("#detect-analysis").innerHTML = report.analysis.map((item) => `
      <li>${esc(item.text)}${item.example ? `<blockquote>${esc(item.example)}</blockquote>` : ""}</li>`).join("");
    $("#detect-sentences").innerHTML = '<div class="legend"><span class="sentence ai">AI-like</span><span class="sentence mixed">Mixed</span><span class="sentence human">Human-like</span></div>' +
      report.sentences.map((s) => `<span class="sentence ${s.label}" title="Score ${s.score}">${esc(s.text)}</span>`).join(" ");
    $("#detect-disclaimer").textContent = `${report.disclaimer} Confidence interval: ${report.uncertainty.lower_bound}–${report.uncertainty.upper_bound}.`;
  } catch (error) { toast(error.message); }
  finally { $("#btn-detect").disabled = false; }
}

async function refineWriting() {
  const text = $("#paraphrase-input").value.trim();
  if (!text) return toast("Paste text to refine.");
  const button = $("#btn-paraphrase");
  button.disabled = true;
  $("#refine-status").textContent = "Refining with the local Ollama model…";
  try {
    const result = await api("/tools/refine", {
      method: "POST",
      body: {
        text,
        task: $("#refine-style").value,
        llm_model: $("#local-llm-model")?.value.trim() || null,
      },
    });
    $("#paraphrase-output").value = result.text;
    $("#refine-status").textContent = `${result.task.toUpperCase()} · ${result.model} · ${result.review_note}`;
  } catch (error) {
    $("#refine-status").textContent = error.message;
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

async function analyseRefinementSource() {
  const text = $("#paraphrase-input").value.trim();
  if (!text) return toast("Paste text to analyse.");
  const button = $("#btn-analyse-refine");
  button.disabled = true;
  $("#refine-detection-label").textContent = "Analysing…";
  try {
    const report = await api("/detect", { method: "POST", body: { text } });
    $("#refine-detection-label").textContent =
      `${report.score.toFixed(0)}% · ${report.category} · ${report.uncertainty.confidence} confidence`;
    $("#refine-detection-disclaimer").textContent =
      `${report.disclaimer} These are model estimates, not proof of authorship. A polished or formulaic style can occur in human writing too.`;
    const items = report.analysis || [];
    $("#refine-detection-findings").innerHTML = items.length
      ? items.map((item) => `<div class="finding"><strong>${esc(item.title || item.category || "Writing characteristic")}</strong><p>${esc(item.text || item.description || "")}</p>${item.example ? `<blockquote>${esc(item.example)}</blockquote>` : ""}</div>`).join("")
      : '<p class="muted">No specific pattern findings were returned for this passage.</p>';
  } catch (error) {
    $("#refine-detection-label").textContent = "Analysis unavailable";
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}


async function runFullStyleDiagnosis() {
  const text = $("#paraphrase-input").value.trim();
  if (!text) return toast("Paste text before running the diagnostic.");
  const button = $("#btn-full-diagnosis");
  button.disabled = true;
  $("#full-diagnostic-notice").textContent = "Analysing sentence structure, phrase patterns and stylometric features…";
  try {
    const report = await api("/tools/diagnose-style", {
      method: "POST",
      body: { text, llm_model: $("#local-llm-model")?.value.trim() || null },
    });
    $("#full-diagnostic-notice").textContent = report.notice;
    $("#full-diagnostic-checks").innerHTML = report.checks.map((item) => `
      <div class="check-row">
        <strong>${esc(item.name)}</strong> <span class="badge">${esc(item.severity)}</span>
        <p>${esc(item.explanation)}</p>
        ${item.evidence?.length ? `<ul>${item.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>` : ""}
      </div>`).join("");
    $("#full-diagnostic-phrases").innerHTML = report.flagged_phrases.length
      ? report.flagged_phrases.map((p) => `<span class="badge">${esc(p)}</span>`).join(" ")
      : "<p>No phrases from the current review list were found.</p>";
    $("#full-diagnostic-stats").innerHTML = Object.entries(report.stylometric_observations)
      .map(([key, value]) => `<div class="check-row"><strong>${esc(key.replaceAll("_", " "))}</strong><p>${esc(value)}</p></div>`).join("");
  } catch (error) {
    $("#full-diagnostic-notice").textContent = error.message;
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

async function generateAllRefinements() {
  const text = $("#paraphrase-input").value.trim();
  if (!text) return toast("Paste text before generating the five versions.");
  const button = $("#btn-refine-all");
  button.disabled = true;
  $("#multi-refine-status").textContent = "Generating five local versions. This may take several minutes on a local model…";
  $("#multi-refine-output").innerHTML = "";
  try {
    const result = await api("/tools/refine-all", {
      method: "POST",
      body: { text, llm_model: $("#local-llm-model")?.value.trim() || null },
    });
    const diagnostic = result.part_1_diagnostic;
    if (diagnostic) {
      $("#full-diagnostic-notice").textContent = diagnostic.notice;
      $("#full-diagnostic-checks").innerHTML = diagnostic.checks.map((item) => `
        <div class="check-row"><strong>${esc(item.name)}</strong> <span class="badge">${esc(item.severity)}</span>
          <p>${esc(item.explanation)}</p>
          ${item.evidence?.length ? `<ul>${item.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>` : ""}
        </div>`).join("");
      $("#full-diagnostic-phrases").innerHTML = diagnostic.flagged_phrases.length
        ? diagnostic.flagged_phrases.map((p) => `<span class="badge">${esc(p)}</span>`).join(" ")
        : "<p>No phrases from the current review list were found.</p>";
      $("#full-diagnostic-stats").innerHTML = Object.entries(diagnostic.stylometric_observations)
        .map(([key, value]) => `<div class="check-row"><strong>${esc(key.replaceAll("_", " "))}</strong><p>${esc(value)}</p></div>`).join("");
    }
    const labels = {
      academic: "Mode 1 — Academic (Journal-Ready)",
      formal: "Mode 2 — Formal (Institutional / Policy)",
      natural_scholarly: "Mode 3 — Natural Scholarly (PhD Voice)",
      concise: "Mode 4 — Concise Academic",
      expanded_analytical: "Mode 5 — Expanded Analytical",
    };
    const summary = result.part_3_stylometric_summary || {};
    const summaryHtml = `<div class="panel"><h3>Part 3 — Stylometric improvement summary</h3>
      <p class="hint">${esc(result.review_note)}</p>
      ${Object.entries(summary).map(([mode, measures]) => `
        <h4>${esc(labels[mode] || mode)}</h4>
        <div class="checks">${Object.entries(measures).map(([metric, values]) => `
          <div class="check-row"><strong>${esc(metric.replaceAll("_", " "))}</strong>
            <p>Before: ${esc(values.before)} · After: ${esc(values.after)}</p></div>`).join("")}</div>`).join("")}
      </div>`;
    const versionsHtml = Object.entries(result.versions).map(([key, value]) => `
      <div class="panel">
        <div class="panel-head"><h3>${esc(labels[key] || key)}</h3>
          <button class="btn small" data-copy-refinement="${esc(key)}">Copy</button></div>
        <textarea id="refinement-${esc(key)}" class="editor tall" readonly>${esc(value)}</textarea>
      </div>`).join("");
    $("#multi-refine-output").innerHTML = summaryHtml + versionsHtml;
    $("#multi-refine-status").textContent = "Part 1 — Diagnostic report completed. Part 2 — Five rewrite modes completed. Model: " + result.model;
  } catch (error) {
    $("#multi-refine-status").textContent = error.message;
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

async function simpleWrite(endpoint, inputId, outputId, qualityId) {
  const text = $(inputId).value;
  if (!text.trim()) return toast("Enter some text first.");
  try {
    const result = await api(endpoint, { method: "POST", body: { text } });
    $(outputId).value = result.text;
    if (qualityId) renderQuality($(qualityId), result.quality);
  } catch (error) { toast(error.message); }
}

async function compare() {
  const original = $("#compare-original").value;
  const revised = $("#compare-revised").value;
  if (!original.trim() || !revised.trim()) return toast("Provide both versions.");
  try {
    const result = await api("/compare", { method: "POST", body: { original, revised } });
    const s = result.similarity;
    $("#compare-result").innerHTML = `
      <div class="metric-grid">
        <div class="metric"><div class="k">Content cosine</div><div class="v">${s.content_cosine}</div></div>
        <div class="metric"><div class="k">Content Jaccard</div><div class="v">${s.content_jaccard}</div></div>
        <div class="metric"><div class="k">Length ratio</div><div class="v">${s.length_ratio}</div></div>
        <div class="metric"><div class="k">Changed segments</div><div class="v">${result.summary.changed_segments}</div></div>
      </div>
      <div class="diff">${result.diff_html}</div>
      <h3>Quality checks</h3><div id="compare-quality"></div>`;
    renderQuality($("#compare-quality"), result.quality);
  } catch (error) { toast(error.message); }
}

async function loadDashboard() {
  try {
    const data = await api("/dashboard");
    const labels = {
      writing_sessions: ["Writing sessions", "Transformations completed"],
      detection_sessions: ["Detection reports", "Analyses completed"],
      documents: ["Documents", "Stored locally"],
      comparisons: ["Comparisons", "Version checks"],
    };
    $("#dashboard-cards").innerHTML = Object.entries(labels).map(([key, [label, sub]]) => `
      <div class="card"><div class="label">${label}</div><div class="value">${data.counts[key] ?? 0}</div><div class="sub">${sub}</div></div>`).join("");
    const items = [];
    (data.recent.writing || []).forEach((row) => items.push({ time: row.created_at, text: `Writing · ${row.mode}: ${esc(row.original_excerpt)}` }));
    (data.recent.detection || []).forEach((row) => items.push({ time: row.created_at, text: `Detection · ${row.score}% ${esc(row.category)}` }));
    (data.recent.documents || []).forEach((row) => items.push({ time: row.created_at, text: `Document · ${esc(row.filename)}` }));
    items.sort((a, b) => b.time.localeCompare(a.time));
    $("#recent-activity").innerHTML = items.length
      ? items.slice(0, 8).map((item) => `<div class="activity-item"><div class="time">${esc(new Date(item.time).toLocaleString())}</div>${item.text}</div>`).join("")
      : '<p class="muted">No activity yet.</p>';
  } catch (error) { toast(error.message); }
}

async function loadDocuments() {
  try {
    const data = await api("/documents");
    if (!data.documents.length) {
      $("#documents-table").innerHTML = '<p class="muted">No documents uploaded.</p>';
      return;
    }
    $("#documents-table").innerHTML = `<table><thead><tr><th>Filename</th><th>Format</th><th>Size</th><th>Uploaded</th><th>Actions</th></tr></thead><tbody>${
      data.documents.map((doc) => `<tr><td>${esc(doc.filename)}</td><td>${esc(doc.format)}</td><td>${(doc.size / 1024).toFixed(1)} KB</td><td>${esc(new Date(doc.created_at).toLocaleString())}</td>
        <td class="table-actions"><button class="btn small" data-view="${doc.id}">View</button>
        <button class="btn small" data-delete-doc="${doc.id}">Delete</button></td></tr>`).join("")}</tbody></table>`;
  } catch (error) { toast(error.message); }
}

async function viewDocument(id) {
  try {
    const doc = await api(`/documents/${id}`);
    currentDocument = doc;
    $("#document-viewer").hidden = false;
    $("#document-title").textContent = doc.filename;
    $("#document-text").value = doc.text;
    $("#document-sections").textContent = `${doc.word_count} words · ${doc.sections.length} section(s)`;
  } catch (error) { toast(error.message); }
}

async function loadHistory() {
  const kind = $("#history-kind").value;
  try {
    const data = await api(`/history?kind=${kind}&limit=50`);
    const sections = [];
    if (data.writing) sections.push(["Writing", data.writing, (row) => `<td>${esc(row.mode)}</td><td>${esc(row.original_excerpt)}</td><td>${esc(new Date(row.created_at).toLocaleString())}</td><td><button class="btn small" data-delete-history="writing:${row.id}">Delete</button></td>`]);
    if (data.detection) sections.push(["Detection", data.detection, (row) => `<td>${row.score}% ${esc(row.category)}</td><td>${esc(row.text_excerpt)}</td><td>${esc(new Date(row.created_at).toLocaleString())}</td><td><button class="btn small" data-open-report="${row.report_id}">Report</button> <button class="btn small" data-delete-history="detection:${row.id}">Delete</button></td>`]);
    if (data.comparison) sections.push(["Comparison", data.comparison, (row) => `<td>${esc(row.original_excerpt)}</td><td>${esc(row.revised_excerpt)}</td><td>${esc(new Date(row.created_at).toLocaleString())}</td><td><button class="btn small" data-delete-history="comparison:${row.id}">Delete</button></td>`]);
    if (data.documents) sections.push(["Documents", data.documents, (row) => `<td>${esc(row.filename)}</td><td>${esc(row.format)}</td><td>${esc(new Date(row.created_at).toLocaleString())}</td><td><button class="btn small" data-delete-history="documents:${row.id}">Delete</button></td>`]);
    $("#history-table").innerHTML = sections.map(([title, rows, render]) => `
      <h3>${title}</h3>${rows.length ? `<table><tbody>${rows.map((row) => `<tr>${render(row)}</tr>`).join("")}</tbody></table>` : '<p class="muted">None.</p>'}`).join("");
  } catch (error) { toast(error.message); }
}

async function loadModels() {
  try {
    const status = await api("/models/status");
    const local = status.local_llm || {};
    const modelInput = $("#local-llm-model");
    if (modelInput && !modelInput.value && local.default_model) modelInput.value = local.default_model;
    const localPanel = document.createElement("div");
    localPanel.className = "model-card";
    localPanel.innerHTML = `<h3>Ollama local model</h3>
      <dl>
        <dt>Availability</dt><dd>${local.available ? "Available" : "Not running"}</dd>
        <dt>Host</dt><dd>${esc(local.host || "127.0.0.1")}</dd>
        <dt>Default model</dt><dd>${esc(local.default_model || "Not configured")}</dd>
        <dt>Installed models</dt><dd>${esc((local.models || []).join(", ") || "No models detected")}</dd>
        <dt>Privacy</dt><dd>Loopback only; no hosted inference</dd>
      </dl>`;
    const card = (title, entries) => `<div class="model-card"><h3>${esc(title)}</h3><dl>${Object.entries(entries).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</dd>`).join("")}</dl></div>`;
    $("#models-status").innerHTML = card("Writing engine", status.writing_engine) + card("Detection engine", status.detection_engine) + card("Storage paths", status.paths);
    $("#models-status").prepend(localPanel);
  } catch (error) { toast(error.message); }
}

async function loadStyles() {
  try {
    const data = await api("/styles");
    $("#styles-list").innerHTML = data.styles.length
      ? data.styles.map((style) => `<div class="activity-item"><strong>${esc(style.name)}</strong> <button class="btn small" data-delete-style="${style.id}">Delete</button><div class="muted">${esc(JSON.stringify(style.config))}</div></div>`).join("")
      : '<p class="muted">No custom styles saved.</p>';
  } catch (error) { toast(error.message); }
}

function applyDefaults() {
  try {
    const defaults = JSON.parse(localStorage.getItem("humaniseai.defaults") || "null");
    if (!defaults) return;
    if (defaults.mode) $("#write-mode").value = defaults.mode;
    if (defaults.language) $("#write-language").value = defaults.language;
    if (defaults.rewrite_level) $("#write-intensity").value = defaults.rewrite_level;
  } catch (_) { /* ignore */ }
}

async function init() {
  try {
    const health = await api("/health");
    $("#api-status").textContent = `${health.app} ${health.version} · online`;
    $("#api-status").classList.add("ok");
  } catch (_) {
    $("#api-status").textContent = "API offline";
    $("#api-status").classList.add("error");
  }
  try {
    appConfig = await api("/config");
    const modeOptions = appConfig.modes.map((mode) => `<option value="${mode.id}">${esc(mode.name)}</option>`).join("");
    $("#write-mode").innerHTML = modeOptions;
    $("#settings-mode").innerHTML = modeOptions;
    applyDefaults();
  } catch (_) { /* config loads when API is ready */ }
  loadDashboard();
}

document.addEventListener("click", async (event) => {
  const copyRefinement = event.target.closest("[data-copy-refinement]");
  if (copyRefinement) {
    const key = copyRefinement.dataset.copyRefinement;
    const field = $(`#refinement-${CSS.escape(key)}`);
    if (field) {
      await navigator.clipboard.writeText(field.value);
      toast("Refinement copied.");
    }
    return;
  }

  const target = event.target.closest("button, [data-go]");
  if (!target) return;
  if (target.dataset.page) showPage(target.dataset.page);
  if (target.dataset.go) showPage(target.dataset.go);
  if (target.dataset.copy) {
    await navigator.clipboard.writeText($(target.dataset.copy).value);
    toast("Copied to clipboard.");
  }
  if (target.dataset.view) viewDocument(target.dataset.view);
  if (target.dataset.deleteDoc) {
    if (confirm("Delete this document?")) {
      await api(`/documents/${target.dataset.deleteDoc}`, { method: "DELETE" });
      loadDocuments();
      $("#document-viewer").hidden = true;
    }
  }
  if (target.dataset.export && currentDocument) {
    window.open(`${API}/documents/${currentDocument.id}/export?format=${target.dataset.export}`, "_blank");
  }
  if (target.dataset.deleteHistory) {
    const [kind, id] = target.dataset.deleteHistory.split(":");
    await api(`/history/${kind}/${id}`, { method: "DELETE" });
    loadHistory();
  }
  if (target.dataset.openReport) window.open(`${API}/detect/report/${target.dataset.openReport}/html`, "_blank");
  if (target.dataset.deleteStyle) {
    await api(`/styles/${target.dataset.deleteStyle}`, { method: "DELETE" });
    loadStyles();
  }
});

$("#btn-transform").addEventListener("click", transform);
$("#btn-tool-grammar").addEventListener("click", () => runLocalTool("grammar"));
$("#btn-tool-summary").addEventListener("click", () => runLocalTool("summarize"));
$("#btn-tool-translate").addEventListener("click", () => runLocalTool("translate"));
$("#btn-tool-continue").addEventListener("click", () => runLocalTool("continue"));
$("#btn-tools-copy").addEventListener("click", async () => {
  const value = $("#tools-output").value;
  if (!value) return toast("There is no result to copy.");
  await navigator.clipboard.writeText(value);
  toast("Copied to clipboard.");
});
$("#btn-detect").addEventListener("click", detect);
$("#btn-compare").addEventListener("click", compare);
$("#btn-paraphrase").addEventListener("click", refineWriting);
$("#btn-analyse-refine").addEventListener("click", analyseRefinementSource);
$("#btn-full-diagnosis").addEventListener("click", runFullStyleDiagnosis);
$("#btn-refine-all").addEventListener("click", generateAllRefinements);
$("#btn-academic").addEventListener("click", () => simpleWrite("/academic", "#academic-input", "#academic-output", "#academic-quality"));
$("#btn-copy").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("#write-output").value);
  toast("Copied to clipboard.");
});
$("#btn-download").addEventListener("click", () => {
  const blob = new Blob([ $("#write-output").value ], { type: "text/plain" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "humaniseai-revised.txt";
  link.click();
  URL.revokeObjectURL(link.href);
});
$("#btn-report").addEventListener("click", () => {
  if (currentReport) window.open(`${API}/detect/report/${currentReport.report_id}/html`, "_blank");
});
$("#btn-report-pdf").addEventListener("click", () => {
  if (currentReport) window.open(`${API}/detect/report/${currentReport.report_id}/pdf`, "_blank");
});
$("#btn-compare-modes").addEventListener("click", async () => {
  const text = $("#write-input").value;
  if (!text.trim()) return toast("Enter some text first.");
  $("#btn-compare-modes").disabled = true;
  try {
    const result = await api("/evaluate/writing", { method: "POST", body: { text } });
    $("#mode-comparison").innerHTML = `<h3>Mode comparison</h3>
      <table><thead><tr><th>Mode</th><th>Words</th><th>Avg sentence</th><th>Readability</th><th>AI phrases</th><th>Warnings</th></tr></thead><tbody>${
        result.modes.map((mode) => `<tr><td>${esc(mode.mode)}</td><td>${mode.metrics.word_count}</td><td>${mode.metrics.avg_sentence_length}</td><td>${mode.metrics.flesch_reading_ease}</td><td>${mode.metrics.ai_phrase_density}</td><td>${mode.quality.warnings}</td></tr>`).join("")}</tbody></table>
      <p class="hint">${esc(result.note)}</p>`;
  } catch (error) { toast(error.message); }
  finally { $("#btn-compare-modes").disabled = false; }
});
$("#btn-sample").addEventListener("click", () => {
  $("#detect-input").value = "It is important to note that the framework plays a crucial role in the evolving landscape of data-driven decision making. Furthermore, the implementation demonstrates a comprehensive approach to leakage-safe preprocessing, class-sensitive evaluation and runtime input validation. Moreover, the results indicate that the proposed methodology is highly effective across a wide range of scenarios. In conclusion, this study underscores the significance of robust and reproducible machine learning systems.";
});
$("#write-input").addEventListener("input", () => {
  $("#input-count").textContent = `${$("#write-input").value.split(/\s+/).filter(Boolean).length} words`;
});
$("#document-file").addEventListener("change", async (event) => {
  const files = [...event.target.files];
  if (!files.length) return;
  const form = new FormData();
  const useOcr = $("#document-ocr").checked;
  try {
    if (files.length > 1) {
      files.forEach((file) => form.append("files", file));
      form.append("operation", "extract");
      form.append("ocr", useOcr ? "true" : "false");
      const result = await api("/documents/batch", { method: "POST", body: form });
      const failed = result.results.filter((item) => item.status === "error").length;
      toast(`Batch processed ${result.results.length} file(s); ${failed} failed.`);
    } else {
      form.append("file", files[0]);
      form.append("ocr", useOcr ? "true" : "false");
      await api("/documents/upload", { method: "POST", body: form });
      toast("Document uploaded.");
    }
    loadDocuments();
  } catch (error) { toast(error.message); }
  event.target.value = "";
});
$("#btn-doc-rewrite").addEventListener("click", async () => {
  if (!currentDocument) return;
  try {
    const result = await api(`/documents/${currentDocument.id}/rewrite`, {
      method: "POST",
      body: { mode: $("#write-mode").value || "human_written" },
    });
    $("#document-text").value = result.text;
    toast(`Rewrote ${result.sections_processed} section(s).`);
  } catch (error) { toast(error.message); }
});
$("#history-kind").addEventListener("change", loadHistory);
$("#btn-refresh-models").addEventListener("click", loadModels);
$("#btn-save-settings").addEventListener("click", () => {
  const defaults = {
    mode: $("#settings-mode").value,
    language: $("#settings-language").value,
    rewrite_level: $("#settings-intensity").value,
  };
  localStorage.setItem("humaniseai.defaults", JSON.stringify(defaults));
  applyDefaults();
  $("#settings-saved").textContent = " Saved.";
});
$("#btn-save-style").addEventListener("click", async () => {
  const name = $("#style-name").value.trim();
  if (!name) return toast("Name the style first.");
  const config = writingPayload("");
  delete config.text;
  try {
    await api("/styles", { method: "POST", body: { name, config } });
    $("#style-name").value = "";
    loadStyles();
    toast("Style saved.");
  } catch (error) { toast(error.message); }
});
$("#btn-robustness").addEventListener("click", async () => {
  const text = $("#robustness-input").value;
  if (!text.trim()) return toast("Paste text for robustness evaluation.");
  $("#btn-robustness").disabled = true;
  try {
    const report = await api("/robustness/evaluate", { method: "POST", body: { text } });
    $("#robustness-result").innerHTML = `<div class="metric-grid">
      <div class="metric"><div class="k">Baseline</div><div class="v">${report.baseline_score}</div></div>
      <div class="metric"><div class="k">Mean drop</div><div class="v">${report.mean_score_drop}</div></div>
      <div class="metric"><div class="k">Max drop</div><div class="v">${report.max_score_drop}</div></div>
      <div class="metric"><div class="k">Attacks</div><div class="v">${report.attacks.length}</div></div></div>
      <table><thead><tr><th>Attack</th><th>Rate</th><th>Baseline</th><th>Attacked</th><th>Drop</th></tr></thead><tbody>${
        report.attacks.map((a) => `<tr><td>${esc(a.attack)}</td><td>${a.rate}</td><td>${a.baseline_score}</td><td>${a.attacked_score}</td><td>${a.score_drop}</td></tr>`).join("")}</tbody></table>
      <p class="hint">${esc(report.note)}</p>`;
  } catch (error) { toast(error.message); }
  finally { $("#btn-robustness").disabled = false; }
});

init();