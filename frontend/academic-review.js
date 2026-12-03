(() => {
  "use strict";
  const API = "/api/v1";
  const el = (tag, attrs = {}, text = "") => {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([key, value]) => {
      if (key === "className") node.className = value;
      else if (key === "html") node.innerHTML = value;
      else node.setAttribute(key, value);
    });
    if (text) node.textContent = text;
    return node;
  };
  const request = async (path, options = {}) => {
    const response = await fetch(API + path, options.body instanceof FormData ? options : {
      ...options, headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      body: options.body ? JSON.stringify(options.body) : undefined,
    });
    if (!response.ok) {
      let message = response.statusText;
      try { message = (await response.json()).detail || message; } catch (_) {}
      throw new Error(message);
    }
    return response.json();
  };
  const safe = (value) => String(value ?? "").replace(/[&<>"']/g, c => ({
    "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
  }[c]));

  function mount() {
    const nav = document.querySelector("#nav");
    const main = document.querySelector(".main");
    if (!nav || !main || document.querySelector("#page-academic-review")) return;
    const navButton = el("button", { "data-page":"academic-review", className:"nav-item" }, "Academic Document Scanner");
    nav.append(navButton);
    const page = el("section", { id:"page-academic-review", className:"page" });
    page.innerHTML = `
      <div class="panel">
        <div class="panel-head"><div><h2>Academic document scanner</h2><p class="hint">Scan complete research assignments, dissertations and reports. Processing remains local.</p></div><span class="badge">Academic review</span></div>
        <div class="quick-actions"><label class="btn">Upload TXT / DOCX / PDF<input id="academic-file" type="file" accept=".txt,.md,.docx,.pdf" hidden></label><button id="academic-load-editor" class="btn">Use Humaniser Editor text</button></div>
        <label for="academic-source">Research document</label>
        <textarea id="academic-source" class="editor tall" placeholder="Paste the complete assignment or upload a document…"></textarea>
        <div class="quick-actions"><button id="academic-scan" class="btn primary">Scan entire document</button><button id="academic-clear" class="btn">Clear</button><span id="academic-status" class="muted" aria-live="polite"></span></div>
      </div>
      <div id="academic-report" hidden>
        <div class="cards" id="academic-metrics"></div>
        <div class="grid two">
          <div class="panel"><h2>Document structure</h2><div id="academic-sections"></div></div>
          <div class="panel"><h2>Writing and evidence review</h2><p class="hint" id="academic-notice"></p><div id="academic-findings" class="findings"></div></div>
        </div>
        <div class="grid two">
          <div class="panel"><h2>Protected academic content</h2><div id="academic-protected"></div></div>
          <div class="panel"><h2>Preservation policy</h2><ul id="academic-policy" class="principles"></ul></div>
        </div>
        <div class="panel">
          <div class="panel-head"><div><h2>Original vs revised preservation check</h2><p class="hint">Paste a revised version to check detectable citations, numbers, quotations and acronyms before accepting it.</p></div><button id="academic-compare" class="btn primary">Compare preservation</button></div>
          <label for="academic-revised">Revised document</label><textarea id="academic-revised" class="editor tall" placeholder="Paste a revised version here…"></textarea>
          <div id="academic-preservation-result" class="checks"></div>
        </div>
      </div>`;
    main.append(page);

    const activate = () => {
      document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p === page));
      document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b === navButton));
      document.querySelector("#page-title").textContent = "Academic Document Scanner";
      document.querySelector("#page-subtitle").textContent = "Whole-document diagnostics, citation protection and research-meaning review";
    };
    navButton.addEventListener("click", activate);
    document.querySelectorAll("[data-go='academic-review']").forEach(b => b.addEventListener("click", activate));
    page.querySelector("#academic-load-editor").addEventListener("click", () => {
      const text = document.querySelector("#editor-surface")?.innerText || "";
      if (!text.trim()) return status("Write or paste text in Humaniser Editor first.");
      page.querySelector("#academic-source").value = text;
      status("Editor text copied into the academic scanner.");
    });
    page.querySelector("#academic-clear").addEventListener("click", () => {
      page.querySelector("#academic-source").value = "";
      page.querySelector("#academic-revised").value = "";
      page.querySelector("#academic-report").hidden = true;
      status("");
    });
    page.querySelector("#academic-file").addEventListener("change", async event => {
      const file = event.target.files?.[0];
      if (!file) return;
      const form = new FormData(); form.append("file", file);
      status("Extracting document locally…");
      try {
        const result = await request("/documents/upload", { method:"POST", body:form });
        page.querySelector("#academic-source").value = result.text || "";
        status(`Loaded ${result.filename || file.name}. Run the scan to review it.`);
      } catch (error) { status(error.message); }
      event.target.value = "";
    });
    page.querySelector("#academic-scan").addEventListener("click", async () => {
      const text = page.querySelector("#academic-source").value.trim();
      if (!text) return status("Paste text or upload a document first.");
      const button = page.querySelector("#academic-scan");
      button.disabled = true; status("Scanning paragraphs, sections, citations and evidence cues…");
      try {
        const report = await request("/tools/academic-scan", { method:"POST", body:{ text } });
        render(report); status("Scan complete. Review every finding before editing.");
      } catch (error) { status(error.message); }
      finally { button.disabled = false; }
    });
    page.querySelector("#academic-compare").addEventListener("click", async () => {
      const original = page.querySelector("#academic-source").value.trim();
      const revised = page.querySelector("#academic-revised").value.trim();
      if (!original || !revised) return status("Both original and revised documents are required.");
      const button = page.querySelector("#academic-compare"); button.disabled = true;
      try {
        const report = await request("/tools/preservation-check", { method:"POST", body:{ original, revised } });
        const target = page.querySelector("#academic-preservation-result");
        target.replaceChildren();
        const summary = el("p", { className:"hint" }, `Text similarity: ${Math.round(report.similarity_ratio*100)}%. ${report.notice}`);
        target.append(summary);
        report.checks.forEach(check => {
          const box = el("div", { className:"check-row " + (check.status === "passed" ? "pass" : "warn") });
          box.append(el("strong", {}, check.category.replaceAll("_"," ")));
          box.append(el("span", { className:"badge " + (check.status === "passed" ? "pass" : "review") }, check.status));
          box.append(el("p", {}, `Original: ${check.original_count} · Revised: ${check.revised_count}`));
          if (check.missing.length) box.append(el("p", {}, "Missing: " + check.missing.join("; ")));
          if (check.added.length) box.append(el("p", {}, "Added: " + check.added.join("; ")));
          target.append(box);
        });
      } catch (error) { status(error.message); }
      finally { button.disabled = false; }
    });

    function status(message) { page.querySelector("#academic-status").textContent = message; }
    function render(report) {
      page.querySelector("#academic-report").hidden = false;
      page.querySelector("#academic-notice").textContent = report.notice;
      const metricLabels = [
        ["word_count","Words"],["sentence_count","Sentences"],["paragraph_count","Paragraphs"],
        ["section_count","Sections"],["citation_count","Citations"],["quotation_count","Quotations"],
        ["numeric_value_count","Numbers / units"],["long_sentence_count","Long sentences"],
      ];
      page.querySelector("#academic-metrics").innerHTML = metricLabels.map(([key,label]) =>
        `<div class="card"><div class="label">${safe(label)}</div><div class="value">${safe(report.metrics[key] ?? 0)}</div></div>`).join("");
      page.querySelector("#academic-sections").innerHTML = report.sections.length
        ? `<table><thead><tr><th>Section</th><th>Words</th><th>Paragraphs</th></tr></thead><tbody>${report.sections.map(s => `<tr><td>${safe(s.heading)}</td><td>${s.word_count}</td><td>${s.paragraph_count}</td></tr>`).join("")}</tbody></table>`
        : '<p class="muted">No section structure was detected.</p>';
      page.querySelector("#academic-findings").innerHTML = report.findings.map(f =>
        `<div class="finding ${safe(f.severity)}"><div class="finding-head"><span>${safe(f.title)}</span><span class="sev">${safe(f.severity)}</span></div><div class="detail">${safe(f.message)}</div>${f.evidence.length ? `<ul>${f.evidence.map(e=>`<li>${safe(e)}</li>`).join("")}</ul>` : ""}<div class="action">${safe(f.action)}</div></div>`).join("");
      const p = report.protected_content;
      const blocks = [["Citations",p.citations],["Numbers and units",p.numbers_and_units],["Acronyms",p.acronyms],["Quoted text",p.quotations]];
      page.querySelector("#academic-protected").innerHTML = blocks.map(([label,items]) =>
        `<div class="check-row"><strong>${label} (${items.length})</strong><p>${items.length ? items.map(safe).join(" · ") : "None detected"}</p></div>`).join("");
      page.querySelector("#academic-policy").innerHTML = report.preservation_policy.map(item=>`<li>${safe(item)}</li>`).join("");
      page.querySelector("#academic-revised").value = page.querySelector("#academic-source").value;
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();