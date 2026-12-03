(() => {
  "use strict";
  const API = "/api/v1";
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({
    "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
  }[c]));
  const request = async (path, body) => {
    const response = await fetch(API + path, {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
    });
    if (!response.ok) {
      let message=response.statusText;
      try { message=(await response.json()).detail || message; } catch (_) {}
      throw new Error(message);
    }
    return response.json();
  };

  function mount() {
    const page=document.querySelector("#page-academic-review");
    if (!page || page.querySelector("#pattern-review-panel")) return false;
    const panel=document.createElement("section");
    panel.id="pattern-review-panel";
    panel.className="panel pattern-review";
    panel.innerHTML=`
      <div class="panel-head"><div><h2>Sentence-level writing review</h2>
        <p class="hint">Highlight generic, repetitive or dense wording and refine individual sentences without rewriting the whole document.</p></div>
        <span class="badge">Editorial review</span></div>
      <div class="quick-actions">
        <button id="pattern-scan" class="btn primary">Scan and highlight passages</button>
        <span id="pattern-status" class="muted" aria-live="polite"></span>
      </div>
      <p class="hint" id="pattern-notice">Run the scan to highlight passages that may benefit from more precise, evidence-specific wording.</p>
      <div class="pattern-layout">
        <div><h3>Document highlights</h3><div id="pattern-highlight" class="pattern-highlight">Your scanned document will appear here.</div></div>
        <div><h3>Flagged passages <span id="pattern-count" class="badge">0</span></h3><div id="pattern-items" class="pattern-items"><p class="muted">No scan has been run.</p></div></div>
      </div>
      <div id="pattern-preview" class="pattern-preview" hidden>
        <h3>Review proposed refinement</h3>
        <div class="grid two">
          <div><label>Original passage</label><div id="pattern-original" class="pattern-quote"></div></div>
          <div><label>Suggested revision</label><div id="pattern-revised" class="pattern-quote"></div></div>
        </div>
        <p class="hint" id="pattern-review-note"></p>
        <div class="quick-actions"><button id="pattern-apply" class="btn primary">Apply to document</button><button id="pattern-discard" class="btn">Discard suggestion</button></div>
      </div>`;
    const report=page.querySelector("#academic-report");
    (report || page).append(panel);
    let items=[];
    let selected=null;
    let proposed=null;
    const source=page.querySelector("#academic-source");
    const status=message=>panel.querySelector("#pattern-status").textContent=message;
    const scan=async()=>{
      const text=source.value;
      if (!text.trim()) { status("Paste or upload a document first."); return; }
      const button=panel.querySelector("#pattern-scan");
      button.disabled=true; status("Reviewing sentence patterns…");
      try {
        const result=await request("/tools/scan-writing-patterns",{text});
        items=result.items || [];
        selected=null; proposed=null;
        panel.querySelector("#pattern-preview").hidden=true;
        panel.querySelector("#pattern-count").textContent=String(result.flagged_count);
        panel.querySelector("#pattern-notice").textContent=result.notice;
        renderHighlights(text);
        renderItems();
        status(`Review complete: ${items.length} passage(s) to consider.`);
      } catch(error) { status(error.message); }
      finally { button.disabled=false; }
    };
    const renderHighlights=text=>{
      const target=panel.querySelector("#pattern-highlight");
      const marks=items.map((item,index)=>({start:item.start,end:item.end,index}))
        .sort((a,b)=>a.start-b.start);
      let html="",cursor=0;
      marks.forEach(mark=>{
        if(mark.start<cursor || mark.end>text.length) return;
        html+=esc(text.slice(cursor,mark.start));
        html+=`<mark class="pattern-mark" data-pattern-index="${mark.index}">${esc(text.slice(mark.start,mark.end))}</mark>`;
        cursor=mark.end;
      });
      html+=esc(text.slice(cursor));
      target.innerHTML=html.replace(/\n/g,"<br>");
    };
    const renderItems=()=>{
      const target=panel.querySelector("#pattern-items");
      if(!items.length){target.innerHTML='<p class="muted">No passages were flagged by these review rules. This does not certify the document as error-free.</p>';return;}
      target.innerHTML=items.map((item,index)=>`
        <article class="pattern-item" data-pattern-card="${index}">
          <div class="pattern-item-head"><strong>Passage ${index+1}</strong><span class="badge ${item.severity==="high"?"review":""}">${esc(item.severity==="high"?"Review closely":"Review")}</span></div>
          <p>${esc(item.text)}</p>
          <div class="pattern-reasons">${item.reasons.map(reason=>`<span class="pattern-reason">${esc(reason)}</span>`).join("")}</div>
          <p class="hint">${esc(item.action)}</p>
          <button class="btn small primary" data-pattern-rewrite="${index}">Rewrite this passage</button>
        </article>`).join("");
    };
    panel.querySelector("#pattern-scan").addEventListener("click",scan);
    panel.querySelector("#pattern-items").addEventListener("click",async event=>{
      const button=event.target.closest("[data-pattern-rewrite]");
      if(!button)return;
      const index=Number(button.dataset.patternRewrite);
      const item=items[index];
      if(!item)return;
      selected={...item,index,sourceSnapshot:source.value};
      button.disabled=true; status("Generating a local, meaning-preserving editorial suggestion…");
      try {
        const result=await request("/tools/refine",{text:item.text,task:"natural"});
        proposed=result.text;
        panel.querySelector("#pattern-original").textContent=item.text;
        panel.querySelector("#pattern-revised").textContent=proposed;
        panel.querySelector("#pattern-review-note").textContent=result.review_note || "Check the revision against your evidence and intended meaning before applying it.";
        panel.querySelector("#pattern-preview").hidden=false;
        status("Suggestion ready. Review it before applying.");
      } catch(error) { status(error.message); }
      finally { button.disabled=false; }
    });
    panel.querySelector("#pattern-apply").addEventListener("click",async()=>{
      if(!selected || !proposed)return;
      if(source.value!==selected.sourceSnapshot){status("The document changed after this suggestion was generated. Scan again before applying.");return;}
      const current=source.value;
      source.value=current.slice(0,selected.start)+proposed+current.slice(selected.end);
      panel.querySelector("#pattern-preview").hidden=true;
      status("Revision applied to the document. Re-scanning to refresh highlights…");
      await scan();
    });
    panel.querySelector("#pattern-discard").addEventListener("click",()=>{
      selected=null; proposed=null; panel.querySelector("#pattern-preview").hidden=true; status("Suggestion discarded; original document unchanged.");
    });
    panel.querySelector("#pattern-highlight").addEventListener("click",event=>{
      const mark=event.target.closest("[data-pattern-index]");
      if(!mark)return;
      const card=panel.querySelector(`[data-pattern-card="${mark.dataset.patternIndex}"]`);
      card?.scrollIntoView({behavior:"smooth",block:"center"});
      card?.classList.add("selected");
    });
    return true;
  }

  function start(){
    if(mount())return;
    const observer=new MutationObserver(()=>{
      if(mount())observer.disconnect();
    });
    observer.observe(document.body,{childList:true,subtree:true});
  }
  if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",start);
  else start();
})();