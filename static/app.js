"use strict";
const $$ = (selector, root = document) => root.querySelector(selector);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const paths = {
  overview:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  candidates:'<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5m-18 4 9 5 9-5"/>',
  history:'<path d="M3 11a9 9 0 1 1 2.7 7.1M3 4v7h7"/><path d="M12 7v5l3 2"/>',
  notes:'<path d="M21 11a8 8 0 0 1-8 8H9l-5 3 1-6a8 8 0 0 1 7-13h1a8 8 0 0 1 8 8Z"/><path d="M8 10h8m-8 4h5"/>',
  method:'<path d="M12 5c-3-2-6-2-9-1v14c3-1 6-1 9 1 3-2 6-2 9-1V4c-3-1-6-1-9 1Z"/><path d="M12 5v14"/>',
  geometry:'<path d="m12 2.5 8.5 5V17l-8.5 5-8.5-5V7.5Z"/><path d="m3.5 7.5 8.5 5 8.5-5m-8.5 5V22m0-19.5-4.5 12 13 2.5"/>',
  proposal:'<path d="M4 17c3 0 3-10 6-10s3 10 6 10 3-7 5-7"/><circle cx="10" cy="7" r="2"/>',
  flux:'<path d="M5 5v14h15M8 14l4-5 3 2 5-7"/><circle cx="12" cy="9" r="1.5"/>',
  stability:'<path d="m12 3 8 3v6c0 5-5 8-8 10-3-2-8-5-8-10V6Z"/><path d="m8 12 3 3 5-6"/>',
  review:'<rect x="4" y="5" width="16" height="16" rx="2"/><path d="M8 3v5m8-5v5m-8 6 3 3 5-6"/>',
  chart:'<path d="M4 4v16h16"/><circle cx="9" cy="15" r="1"/><circle cx="13" cy="11" r="1"/><circle cx="17" cy="7" r="1"/>',
  cube:'<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Z"/><path d="m4 7.5 8 4.5 8-4.5m-8 4.5v9"/>',
  plus:'<path d="M12 5v14M5 12h14"/>',play:'<path d="m8 4 12 8-12 8Z"/>',
  check:'<path d="m5 12 4 4 10-10"/>',chev:'<path d="m9 5 7 7-7 7"/>', close:'<path d="m6 6 12 12M18 6 6 18"/>',
  engine:'<rect x="4" y="4" width="16" height="16" rx="3"/><rect x="8" y="8" width="8" height="8" rx="1"/><path d="M8 1v3m8-3v3M8 20v3m8-3v3M1 8h3m-3 8h3m16-8h3m-3 8h3"/>',
  activity:'<path d="M2 13h5l3-9 4 16 3-9 3 2h2"/>',copy:'<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M16 8V3H3v13h5"/>',
  tune:'<path d="M3 6h7m4 0h7M3 17h11m4 0h3"/><circle cx="12" cy="6" r="2"/><circle cx="16" cy="17" r="2"/>',
};
function icon(key, size=18){return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'+(paths[key]||paths.cube)+'</svg>'}
const views = {overview:"Overview",candidates:"Candidates",history:"Run history",notes:"Suggestions",method:"Method & scope"};
const stageNames={geometry:"Select geometry",proposal:"Predict flux candidates",flux:"Solve flux equations",stability:"Test corrected minima",review:"Review survivors"};
const stageHelp={
 geometry:"Match the mirror-quintic phase to its period basis and saved interior Kähler ray.",
 proposal:"Enumerate integer flux pairs and predict which ones reach the chosen superpotential window.",
 flux:"Solve the complex F-term equations and compare the measured superpotential with its forecast.",
 stability:"Reoptimize the radial field and axion with the leading BBHL correction and test the coefficient bound.",
 review:"Collect the cases preserved at fourth degree, inspect their evidence, and identify the calculations still needed."
};
const viewFromHash=()=>Object.hasOwn(views,location.hash.slice(1))?location.hash.slice(1):"overview";
let state={runs:[],suggestions:[],stage_definitions:[]}, selectedId="", view=viewFromHash(), filter="all", noteScope="run", lastBody="", requestNo=0, committedNo=0, connected=false;
let toastTimer=null, submitting=false, expandedActivity=false;
const selected=()=>state.runs.find(r=>r.id===selectedId)||state.runs[0]||null;
const isLive=r=>r && ["queued","running","pending","starting"].includes(r.status);
const count=n=>Number.isFinite(n)?n.toLocaleString():"—";
const fmt=n=>typeof n==="number"&&Number.isFinite(n)?(n !== 0 && Math.abs(n) < 0.0001 ? n.toExponential(3) : n.toFixed(5).replace(/0+$/,"").replace(/\.$/,"")):"—";
const date=v=>{if(!v)return "Saved result";const d=new Date(v);return Number.isNaN(+d)?String(v):d.toLocaleString(undefined,{day:"numeric",month:"short",hour:"2-digit",minute:"2-digit"})};
const statusText=s=>({completed:"Complete",complete:"Complete",done:"Complete",passed:"Complete",succeeded:"Complete",queued:"Queued",pending:"Pending",running:"Running",active:"Running",failed:"Failed",waiting:"Waiting",skipped:"Skipped",open:"Open",reviewed:"Reviewed"}[s]||String(s??"Pending"));
const badge=s=>'<span class="status-chip status-'+esc(s)+'">'+(["completed","complete","done","passed","succeeded"].includes(s)?icon("check",13):"") +esc(statusText(s))+'</span>';
const notesFor=r=>state.suggestions.filter(n=>n.run_id===r?.id);
const noteCount=(r,stage)=>notesFor(r).filter(n=>n.status==="open"&&(!stage||n.stage_id===stage)).length;
const button=(text,act,cls="",ico="",data="")=>'<button type="button" class="btn '+cls+'" data-action="'+act+'" '+data+'>'+(ico?icon(ico,16):"")+esc(text)+'</button>';
const stageBy=(r,id)=>r?.stages?.find(s=>s.id===id) || {id,status:"pending"};
const shortId=x=>String(x||"").replace(/^inverse-/,"").slice(0,8);
const statusLine=r=>r?.error||"";
function runLabel(r){return r?.name||"Mirror-quintic search"}
function metrics(r){
 const s=r.results?.summary||r.results||{}, c=r.candidates||[];
 return {pairs:s.integer_pairs??s.enumerated??null, checked:s.checked??c.length, passed:s.statuses?.eligible_for_next_order_within_ray??c.filter(a=>a.cubic_pass===true).length, next:s.period_order_4_preserved??s.advanced??null};
}
function attribute(k,v){return 'data-'+k+'="'+esc(v)+'"'}
function navLink(v){return '<a class="nav-item '+(view===v?"active":"")+'" href="#'+v+'" '+(view===v?'aria-current="page"':"")+'><span class="nav-icon">'+icon(v)+'</span><span>'+esc(views[v])+'</span>'+(v==="notes"&&state.suggestions.filter(n=>n.status==="open").length?'<span class="nav-count">'+state.suggestions.filter(n=>n.status==="open").length+'</span>':"")+'</a>'}
function nav(){
 $$("#main-nav").innerHTML=["overview","candidates","history","method"].map(navLink).join(""); $$("#notes-nav").innerHTML=navLink("notes");
 $$("#engine-glyph").innerHTML=icon("engine",21); $$(".crumb-emblem").innerHTML=icon("overview",15); $$(".run-switch-icon").innerHTML=icon("history",15);
 $$("#breadcrumb").textContent=views[view]; const picker=$$("#run-picker");
 if(document.activeElement!==picker){picker.innerHTML=state.runs.map(r=>'<option value="'+esc(r.id)+'">'+esc(runLabel(r))+'</option>').join("");picker.value=selectedId}
 picker.disabled=!state.runs.length;
}
function metric(label,value,unit,ico){return '<div class="stat"><div class="stat-label">'+icon(ico,15)+esc(label)+'</div><div class="stat-value">'+count(value)+(unit?'<span class="stat-unit">'+esc(unit)+'</span>':"")+'</div></div>'}
function heading(title,sub,actions="",over=""){
 return '<div class="page-head"><div>'+(over?'<div class="eyebrow"><span class="experiment-rule"></span>'+esc(over)+'</div>':"")+'<h1 class="title">'+esc(title)+'</h1><p class="subtitle">'+esc(sub)+'</p></div>'+(actions?'<div class="actions">'+actions+'</div>':"")+'</div>';
}
function panelHead(title,sub,end=""){return '<header class="panel-head"><div><h2 class="panel-title">'+esc(title)+'</h2>'+(sub?'<p class="panel-sub">'+esc(sub)+'</p>':"")+'</div>'+end+'</header>'}
function pipeline(r){
 const stages=Object.keys(stageNames); const done=stages.filter(id=>["completed","complete","done","passed","succeeded"].includes(stageBy(r,id).status)).length;
 return '<section class="panel pipeline">'+panelHead("Research pipeline","Inspect the checks at each stage.",'<span class="tag progress-tag">'+done+' / '+stages.length+'</span>')+
 '<div class="pipeline-list">'+stages.map(id=>{const s=stageBy(r,id);return '<button class="stage" data-action="stage" '+attribute("id",id)+'><span class="stage-icon">'+icon(id,19)+'</span><span class="stage-copy"><span class="stage-name">'+stageNames[id]+'</span><span class="stage-detail">'+esc(shortStage(r,id))+'</span></span><span class="stage-status">'+badge(s.status)+'</span><span class="stage-arrow">'+icon("chev",13)+'</span></button>'}).join("")+'</div></section>';
}
function shortStage(r,id){
 const m=metrics(r), h=r.parameters?.target_w0;return {geometry:"Mirror quintic · KS v05:3",proposal:h?'Target |W₀| from '+h[0]+' to '+h[1]:"Predict the superpotential window",flux:count(m.checked)+" flux assignments checked",stability:count(m.passed)+" pass the joint radial test",review:count(m.next)+" preserved at degree four"}[id];
}
function chartPanel(r){
 return '<section class="panel plot-panel">'+panelHead("Prediction check","Forecast and measured superpotential.",'<span class="plot-emblem">'+icon("chart",20)+'</span>')+'<div class="plot-wrap" id="plot"></div><div class="panel-foot"><span>'+count((r.candidates||[]).filter(c=>Number.isFinite(c.measured_w0)&&Number.isFinite(c.predicted_w0)).length)+' measured pairs</span><a href="#candidates">Inspect candidates</a></div></section>';
}
function noteItems(list,r,compact=false){
 if(!list.length)return '<div class="empty notes-empty"><span class="empty-icon">'+icon("notes",22)+'</span><div><strong>No suggestions yet</strong><p>Attach a question or a proposed change to this run.</p></div>'+button("Add suggestion","suggest","subtle","plus")+'</div>';
 return list.slice(0,compact?3:Infinity).map(n=>'<article class="note-row"><div class="note-top"><span class="tag">'+esc(stageNames[n.stage_id]||"Whole run")+'</span>'+badge(n.status||"open")+(noteScope==='all'&&!compact?'<span class="note-run">'+esc(runLabel(state.runs.find(r=>r.id===n.run_id)))+'</span>':'')+'<time>'+esc(date(n.created_at))+'</time></div><p>'+esc(n.text)+'</p><div class="note-actions">'+button("Copy for chat","copy","small","copy",attribute("id",n.id))+button(n.status==="reviewed"?"Reopen":"Mark reviewed","review-note","small","check",attribute("id",n.id))+'</div></article>').join("");
}
function overview(r){
 const m=metrics(r);
 return heading("Run overview",(r.provenance?.kind==="imported_reference"?"Saved reference run":"Local inverse search")+" · "+(r.provenance?.geometry_id||"ks4d:v05:3"),button("Suggest a change","suggest","","notes")+button("New run","new-run","primary","plus"),"Mirror-quintic experiment")+
 '<div class="stats">'+metric("Flux pairs",m.pairs,"enumerated","geometry")+metric("Constructed",m.checked,"pairs","flux")+metric("Qualified",m.passed,"wells","stability")+metric("Fourth degree",m.next,"preserved","review")+'</div>'+
 '<div class="overview-grid">'+pipeline(r)+chartPanel(r)+'</div>'+
 '<section class="panel notes">'+panelHead("Research suggestions","Feedback for the selected run.",'<a href="#notes">View suggestions</a>')+noteItems(notesFor(r),r,true)+'</section>'+
 '<section class="panel timeline">'+panelHead("Run activity",r.mode==="archive"||r.seeded||r.provenance?.kind==="imported_reference"?"Recorded checks from the saved calculation.":"Updates from the research engine.",(r.events||[]).length>5?button(expandedActivity?"Show latest":"Show all activity","activity","small"):"")+events(r,expandedActivity?Infinity:5)+(r.report_url?'<div class="panel-foot"><span>Full numerical evidence</span><a download href="'+esc(r.report_url)+'">Download run report</a></div>':"")+'</section>';
}
function verdict(c){return c.passed===true?"Qualified":c.passed===false?"Outside criteria":"Unresolved"}
function candidatePage(r){
 const candidates=r.candidates||[], subset=candidates.filter(c=>filter==="all"||filter==="pass"&&c.passed===true||filter==="other"&&c.passed!==true);
 return heading("Candidates",runLabel(r)+" · Checked integer flux assignments",button("New run","new-run","primary","plus"),"Flux construction")+
 '<section class="panel">'+panelHead("Checked candidates","Select an assignment to inspect its evidence.")+'<div class="view-tabs">'+[["all","All candidates"],["pass","Qualified"],["other","Other outcomes"]].map(([key,label])=>'<button class="'+(key===filter?"selected":"")+'" data-action="filter" '+attribute("id",key)+' aria-pressed="'+(key===filter)+'">'+label+'</button>').join("")+'</div><div class="table-scroll"><table class="data-table"><thead><tr><th>Assignment</th><th>Forecast |W₀|</th><th>Measured |W₀|</th><th>gₛ</th><th>Outcome</th></tr></thead><tbody>'+subset.map(c=>'<tr><td><button class="table-link" data-action="candidate" '+attribute("id",c.id)+'>'+esc(shortId(c.id))+'</button></td><td>'+fmt(c.predicted_w0)+'</td><td>'+fmt(c.measured_w0)+'</td><td>'+fmt(c.g_s)+'</td><td><span class="tag '+(c.passed?"qualified":"neutral")+'">'+verdict(c)+'</span></td></tr>').join("")+'</tbody></table></div>'+(!subset.length?'<p class="quiet empty">No candidates match this filter.</p>':"")+'</section>';
}
function describeEvent(e){
 const parts=[e.message||e.detail];
 if(e.round!=null)parts.push("round "+e.round);
 if(e.candidate_id)parts.push("assignment "+shortId(e.candidate_id));
 return parts.join(" · ");
}
function eventTime(value){
 const time=new Date(value);
 return Number.isNaN(+time)?value:time.toLocaleTimeString(undefined,{hour:"2-digit",minute:"2-digit",second:"2-digit"});
}
function events(r,limit=Infinity){
 let ev=(r.events||[]).slice(-limit).reverse();
 if(!ev.length)return '<div class="empty">Activity will appear as the engine checks this run.</div>';
 return '<ol class="event-list">'+ev.map(e=>'<li><span class="event-dot"></span><div><strong>'+esc(stageNames[e.stage_id]||"Research run")+'</strong><p>'+esc(describeEvent(e))+'</p></div>'+(e.at?'<time title="'+esc(date(e.at))+'">'+esc(eventTime(e.at))+'</time>':"")+'</li>').join("")+'</ol>';
}
function historyPage(){return heading("Run history","Open a saved or running experiment to inspect its evidence.",button("New run","new-run","primary","plus"))+'<section class="panel">'+panelHead("Research runs","Settings and results are saved on this computer.")+state.runs.map(r=>'<button class="history-row" data-action="open-run" '+attribute("id",r.id)+'><span class="stage-icon">'+icon("history")+'</span><span class="stage-copy"><span class="stage-name">'+esc(runLabel(r))+'</span><span class="stage-detail">'+esc(date(r.created_at))+' · '+count(metrics(r).checked)+' checked pairs</span></span>'+badge(r.status)+icon("chev",14)+'</button>').join("")+'</section>'}
function notesPage(r){
 const choices=[["run","Selected run"],["all","All runs"]], items=noteScope==="all"?state.suggestions:notesFor(r);
 return heading("Suggestions","Record a question, correction or change for the next research pass.",button("Add suggestion","suggest","primary","plus"))+
 '<section class="panel">'+panelHead("Research feedback","Reviewing a note records its status. Parameter changes take effect in a new run.")+'<div class="view-tabs">'+choices.map(([k,t])=>'<button class="'+(noteScope===k?"selected":"")+'" data-action="note-scope" '+attribute("id",k)+' aria-pressed="'+(noteScope===k)+'">'+t+'</button>').join("")+'</div>'+noteItems(items,r)+'</section>';
}
function methodPage(){return heading("Method & scope","What the local inverse search computes and what remains open.")+'<section class="panel method-panel">'+panelHead("Mirror-quintic inverse search","One Calabi–Yau phase, selected integer fluxes, and a conditional radial potential.")+
 '<dl class="method-list"><dt>Geometry</dt><dd>KS v05:3, with h¹¹ = 101 and h²¹ = 1. The search uses a recorded triangulation and an interior Kähler ray.</dd><dt>Flux forecast</dt><dd>The forecast estimates |W₀| near a common period zero. The checker solves the F-term equations at degree three on a matching branch.</dd><dt>Radial stability</dt><dd>The checker follows the local radial and axion minimum through the leading BBHL correction, then tests a specified additional coefficient.</dd><dt>Order check</dt><dd>Qualifying cases are recomputed with the fourth-degree complex-structure period term.</dd><dt>Open physics</dt><dd>Global tadpole closure, microscopic sources, the transverse Kähler modes and further corrections remain open for these conditional candidates.</dd><dt>Workspace feedback</dt><dd>Suggestions are saved on this computer with their run and stage. Ask Codex to review your saved suggestions in this workspace, or copy a note into chat.</dd></dl></section>';
}
function render(){
 const r=selected();nav();$$("#main").setAttribute("aria-busy","false");
 if(!r){$$("#main").innerHTML=heading("Research workspace","The local engine has not returned a saved run.")+button("Retry connection","refresh","primary");return}
 const renderers={overview,candidates:candidatePage,history:historyPage,notes:notesPage,method:methodPage};
 const alert=["failed","interrupted"].includes(r.status)?'<div class="error-banner" role="alert">'+esc(statusLine(r)||"The run stopped before completing its checks.")+'</div>':"";
 $$("#main").innerHTML=alert+renderers[view](r);
 if(view==="overview" && window.VacuaChart)window.VacuaChart.render($$("#plot"),r.candidates||[],r.parameters?.target_w0,id=>openCandidate(id));
}
async function api(path,method="GET",body){
 const res=await fetch("/api/"+path,{method,cache:"no-store",headers:body?{"Content-Type":"application/json"}:{},body:body?JSON.stringify(body):undefined});
 const data=await res.json();if(!res.ok)throw Error(data.error||"The research engine could not complete this request.");return data;
}
async function loadState(force=false){
 const seq=++requestNo;
 try{const data=await api("state");if(seq<committedNo)return;committedNo=seq;
 const raw=JSON.stringify(data);connected=true;$$("#connection").textContent="Connected";
 if(raw!==lastBody||force){state=data;state.suggestions||=[];state.runs||=[];
 if(!state.runs.some(r=>r.id===selectedId))selectedId=state.active_run_id||state.runs[0]?.id||"";
 lastBody=raw;render();
 const stageBody=$$("#dialog[open] [data-live-stage]");
 if(stageBody){
   const run=selected(), stage=stageBody.dataset.liveStage;
   stageBody.innerHTML=stageEvidence(run,stage);
 }
 }
 }catch(e){connected=false;$$("#connection").textContent="Reconnecting…";if(!lastBody){$$("#main").innerHTML=heading("Connection unavailable","The local research engine is not responding.")+button("Retry connection","refresh","primary");$$("#main").setAttribute("aria-busy","false")}}
}
async function poll(){await loadState();setTimeout(poll,state.runs.some(isLive)?450:2500)}
function showToast(text){clearTimeout(toastTimer);const t=$$("#toast");t.textContent=text;t.hidden=false;toastTimer=setTimeout(()=>t.hidden=true,4000)}
function openDialog(title,body,sub=""){const d=$$("#dialog");$$("#dialog-content").innerHTML='<header class="modal-head"><div><h2 id="dialog-title">'+esc(title)+'</h2>'+(sub?'<p>'+esc(sub)+'</p>':"")+'</div><button type="button" class="icon-btn" data-action="close-dialog" aria-label="Close dialog">'+icon("close",20)+'</button></header>'+body;if(!d.open)d.showModal()}
function field(label,name,value,min,max,step){return '<label class="form-field"><span>'+esc(label)+'</span><input type="number" name="'+name+'" value="'+esc(value)+'" min="'+min+'" '+(max==null?"":'max="'+max+'" ')+'step="'+step+'" required></label>'}
function newRun(){
 const active=state.runs.find(isLive);if(active){openDialog("Run in progress",'<p class="dialog-pad">The engine is checking '+esc(runLabel(active))+'.</p><div class="dialog-actions">'+button("View active run","open-run","primary","",attribute("id",active.id))+'</div>');return}
 const p=selected()?.parameters||{}, w=p.target_w0||[0.04,0.12];
 openDialog("Start a research run",'<form id="new-run-form"><div class="form-body"><div class="form-group-title">Target |W₀| window</div><div class="form-pair">'+field("Lower bound","low",w[0],0,null,"any")+field("Upper bound","high",w[1],0,null,"any")+'</div>'+field("Maximum string coupling gₛ","max_g_s",p.max_g_s??0.5,0,null,"any")+'<div class="form-pair">'+field("Pairs per round","batch",p.batch??6,2,24,1)+field("Search rounds","rounds",p.rounds??2,1,8,1)+'</div><p class="field-help">Uses the mirror-quintic phase and the local numerical solver. Results appear as each check finishes.</p><p class="form-error" role="alert"></p></div><div class="dialog-actions">'+button("Cancel","close-dialog")+'<button class="btn primary" type="submit">'+icon("play",15)+'Start run</button></div></form>',"Choose the target and the construction budget.");
}
function suggest(stage=""){
 const r=selected();if(!r)return;openDialog("Suggest a change",'<form id="suggest-form"><input type="hidden" name="run_id" value="'+esc(r.id)+'"><div class="form-body"><label class="form-field"><span>Attach to</span><select name="stage_id"><option value="">Whole run</option>'+Object.entries(stageNames).map(([id,title])=>'<option value="'+id+'" '+(stage===id?"selected":"")+'>'+esc(title)+'</option>').join("")+'</select></label><label class="form-field"><span>Your suggestion</span><textarea name="text" rows="5" maxlength="4000" required placeholder="What should we check or change?"></textarea></label><p class="field-help">Saved in this workspace. Ask Codex to review your saved suggestions when you are ready.</p><p class="form-error" role="alert"></p></div><div class="dialog-actions">'+button("Cancel","close-dialog")+'<button class="btn primary" type="submit">Save suggestion</button></div></form>', runLabel(r));$$("#suggest-form textarea").focus()
}
function stageEvidence(r,id){
 const stage=stageBy(r,id),ev=(r.events||[]).filter(e=>e.stage_id===id);
 return '<div class="detail-status">'+badge(stage.status)+'</div><p>'+esc(stageHelp[id])+'</p><div class="evidence-box"><strong>Run evidence</strong><p>'+esc(stage.detail||shortStage(r,id))+'</p></div>'+
   (ev.length?'<h3>Recorded checks</h3>'+events({events:ev}):"")+
   '<p class="field-help">'+noteCount(r,id)+' open suggestions at this stage.</p>';
}
function openStage(id){
 const r=selected();
 openDialog(stageNames[id],'<div class="detail-body" '+attribute("live-stage",id)+'>'+stageEvidence(r,id)+'</div><div class="dialog-actions">'+button("View candidates","candidates")+button("Suggest a change","suggest","primary","notes",attribute("id",id))+'</div>',runLabel(r));
}
function openCandidate(id){
 const c=selected()?.candidates?.find(c=>c.id===id);if(!c)return;
 const details=[["Forecast |W₀|",fmt(c.predicted_w0)],["Measured |W₀|",fmt(c.measured_w0)],["String coupling gₛ",fmt(c.g_s)],["Flux charge",c.flux_charge??"—"],["RR flux F",Array.isArray(c.rr_flux)?'('+c.rr_flux.join(", ")+')':"—"],["NS flux H",Array.isArray(c.ns_flux)?'('+c.ns_flux.join(", ")+')':"—"]];
 openDialog("Flux assignment "+shortId(id),'<div class="detail-body"><span class="tag '+(c.passed?"qualified":"neutral")+'">'+verdict(c)+'</span><dl class="kv">'+details.map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(v)+'</dd>').join("")+'</dl>'+(c.reason?'<p class="field-help">'+esc(c.reason)+'</p>':"")+'<p class="field-help">Qualification applies to this radial calculation and its stated correction bound.</p></div><div class="dialog-actions">'+button("Close","close-dialog")+button("Suggest a change","candidate-suggest","primary","notes",attribute("id",id))+'</div>');
}
function closeDialog(){if($$("#dialog").open)$$("#dialog").close()}
function closeNav(){document.body.classList.remove("nav-open");$$(".mobile-toggle").setAttribute("aria-expanded","false");$$(".sidebar-shade").hidden=true}
function switchRun(id){if(!state.runs.some(r=>r.id===id))return;selectedId=id;filter="all";expandedActivity=false;if(view!=="overview")location.hash="overview";render()}
document.addEventListener("click",async e=>{
 const el=e.target.closest("[data-action]");if(!el)return;const a=el.dataset.action,id=el.dataset.id;
 if(a==="menu"){document.body.classList.add("nav-open");$$(".mobile-toggle").setAttribute("aria-expanded","true");$$(".sidebar-shade").hidden=false}
 if(a==="close-nav")closeNav();
 if(a==="activity"){expandedActivity=!expandedActivity;render()}
 if(a==="refresh")loadState(true);if(a==="close-dialog")closeDialog();if(a==="new-run")newRun();if(a==="suggest")suggest(id);if(a==="stage")openStage(id);if(a==="candidate")openCandidate(id);
 if(a==="candidate-suggest"){suggest("flux");$$("#suggest-form textarea").value="Flux assignment "+id+" — "}
 if(a==="filter"){filter=id;render()}if(a==="note-scope"){noteScope=id;render()}
 if(a==="open-run"){closeDialog();switchRun(id)}if(a==="candidates"){closeDialog();location.hash="candidates"}
 if(a==="review-note"||a==="copy"){
 const n=state.suggestions.find(v=>v.id===id);if(!n)return;try {
 if(a==="review-note"){await api("suggestions/"+encodeURIComponent(n.id),"PATCH",{status:n.status==="reviewed"?"open":"reviewed"});await loadState(true);showToast("Suggestion updated")}
 else {const r=state.runs.find(r=>r.id===n.run_id);const t="Vacua research suggestion\nRun: "+(r?.name||n.run_id)+" ("+n.run_id+")\nStage: "+(stageNames[n.stage_id]||"Whole run")+"\n\n"+n.text;
 if(navigator.clipboard?.writeText){try{await navigator.clipboard.writeText(t);showToast("Suggestion copied for chat");return}catch{}}
 openDialog("Copy suggestion",'<div class="form-body"><textarea class="copy-text" rows="7" readonly>'+esc(t)+'</textarea></div>');$$(".copy-text").select()}
 }catch(err){showToast(err.message)}}
});
document.addEventListener("submit",async e=>{
 if(!["new-run-form","suggest-form"].includes(e.target.id))return;e.preventDefault();if(submitting)return;
 const form=e.target,fd=new FormData(form),err=$$(".form-error",form),submit=$$("[type=submit]",form);
 err.textContent="";submitting=true;submit.disabled=true;
 try{if(form.id==="suggest-form"){const text=String(fd.get("text")).trim();if(!text)throw Error("Enter a suggestion before saving.");
 await api("suggestions","POST",{run_id:fd.get("run_id"),stage_id:fd.get("stage_id")||"run",text});closeDialog();await loadState(true);showToast("Suggestion saved")}
 else {const low=Number(fd.get("low")),high=Number(fd.get("high"));if(low>=high)throw Error("The upper bound must be larger than the lower bound.");
 const out=await api("runs","POST",{target_w0:[low,high],max_g_s:Number(fd.get("max_g_s")),rounds:Number(fd.get("rounds")),batch:Number(fd.get("batch"))});
 selectedId=out.run?.id||out.id;closeDialog();if(view!=="overview")location.hash="overview";await loadState(true);showToast("Research run started")}}
 catch(ex){err.textContent=ex.message}finally{submitting=false;submit.disabled=false}
});
window.addEventListener("hashchange",()=>{view=viewFromHash();closeNav();closeDialog();render();window.scrollTo(0,0)});
$$("#run-picker").addEventListener("change",e=>switchRun(e.target.value));
$$("#dialog").addEventListener("click",e=>{if(e.target===$$("#dialog")){const b=e.target.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)closeDialog()}});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeNav()});
nav();poll();
