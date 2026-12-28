"""WiseNtry Advanced dashboard snippet: workflows, memory, safety,
translation, offline, WhatsApp and eval — one panel, real API calls.
Injected before </body> like the other snippets. SVG only, no emoji.
"""

ADVANCED_UI_SNIPPET = r"""
<style>
#adv-btn{position:fixed;left:14px;bottom:calc(14px + env(safe-area-inset-bottom));
z-index:900;width:44px;height:44px;border-radius:50%;border:1px solid rgba(140,140,180,.35);
background:rgba(20,20,32,.82);color:#c4b5fd;cursor:pointer;display:grid;place-items:center;
backdrop-filter:blur(10px)}
#adv-panel{position:fixed;inset:0;z-index:1100;display:none;background:rgba(8,8,14,.72);
align-items:center;justify-content:center;padding:18px}
#adv-panel.open{display:flex}
#adv-card{width:min(760px,100%);max-height:88vh;overflow:auto;border-radius:20px;
background:#14141f;color:#f2f0fa;border:1px solid rgba(160,150,220,.25);padding:22px}
#adv-card h2{margin:0 0 4px;font-size:19px}
#adv-card .adv-sub{color:#a7a3bd;font-size:13px;margin-bottom:16px}
.adv-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.adv-item{border:1px solid rgba(160,150,220,.2);border-radius:14px;padding:13px}
.adv-item b{display:block;font-size:14px;margin-bottom:4px}
.adv-item span{color:#a7a3bd;font-size:12.5px;line-height:1.45}
#adv-eval{margin-top:16px;font-size:13.5px;line-height:1.6}
#adv-eval .adv-bar{height:8px;border-radius:99px;background:rgba(255,255,255,.1);overflow:hidden}
#adv-eval .adv-fill{height:100%;background:linear-gradient(90deg,#38bdf8,#8b5cf6)}
#adv-close{float:right;border:0;background:rgba(255,255,255,.08);color:#f2f0fa;
width:36px;height:36px;border-radius:50%;cursor:pointer;font-size:16px}
</style>
<button id="adv-btn" type="button" aria-label="WiseNtry Advanced" title="WiseNtry Advanced">
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.8" stroke-linecap="round"><circle cx="5" cy="6" r="2.4"/>
<circle cx="19" cy="6" r="2.4"/><circle cx="12" cy="18" r="2.4"/>
<path d="M7.2 7.2 10.4 15.8M16.8 7.2 13.6 15.8M7.4 6h9.2"/></svg></button>
<div id="adv-panel" role="dialog" aria-modal="true" aria-label="WiseNtry Advanced" hidden>
<div id="adv-card">
<button id="adv-close" type="button" aria-label="Close">×</button>
<h2>WiseNtry Advanced</h2>
<div class="adv-sub">Agent workflows · memory · computer-use safety ·
live translation · offline mini · WhatsApp · eval dashboard</div>
<div class="adv-grid" id="adv-grid"></div>
<div id="adv-eval" aria-live="polite">Loading eval…</div>
</div></div>
<script>
(function(){
var btn=document.getElementById('adv-btn'),panel=document.getElementById('adv-panel');
function el(tag,cls,text){var e=document.createElement(tag);if(cls)e.className=cls;
 if(text!=null)e.textContent=text;return e;}
function open(){panel.hidden=false;panel.classList.add('open');load();}
function close(){panel.classList.remove('open');panel.hidden=true;}
btn.addEventListener('click',open);
document.getElementById('adv-close').addEventListener('click',close);
panel.addEventListener('click',function(e){if(e.target===panel)close();});
document.addEventListener('keydown',function(e){if(e.key==='Escape')close();});
if(location.hash==='#advanced')open();
function load(){
 fetch('/api/advanced').then(function(r){return r.json();}).then(function(d){
  var grid=document.getElementById('adv-grid');grid.textContent='';
  (d.features||[]).forEach(function(f){
   var item=el('div','adv-item');item.appendChild(el('b',null,f.name));
   item.appendChild(el('span',null,f.detail));grid.appendChild(item);});
 }).catch(function(){});
 fetch('/api/advanced/eval/run',{method:'POST',
  headers:{'Content-Type':'application/json','X-WiseNtry-Request':'1'},body:'{}'})
 .then(function(r){return r.json();}).then(function(d){
  var pct=Math.round((d.rate||0)*100);
  var cats=Object.keys(d.by_category||{}).map(function(k){
   var c=d.by_category[k];return k+' '+c.passed+'/'+c.total;}).join(' · ');
  var box=document.getElementById('adv-eval');box.textContent='';
  box.appendChild(el('b',null,'Eval smoke: '+d.passed+'/'+d.total+' ('+pct+'%)'));
  box.appendChild(el('span',null,' — '+cats));
  var bar=el('div','adv-bar'),fill=el('div','adv-fill');
  fill.style.width=pct+'%';bar.appendChild(fill);box.appendChild(bar);
  var note=el('span',null,d.honest_note||'');note.style.color='#a7a3bd';
  box.appendChild(note);
 }).catch(function(){document.getElementById('adv-eval').textContent='Eval unavailable.';});
}
})();
</script>
"""
