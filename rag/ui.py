"""Embedded single-page app UI for Knov AI (Knov-1B).

v15: ChatGPT-style conversation experience (layout/interaction
patterns only; Knov branding, copy and features preserved):
neutral surfaces, grouped sidebar chats, centered composer,
right user bubbles, plain assistant turns, hover message actions,
edit-and-resend, streaming cursor, rich markdown (tables, math,
blockquotes, task lists).

v12: studio workspace (Research/Image/Code/Design/Agents),
pinned + searchable chats, stop generation, model selector on
the right of the composer, premium minimal style. v11: minimal composer (attach, model, mic, send only;
all other controls live in Settings > More tools), image-generation
placeholder with progress, India + world defaults, reply language
auto-detected from the prompt (English by default), and
Perplexity-style source cards.

v8: backend datasets hidden (Library = user documents only),
ResearchMind-1B research agent, Decider Decision confidence,
smart follow-up suggestions and a VS Code-style code interface.
v6: dark dashboard shell (Home/Chat/Documents/Library/
Templates/Projects/Settings views, top Ctrl+K search, right model
panel, composer chips, auth modal, server chats/documents/memory/
stats when signed in, guest localStorage fallback).

v4 reference design: dark charcoal/purple ChatGPT-style layout with
sidebar search, prompt templates, discover topics, settings and a
profile footer; intent routing is automatic (greetings chat back,
sources are picked from the message, general questions use labelled
AI general answers). Layout: sidebar with chats/documents, an empty
state with suggestion cards, and a bottom composer whose bottom row
holds the attach button, the model chooser pill (Auto / Knov-1B /
CodeMind-1B; 2B/3B shown as coming soon) and an Auto switch. No build step and no external assets for the core UI, so
it works offline. The only CDN use is lazy: Tesseract.js (OCR,
all Knov languages) and pdf.js (rendering scanned PDF pages for OCR) load on
demand when a user uploads an image or a scanned PDF.

Honesty note: "Knov-1B" is the product name of our retrieval +
server AI engine, not a claim about parameter count; the UI says so.

All user/document text is rendered through ``textContent`` and a safe
markdown subset that builds DOM nodes -- user text is never injected
as HTML. No API key is asked for, accepted or stored in the browser;
AI generation is configured by the operator via server environment
variables only, and ask payloads carry ``model: "knov-1b"``.
"""

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/png;base64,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">
<title>Knov AI — answers, documents, code and images</title>
<meta name="description" content="Ask anything in your language — English by default, Hindi, Telugu and more. Upload a document for cited answers, write code, research topics and generate images. Made for India and the world.">
<style>
:root{
  --bg:#17171f;--bg2:#1e1e28;--panel:rgba(42,42,56,.85);--panel2:rgba(52,52,70,.6);
  --line:rgba(180,170,220,.16);--ink:#f2f0fa;--muted:#a7a3bd;--teal:#b79cff;
  --blue:#8b5cf6;--blue2:#7c3aed;--amber:#ffb400;--red:#ff7a7a;--radius:16px;
  --shadow:0 18px 50px rgba(0,0,0,.5);--composer:#262633;--purple:#8b5cf6;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color:var(--ink);background:
  radial-gradient(900px 500px at 85% -10%,rgba(139,92,246,.22),transparent 60%),
  radial-gradient(800px 520px at -10% 110%,rgba(90,50,200,.26),transparent 60%),
  linear-gradient(150deg,var(--bg),var(--bg2) 60%,#23232f)}
a{color:var(--teal)}
button{font:inherit;cursor:pointer;color:inherit;background:none;border:0}
input,select,textarea{font:inherit;color:var(--ink)}
:focus-visible{outline:2px solid var(--teal);outline-offset:2px;border-radius:6px}
[hidden]{display:none!important}
.app{display:grid;grid-template-columns:302px 1fr;height:100dvh}
/* ---------- sidebar ---------- */
.sidebar{padding:18px 14px 22px;border-right:1px solid var(--line);
  background:rgba(24,24,33,.92);backdrop-filter:blur(14px);
  display:flex;flex-direction:column;gap:18px;overflow-y:auto}
.logo{display:flex;gap:11px;align-items:center;padding:2px 4px}
.logo-mark{width:44px;height:44px;border-radius:12px;flex:0 0 auto;background:#fff url("data:image/png;base64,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") center/cover no-repeat}


.logo h1{font-size:21px;margin:0;letter-spacing:.2px}
.logo h1 span{color:var(--teal)}
.logo p{margin:2px 0 0;color:var(--muted);font-size:12px;line-height:1.35}
.btn{background:linear-gradient(120deg,var(--blue2),var(--blue));color:#fff;border:0;
  border-radius:11px;padding:10px 16px;font-weight:700;font-size:14px}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn.ghost{background:rgba(255,255,255,.07);border:1px solid var(--line);color:var(--ink);font-weight:600}
.btn.small{padding:7px 12px;font-size:13px;border-radius:9px}
.btn.danger{background:rgba(255,90,90,.13);border:1px solid rgba(255,122,122,.4);color:#ffb3b3}
#new-chat{width:100%;text-align:left;display:flex;justify-content:space-between;align-items:center}
#new-chat small{font-weight:500;opacity:.85;font-size:12px}
.side-section h2{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--teal);margin:0 4px 4px}
.helper{font-size:12px;color:var(--muted);line-height:1.5;margin:0 4px 9px}
.chat-list{display:flex;flex-direction:column;gap:3px}
.chat-row{display:flex;align-items:center;gap:4px;border-radius:10px;padding:2px 2px 2px 10px}
.chat-row:hover{background:rgba(255,255,255,.06)}
.chat-row.active{background:rgba(45,220,190,.13);box-shadow:inset 0 0 0 1px rgba(45,220,190,.3)}
.chat-open{flex:1;text-align:left;font-size:13.5px;padding:7px 2px;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis;min-width:0}
.chat-del{flex:0 0 auto;width:28px;height:28px;border-radius:8px;color:var(--muted);font-size:15px;line-height:1}
.chat-del:hover{color:#ffb3b3;background:rgba(255,90,90,.14)}
.doc{display:flex;justify-content:space-between;gap:8px;padding:8px 10px;border:1px solid var(--line);
  border-radius:10px;background:var(--panel2);font-size:13px;margin-top:7px;word-break:break-word}
.doc small{color:var(--muted);white-space:nowrap}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.status{font-size:13px;line-height:1.5;color:var(--muted);white-space:pre-wrap;word-break:break-word;margin:8px 4px 0}
.status:empty{margin:0}
.status.ok{color:#7df0d4}.status.err{color:var(--red)}
.quick{display:grid;grid-template-columns:1fr;gap:7px}
.quick button{text-align:left;background:var(--panel2);border:1px solid var(--line);color:var(--ink);
  border-radius:11px;padding:9px 12px;font-size:13.5px;line-height:1.4}
.quick button small{display:block;color:var(--muted);font-size:12px;margin-top:2px}
.quick button:hover:not(:disabled){border-color:var(--teal)}
.quick button:disabled{opacity:.45;cursor:not-allowed}
label.f{display:block;font-size:12px;font-weight:700;color:var(--muted);
  text-transform:uppercase;letter-spacing:.05em;margin:12px 4px 5px}
select,input[type=text],textarea{width:100%;background:rgba(4,14,34,.75);
  border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:14px}
textarea{resize:vertical;min-height:70px;line-height:1.45}
details.sources summary{cursor:pointer;font-size:13px;font-weight:700;color:var(--ink);
  list-style:none;padding:4px}
details.sources summary::-webkit-details-marker{display:none}
details.sources summary small{display:block;color:var(--muted);font-weight:500;font-size:12px;margin-top:2px}
.src-list{margin-top:8px;display:flex;flex-direction:column;gap:5px;font-size:12.5px;color:var(--muted);padding:0 4px}
.src-list div{display:flex;justify-content:space-between;gap:8px;word-break:break-word}
.pill{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:4px 11px;
  font-size:12px;font-weight:700;background:rgba(45,220,190,.14);color:#7df0d4;border:1px solid rgba(45,220,190,.35)}
.pill.off{background:rgba(255,255,255,.07);color:var(--muted);border-color:var(--line)}
.pill .dot{width:8px;height:8px;border-radius:50%;background:currentColor;flex:0 0 auto}
.footnote{font-size:11.5px;color:var(--muted);line-height:1.55;margin:auto 4px 0;padding-top:8px;
  border-top:1px dashed var(--line)}
.toggle-line{display:flex;gap:8px;align-items:flex-start;font-size:13.5px;margin:10px 4px 0;cursor:pointer}
.toggle-line small{display:block;color:var(--muted);font-size:12px;line-height:1.45}
.toggle-line input{margin-top:3px;accent-color:var(--teal);width:16px;height:16px;flex:0 0 auto}
/* ---------- main / top bar ---------- */
.main{display:flex;flex-direction:column;min-width:0;height:100dvh}
.topbar{display:flex;align-items:center;gap:12px;padding:12px 20px;border-bottom:1px solid var(--line);
  background:rgba(24,24,33,.65);backdrop-filter:blur(12px);position:relative;z-index:30}
.menu-btn{display:none;width:40px;height:40px;border-radius:10px;border:1px solid var(--line);
  background:rgba(255,255,255,.06);font-size:18px;flex:0 0 auto}
.topbar .spacer{flex:1}
.menu{position:absolute;top:calc(100% + 8px);left:0;width:min(340px,88vw);z-index:60;
  background:#262633;border:1px solid var(--line);border-radius:15px;box-shadow:var(--shadow);padding:7px}
.menu-item{display:flex;gap:11px;align-items:flex-start;width:100%;text-align:left;
  padding:11px 12px;border-radius:11px;font-size:14px;line-height:1.35}
.menu-item:hover:not(.disabled){background:rgba(255,255,255,.07)}
.menu-item .mi-icon{flex:0 0 auto;width:34px;height:34px;border-radius:9px;display:grid;place-items:center;
  background:rgba(45,220,190,.13);color:var(--teal)}
.menu-item .mi-title{font-weight:700;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.menu-item .mi-sub{display:block;color:var(--muted);font-size:12.5px;margin-top:2px;font-weight:400}
.menu-item.disabled{opacity:.52;cursor:not-allowed}
.menu-item .check{margin-left:auto;color:var(--teal);font-weight:800;flex:0 0 auto}
.badge-soon{font-size:10.5px;font-weight:800;letter-spacing:.04em;text-transform:uppercase;
  background:rgba(255,180,0,.16);color:#ffd28a;border:1px solid rgba(255,180,0,.4);
  border-radius:999px;padding:2px 8px}
.menu-foot{font-size:11.5px;color:var(--muted);line-height:1.5;padding:9px 12px 6px;
  border-top:1px dashed var(--line);margin-top:5px}
/* ---------- chat ---------- */
.chat{flex:1;overflow-y:auto;padding:26px 20px 18px;display:flex;flex-direction:column;gap:20px}
.chat-inner{width:100%;max-width:820px;margin:0 auto;display:flex;flex-direction:column;gap:20px}
.empty{text-align:center;margin:4vh auto 0;max-width:760px;width:100%}
.empty .logo-mark{width:58px;height:58px;border-radius:16px;margin:0 auto 16px}
.empty h2{font-size:30px;margin:0 0 8px;font-weight:750}
.empty>p{color:var(--muted);line-height:1.6;margin:0 auto 24px;max-width:560px;font-size:15px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:11px;text-align:left}
.card-btn{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:16px 15px;
  text-align:left;line-height:1.4;backdrop-filter:blur(10px);transition:border-color .15s,transform .15s}
.card-btn:hover{border-color:var(--teal);transform:translateY(-1px)}
.card-btn .ci{width:36px;height:36px;border-radius:10px;display:grid;place-items:center;
  background:rgba(45,220,190,.13);color:var(--teal);margin-bottom:11px}
.card-btn strong{display:block;font-size:14.5px;margin-bottom:3px}
.card-btn small{color:var(--muted);font-size:12.5px;line-height:1.45;display:block}
.chips-label{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);
  margin:26px 0 10px;font-weight:700}
.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.chip{border:1px solid var(--line);background:rgba(255,255,255,.06);color:var(--ink);
  border-radius:999px;padding:7px 13px;font-size:13px;text-align:left}
.chip:hover{border-color:var(--teal)}
.msg{line-height:1.65;word-wrap:break-word;font-size:15.5px}
.msg.user{align-self:flex-end;background:linear-gradient(120deg,#7c3aed,#a855f7);
  color:#fff;max-width:80%;border-radius:20px;border-bottom-right-radius:7px;
  padding:12px 17px;box-shadow:var(--shadow);white-space:pre-wrap}
.msg.bot{align-self:stretch;display:flex;gap:13px}
.msg.bot .avatar{flex:0 0 auto;width:34px;height:34px;border-radius:10px;position:relative;margin-top:2px;
  background:linear-gradient(140deg,#7c3aed,#a855f7)}
.msg.bot .avatar::before{content:"";position:absolute;left:10px;top:7px;width:13px;height:17px;
  background:#fff;border-radius:2px;box-shadow:inset 0 -9px 0 -5px #0a4d8f}
.msg.bot .avatar::after{content:"";position:absolute;right:5px;bottom:5px;width:10px;height:10px;
  border:3px solid var(--teal);border-radius:50%}
.msg.bot .bot-col{flex:1;min-width:0}
.msg.bot .bot-name{font-size:12.5px;font-weight:750;color:var(--muted);margin-bottom:5px}
.msg.bot .md p{margin:0 0 9px}.msg.bot .md p:last-child{margin-bottom:0}
.msg.bot .md ul,.msg.bot .md ol{margin:6px 0 10px;padding-left:22px}
.msg.bot .md li{margin:3px 0}
.msg.bot .md code{background:rgba(255,255,255,.12);border-radius:5px;padding:1px 6px;font-size:13.5px}
.msg.bot .md pre{background:rgba(4,14,34,.8);border:1px solid var(--line);border-radius:11px;
  padding:12px;overflow-x:auto;white-space:pre-wrap}
.msg.bot .md h3,.msg.bot .md h4{margin:12px 0 6px;font-size:16px;color:var(--teal)}
.meta{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:13px;font-size:12px;color:var(--muted)}
.badge{border-radius:999px;padding:3px 11px;font-weight:800;letter-spacing:.02em}
.badge.extractive{background:rgba(45,220,190,.15);color:#7df0d4}
.badge.ai{background:rgba(90,150,255,.2);color:#a9c8ff}
.badge.abstained,.badge.error{background:rgba(255,110,110,.16);color:#ffb3b3}
.meter{flex:1;min-width:130px;height:9px;background:rgba(255,255,255,.1);border-radius:99px;overflow:hidden}
.meter>div{height:100%;background:linear-gradient(90deg,var(--blue),var(--teal));border-radius:99px;transition:width .4s}
.notice{margin-top:11px;font-size:13px;color:#ffd28a;background:rgba(255,180,0,.1);
  border:1px solid rgba(255,180,0,.3);border-radius:10px;padding:9px 12px;line-height:1.5}
details.cites{margin-top:11px;border-top:1px dashed var(--line);padding-top:10px}
details.cites summary{cursor:pointer;font-weight:700;font-size:13px;color:var(--teal)}
.src,.chunk{font-size:13px;color:var(--muted);margin:7px 0;line-height:1.5;word-break:break-word}
.chunk{background:rgba(4,14,34,.6);border:1px solid var(--line);border-radius:11px;
  padding:11px 13px;color:var(--ink);white-space:pre-wrap}
.actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:11px}
.actions button{background:rgba(255,255,255,.07);border:1px solid var(--line);color:var(--muted);
  border-radius:999px;padding:5px 13px;font-size:12.5px}
.actions button:hover{color:var(--ink);border-color:var(--teal)}
.followups{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:11px;margin-top:13px}
.gallery figure{margin:0;background:rgba(4,14,34,.6);border:1px solid var(--line);
  border-radius:12px;overflow:hidden}
.gallery img{width:100%;height:118px;object-fit:cover;display:block;background:#0a1c3d}
.gallery figcaption{font-size:11.5px;color:var(--muted);line-height:1.45;padding:8px 10px;word-break:break-word}
.msg.user img.preview{max-width:260px;width:100%;border-radius:12px;display:block;margin-bottom:8px}
.typing{display:inline-flex;gap:5px;align-items:center;padding:6px 0}
.typing i{width:8px;height:8px;border-radius:50%;background:var(--teal);animation:blink 1.1s infinite}
.typing i:nth-child(2){animation-delay:.18s}.typing i:nth-child(3){animation-delay:.36s}
@keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}
/* ---------- composer ---------- */
.composer{padding:8px 20px 14px;background:linear-gradient(transparent,rgba(23,23,31,.8) 30%)}
.composer-inner{max-width:820px;margin:0 auto;position:relative}
.progress{height:8px;background:rgba(255,255,255,.1);border-radius:99px;overflow:hidden;display:none;margin:0 2px 8px}
.progress>div{height:100%;width:0;background:linear-gradient(90deg,var(--blue),var(--teal));transition:width .25s}
#composer-status{margin:0 4px 8px}
.toolbar{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:0 2px 9px;font-size:13px}
.toolbar .tool{display:inline-flex;align-items:center;gap:8px;color:var(--muted)}
.toolbar .tool>span{font-weight:700;color:var(--ink)}
.toolbar select{width:auto;max-width:250px;padding:6px 9px;font-size:13px;border-radius:9px}
.switch{position:relative;width:42px;height:24px;flex:0 0 auto}
.switch input{position:absolute;opacity:0;width:100%;height:100%;margin:0;cursor:pointer}
.switch .track{position:absolute;inset:0;border-radius:999px;background:rgba(255,255,255,.16);
  border:1px solid var(--line);transition:.15s;pointer-events:none}
.switch .track::after{content:"";position:absolute;left:3px;top:3px;width:16px;height:16px;
  border-radius:50%;background:#cfe2ff;transition:.15s}
.switch input:checked+.track{background:rgba(45,220,190,.45)}
.switch input:checked+.track::after{transform:translateX(18px);background:#fff}
.switch input:focus-visible+.track{outline:2px solid var(--teal);outline-offset:2px}
.switch input:disabled{cursor:not-allowed}
.lang{display:inline-flex;border:1px solid var(--line);border-radius:999px;overflow:hidden}
.lang button{padding:5px 13px;font-size:13px;font-weight:700;color:var(--muted)}
.lang button[aria-pressed="true"]{background:rgba(45,220,190,.22);color:#7df0d4}
.composer-box{display:flex;align-items:flex-end;gap:6px;background:var(--composer);
  border:1px solid var(--line);border-radius:26px;padding:8px 8px 8px 10px;
  box-shadow:var(--shadow);position:relative}
.composer-box:focus-within{border-color:rgba(45,220,190,.55)}
.icon-btn{flex:0 0 auto;width:40px;height:40px;border-radius:50%;display:grid;place-items:center;
  color:var(--muted);font-size:21px;line-height:1}
.icon-btn:hover:not(:disabled){background:rgba(255,255,255,.09);color:var(--ink)}
.icon-btn:disabled{opacity:.4;cursor:not-allowed}
#q{flex:1;border:0;background:transparent;resize:none;min-height:24px;max-height:180px;
  padding:9px 4px;font-size:16px;line-height:1.45;outline:none}
#q::placeholder{color:var(--muted)}
#send-btn{flex:0 0 auto;width:40px;height:40px;border-radius:50%;display:grid;place-items:center;
  background:linear-gradient(120deg,#7c3aed,#a855f7);color:#fff}
#send-btn:disabled{opacity:.35;cursor:not-allowed}
#attach-menu{left:0;top:auto;bottom:calc(100% + 10px)}
.hint{font-size:12px;color:var(--muted);margin:9px 4px 0;line-height:1.55;text-align:center}
.backdrop{display:none}
.mobile-nav{display:none}
@media(max-width:860px){
  .mobile-nav{display:flex;position:fixed;left:0;right:0;bottom:0;z-index:60;
    background:#171717;border-top:1px solid var(--line);padding:6px 4px calc(6px + env(safe-area-inset-bottom))}
  .mobile-nav button{flex:1;display:flex;flex-direction:column;align-items:center;gap:2px;
    font-size:10.5px;color:var(--muted);padding:5px 2px;border-radius:9px}
  .mobile-nav button.active{color:var(--ink);background:rgba(255,255,255,.08)}
  .main{padding-bottom:58px}
}
.drop-overlay{position:fixed;inset:0;z-index:90;background:rgba(3,10,24,.82);
  display:none;place-items:center;padding:24px}
.drop-overlay.show{display:grid}
.drop-box{border:2px dashed var(--teal);border-radius:24px;padding:52px 60px;text-align:center;
  background:rgba(10,34,71,.85);max-width:560px}
.drop-box strong{font-size:24px;display:block;margin-bottom:9px}
.drop-box span{color:var(--muted);line-height:1.6;font-size:14.5px}
@media(max-width:860px){
  .app{grid-template-columns:1fr}
  .sidebar{position:fixed;inset:0 auto 0 0;width:min(88vw,320px);z-index:70;
    transform:translateX(-105%);transition:transform .25s;background:#1b1b24}
  .sidebar.open{transform:none;box-shadow:var(--shadow)}
  .backdrop{display:block;position:fixed;inset:0;z-index:65;background:rgba(2,8,20,.6);
    opacity:0;pointer-events:none;transition:opacity .25s}
  .backdrop.show{opacity:1;pointer-events:auto}
  .menu-btn{display:none!important}
  .chat{padding:18px 14px 12px}
  .composer{padding:6px 10px 10px}
  .topbar{padding:10px 12px}
  .msg.user{max-width:92%}
  .empty h2{font-size:25px}
  .toolbar select{max-width:180px}
  .topbar .pill{display:none}
}

/* ---------- v4 reference design ---------- */
.search-box{display:flex;align-items:center;gap:8px;background:rgba(255,255,255,.05);
  border:1px solid var(--line);border-radius:12px;padding:0 12px}
.search-box input{flex:1;background:transparent;border:0;outline:none;padding:11px 0;font-size:14px;min-width:0}
.search-box input::placeholder{color:var(--muted)}
.kbd{font-size:11px;color:var(--muted);background:rgba(255,255,255,.08);
  border-radius:6px;padding:2px 7px;white-space:nowrap}
.nav-btn{display:flex;align-items:center;gap:11px;width:100%;text-align:left;
  padding:10px 12px;border-radius:11px;font-size:14px;color:var(--ink)}
.nav-btn:hover{background:rgba(255,255,255,.06)}
.nav-btn .kbd{margin-left:auto}
.nav-btn[aria-expanded="true"]{background:rgba(139,92,246,.16)}
.side-panel{background:var(--panel2);border:1px solid var(--line);border-radius:14px;padding:12px}
.side-panel h3{margin:0 0 9px;font-size:13px}
.template-btn,.discover-btn{display:block;width:100%;text-align:left;background:rgba(255,255,255,.05);
  border:1px solid var(--line);border-radius:11px;padding:9px 12px;font-size:13.5px;margin-top:7px;line-height:1.4}
.template-btn:hover,.discover-btn:hover{border-color:var(--purple)}
.template-btn small,.discover-btn small{display:block;color:var(--muted);font-size:12px;margin-top:2px}
.profile{display:flex;align-items:center;gap:11px;padding:12px 6px 2px;
  border-top:1px solid var(--line);margin-top:auto}
.profile .avatar-l{width:38px;height:38px;border-radius:50%;flex:0 0 auto;display:grid;place-items:center;
  background:linear-gradient(140deg,#7c3aed,#a855f7);color:#fff;font-weight:800}
.profile strong{display:block;font-size:14px}
.profile small{color:var(--muted);font-size:12px}
.msg.bot .bot-col{background:#2b2b38;border:1px solid var(--line);
  border-radius:18px;border-bottom-left-radius:7px;padding:14px 17px;max-width:88%}
.route-chip{display:inline-flex;gap:6px;align-items:center;background:rgba(139,92,246,.16);
  color:#d6c6ff;border:1px solid rgba(139,92,246,.4);border-radius:999px;
  padding:3px 11px;font-size:12px;font-weight:700}
.badge.chat{background:rgba(139,92,246,.2);color:#d6c6ff}
.badge.general{background:rgba(255,180,0,.16);color:#ffd28a}
.model-pill{flex:0 0 auto;display:inline-flex;align-items:center;gap:6px;
  background:linear-gradient(120deg,#7c3aed,#a855f7);color:#fff;font-weight:750;
  font-size:13px;border-radius:999px;padding:8px 14px}
.model-pill:hover{filter:brightness(1.12)}
.chat-row .chat-ico{flex:0 0 auto;color:var(--muted);font-size:13px}
.toolbar{margin:0 2px 4px}
/* v5: code blocks + CodeMind-1B accent */
.code-block{background:#0d1117;border:1px solid var(--line);border-radius:12px;
  margin:10px 0;overflow:hidden}
.code-head{display:flex;align-items:center;justify-content:space-between;gap:10px;
  padding:7px 12px;background:rgba(255,255,255,.06);border-bottom:1px solid var(--line)}
.code-lang{font-size:11.5px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:#7ee2a8}
.copy-code{font-size:12px;font-weight:700;color:var(--muted);border:1px solid var(--line);
  border-radius:8px;padding:4px 10px;background:rgba(255,255,255,.05)}
.copy-code:hover{color:var(--ink);border-color:#2ea043}
.code-block pre{margin:0;padding:13px 14px;overflow-x:auto;background:transparent;
  border:0;border-radius:0;white-space:pre;font-family:ui-monospace,SFMono-Regular,
  Menlo,Consolas,"Liberation Mono",monospace;font-size:13.5px;line-height:1.55}
.code-block code{background:transparent;padding:0;font-size:13.5px}
.tok-kw{color:#ff7b72;font-weight:600}.tok-str{color:#a5d6ff}
.tok-com{color:#8b949e;font-style:italic}.tok-num{color:#79c0ff}
.tok-fn{color:#d2a8ff}
.badge.codemind{background:rgba(46,160,67,.22);color:#7ee2a8}
.badge.visionmind{background:rgba(219,112,147,.20);color:#f2a7c3}
.badge.truth{background:rgba(46,160,67,.18);color:#7ee2a8}
.badge.truth.low{background:rgba(255,180,0,.16);color:#ffd27e}
.tool-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.tool-grid textarea{width:100%;min-height:84px;background:var(--composer);color:var(--ink);
border:1px solid var(--line);border-radius:10px;padding:9px;font:inherit;font-size:13px}
.tool-out{font-size:13px;line-height:1.55;white-space:pre-wrap;word-break:break-word}
.flashcard{border:1px solid var(--line);border-radius:12px;padding:18px;min-height:90px;
display:flex;align-items:center;justify-content:center;text-align:center;cursor:pointer}
.cite-graph{margin-top:8px}.cite-node{cursor:pointer}
.privacy-on{color:#7ee2a8!important}
body.agent-visionmind{--purple:#db7093;--blue:#db7093}
.route-chip.autoswitch{background:rgba(46,160,67,.16);color:#7ee2a8;
  border-color:rgba(46,160,67,.45)}
body.agent-codemind{--purple:#2ea043;--blue:#2ea043;--blue2:#238636;--teal:#7ee2a8}
body.agent-codemind .model-pill{background:linear-gradient(120deg,#238636,#2ea043)}
body.agent-codemind .logo-mark{background:linear-gradient(140deg,#238636,#2ea043)}

/* ---------- v5.1 professional compact polish ---------- */
:root{--bg:#212121;--bg2:#212121;--panel:#2a2a2a;--panel2:#2a2a2a;
  --line:rgba(255,255,255,.10);--ink:#ececec;--muted:#a3a3a3;
  --teal:#c4b5fd;--blue:#7c6aae;--blue2:#6d5ca8;--radius:12px;
  --shadow:none;--composer:#2f2f2f;--purple:#a78bfa}
body{background:var(--bg)}
.app{grid-template-columns:272px 1fr}
.sidebar{padding:14px 12px 16px;gap:14px;background:#171717;backdrop-filter:none}
.logo{gap:9px}.logo-mark{width:34px;height:34px;border-radius:9px;background-size:cover;background-position:center;box-shadow:none}
.logo h1{font-size:17px;font-weight:650}.logo p{font-size:11px}
.btn{background:rgba(255,255,255,.08);border:1px solid var(--line);color:var(--ink);
  border-radius:9px;padding:8px 12px;font-weight:600;font-size:13.5px}
.btn:hover:not(:disabled){background:rgba(255,255,255,.12)}
.side-section h2{font-size:11px;color:var(--muted);letter-spacing:.07em}
.helper{font-size:11.5px;line-height:1.45}
.nav-btn{padding:8px 10px;border-radius:8px;font-size:13.5px}
.nav-btn[aria-expanded="true"]{background:rgba(255,255,255,.07)}
.chat-open{font-size:13px;padding:6px 2px}
.chat-row{border-radius:8px}.chat-row.active{background:rgba(255,255,255,.07);box-shadow:none}
.search-box{border-radius:9px;padding:0 10px}.search-box input{padding:9px 0;font-size:13.5px}
.quick button,.template-btn,.discover-btn{border-radius:9px;padding:8px 11px;font-size:13px}
.side-panel{border-radius:10px;padding:10px;background:transparent}
.profile .avatar-l{width:32px;height:32px;background:#4c3a75;font-size:13px}
.profile strong{font-size:13px}.footnote{font-size:11px}
.pill{padding:3px 9px;font-size:11.5px;font-weight:600;background:rgba(255,255,255,.06);
  color:var(--muted);border-color:var(--line)}
.topbar{padding:8px 16px;background:transparent;backdrop-filter:none;border-bottom:1px solid var(--line)}
.top-agent{display:flex;align-items:baseline;gap:8px;min-width:0}
.top-agent-name{font-size:13.5px;font-weight:650;white-space:nowrap}
.top-agent-sub{font-size:11.5px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.menu-btn{width:34px;height:34px;border-radius:8px}
.chat{padding:22px 20px 14px;gap:16px}.chat-inner{gap:16px}
.empty h2{font-size:26px;font-weight:650}
.card-btn{background:transparent;border-radius:12px;padding:13px;backdrop-filter:none;transition:border-color .15s}
.card-btn:hover{border-color:rgba(255,255,255,.28);transform:none}
.card-btn .ci{width:30px;height:30px;border-radius:8px;background:rgba(255,255,255,.06);color:var(--muted);margin-bottom:8px}
.card-btn strong{font-size:13.5px}.card-btn small{font-size:12px}
.chip{padding:5px 11px;font-size:12.5px;background:transparent}
.chip:hover{border-color:rgba(255,255,255,.3)}
.msg{font-size:15px;line-height:1.6}
.msg.user{background:#2f2f2f;color:var(--ink);border-radius:18px;border-bottom-right-radius:6px;
  padding:9px 14px;box-shadow:none}
.msg.bot{gap:10px}
.msg.bot .avatar{width:28px;height:28px;border-radius:8px;background:#4c3a75}
.msg.bot .avatar::before{left:8px;top:6px;width:11px;height:14px}
.msg.bot .avatar::after{right:4px;bottom:4px;width:8px;height:8px;border-width:2.5px}
.msg.bot .bot-col{background:transparent;border:0;border-radius:0;padding:2px 0;max-width:100%}
.msg.bot .bot-name{font-size:11.5px;font-weight:600;margin-bottom:3px}
.msg.bot .md code{background:rgba(255,255,255,.08);font-size:13px}
.msg.bot .md h3,.msg.bot .md h4{color:var(--ink);font-size:15px}
/* compact answer footer */
.meta{gap:5px;margin-top:8px;font-size:11px}
.badge,.route-chip{border-radius:999px;padding:1px 7px;font-size:11px;font-weight:600;
  line-height:1.5;background:rgba(255,255,255,.05);color:var(--muted);
  border:1px solid var(--line)}
.badge.ai,.badge.chat,.badge.general,.badge.extractive,.badge.codemind,
.route-chip.autoswitch{background:rgba(255,255,255,.05);color:var(--muted);border-color:var(--line)}
.badge.abstained,.badge.error{background:rgba(255,110,110,.08);color:#d99;border-color:rgba(255,110,110,.25)}
.meter{height:4px;min-width:70px;max-width:140px;background:rgba(255,255,255,.08)}
.meter>div{background:#8a8a8a}
.notice{margin-top:8px;font-size:12px;color:#cbb27a;background:transparent;
  border-color:rgba(255,180,0,.25);border-radius:8px;padding:6px 9px}
details.cites{margin-top:8px;padding-top:7px}
details.cites summary{font-size:12px;font-weight:600;color:var(--muted)}
.src,.chunk{font-size:12px;margin:5px 0}
.answer-actions{display:flex;gap:4px;flex-wrap:wrap;align-items:center;margin-top:7px}
.answer-actions button{height:26px;min-width:26px;border-radius:7px;display:inline-flex;
  align-items:center;justify-content:center;gap:5px;padding:0 7px;font-size:11.5px;
  color:var(--muted);background:transparent;border:1px solid transparent}
.answer-actions button:hover{color:var(--ink);background:rgba(255,255,255,.06)}
.answer-actions button[aria-pressed="true"]{background:rgba(255,255,255,.10);color:var(--ink)}
.followups{gap:5px;margin-top:7px}
.followups .chip{padding:3px 9px;font-size:11.5px;color:var(--muted)}
.followups .chip:hover{color:var(--ink)}
.gallery{gap:8px;margin-top:10px}.gallery figure{border-radius:10px;background:transparent}
/* composer with in-field model chooser */
.composer{background:transparent;padding:6px 20px 12px}
.composer-box{display:flex;flex-direction:column;align-items:stretch;gap:2px;
  background:var(--composer);border:1px solid var(--line);border-radius:18px;
  padding:8px 8px 6px;box-shadow:none;position:relative}
.composer-box:focus-within{border-color:rgba(255,255,255,.28)}
#q{width:100%;flex:0 1 auto;padding:2px 6px 4px;font-size:15.5px;
  min-height:26px;max-height:180px;overflow-y:auto}
.composer-row{display:flex;flex-direction:row;flex-wrap:nowrap;align-items:center;
  gap:5px;width:100%;min-height:32px}
.composer-row>*{flex:0 0 auto}
.composer-spacer{flex:1 1 auto;min-width:8px}
.icon-btn{width:32px;height:32px;font-size:19px;flex:0 0 auto}
.icon-btn:hover:not(:disabled){background:rgba(255,255,255,.08)}
#send-btn{width:32px;height:32px;flex:0 0 auto;background:#ececec;color:#171717}
#send-btn:disabled{opacity:.3}
.model-wrap{position:relative;flex:0 1 auto;min-width:0}
.model-pill{background:rgba(255,255,255,.06);border:1px solid var(--line);color:var(--ink);
  font-weight:600;font-size:12.5px;border-radius:999px;padding:5px 11px;white-space:nowrap;
  max-width:100%;overflow:hidden;text-overflow:ellipsis}
.model-pill:hover{background:rgba(255,255,255,.10);filter:none}
body.agent-codemind .model-pill{background:rgba(46,160,67,.14);border-color:rgba(46,160,67,.45);color:#9fd8ae}
body.agent-codemind .logo-mark{background:#2c5c38}
#model-menu{top:auto;bottom:calc(100% + 8px);left:0;width:min(320px,86vw);
  background:#2a2a2a;border-radius:12px;box-shadow:0 10px 34px rgba(0,0,0,.45);padding:6px}
#attach-menu{bottom:calc(100% + 8px);background:#2a2a2a;border-radius:12px;
  box-shadow:0 10px 34px rgba(0,0,0,.45)}
.menu-item{padding:9px 10px;border-radius:9px;font-size:13.5px}
.menu-item .mi-icon{width:30px;height:30px;border-radius:8px;background:rgba(255,255,255,.06);color:var(--muted)}
.menu-item .mi-sub{font-size:12px}
.badge-soon{background:rgba(255,255,255,.08);color:var(--muted);border-color:var(--line);font-size:10px}
.auto-toggle{display:inline-flex;align-items:center;gap:7px;font-size:12.5px;
  color:var(--muted);cursor:pointer;padding:4px 2px;white-space:nowrap;flex:0 0 auto}
.switch-small{width:34px;height:20px}
.switch-small .track::after{left:2px;top:2px;width:14px;height:14px;background:#bdbdbd}
.switch-small input:checked+.track{background:#6d5ca8}
.switch-small input:checked+.track::after{transform:translateX(14px);background:#fff}
.hint{font-size:11.5px;margin-top:7px}
.code-block{border-radius:10px}.code-head{padding:6px 10px}
@media(max-width:860px){
  .composer{padding:6px 10px 10px}
  .top-agent-sub{display:none}
  #mic-btn{display:none}
  .model-pill{max-width:42vw;overflow:hidden;text-overflow:ellipsis}
  .auto-toggle{gap:5px}
}
@media(max-width:480px){
  .composer-row{flex-wrap:wrap;row-gap:2px}
  .composer-spacer{display:none}
  .model-pill{max-width:52vw}
  .auto-toggle{margin-left:auto}
  #auto-label{display:none}
}

/* ---------- v6 dark dashboard shell ---------- */
.dash-nav{display:flex;flex-direction:column;gap:2px}
.dash-nav .nav-btn{font-size:13.5px}
.dash-nav .nav-btn.active{background:rgba(167,139,250,.16);color:#fff}
.dash-nav .nav-ico{width:18px;text-align:center;flex:0 0 auto;color:var(--muted)}
.dash-nav .nav-btn.active .nav-ico{color:var(--purple)}
.usage-card{margin-top:auto;border:1px solid var(--line);border-radius:12px;padding:11px 12px;background:rgba(255,255,255,.03)}
.usage-card strong{font-size:13px;display:block}
.usage-card small{color:var(--muted);font-size:12px;line-height:1.5;display:block;margin-top:3px}
.usage-card .row{margin-top:8px}
.profile{flex-wrap:wrap;margin-top:0}
.profile .profile-main{flex:1;min-width:0}
.profile .profile-main strong,.profile .profile-main small{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.top-search{position:relative;flex:1 1 280px;max-width:460px}
.top-search .search-box{width:100%}
.search-results{position:absolute;top:calc(100% + 6px);left:0;right:0;z-index:80;background:#2a2a2a;
  border:1px solid var(--line);border-radius:12px;box-shadow:0 12px 36px rgba(0,0,0,.5);padding:6px;max-height:340px;overflow-y:auto}
.search-results button{display:flex;gap:9px;width:100%;text-align:left;padding:8px 10px;border-radius:8px;font-size:13px;align-items:baseline}
.search-results button:hover{background:rgba(255,255,255,.07)}
.search-results .sr-kind{color:var(--purple);font-size:11px;font-weight:700;text-transform:uppercase;flex:0 0 auto}
.search-results .sr-empty{color:var(--muted);font-size:13px;padding:9px 10px}
.view{flex:1;overflow-y:auto;padding:22px 20px}
.view-inner{max-width:1120px;margin:0 auto}
.view h2.view-title{font-size:20px;margin:0 0 4px;font-weight:650}
.view .view-sub{color:var(--muted);font-size:13px;margin:0 0 16px;line-height:1.55}
.home-grid{display:grid;grid-template-columns:minmax(0,1fr);gap:18px;align-items:start}
/* v10.2: right options hidden as side panel drawer by default */
.home-grid{grid-template-columns:minmax(0,1fr)}
.right-panel{position:fixed;top:0;right:0;height:100dvh;width:min(340px,92vw);z-index:90;
 background:var(--bg2,#212121);border-left:1px solid var(--line);padding:16px 14px 24px;
 overflow-y:auto;transform:translateX(105%);transition:transform .25s ease;
 box-shadow:-18px 0 40px rgba(0,0,0,.45)}
.right-panel.open{transform:translateX(0)}
.right-panel-backdrop{position:fixed;inset:0;z-index:89;background:rgba(0,0,0,.5)}
.right-panel-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.right-panel-head strong{font-size:14px}
@media(max-width:640px){.right-panel{width:min(320px,94vw)}}

.hero{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:16px;
  padding:24px 24px 20px;background:linear-gradient(135deg,rgba(124,58,237,.20),rgba(255,255,255,.02) 55%)}
.hero-orb{position:absolute;right:-50px;top:-70px;width:220px;height:220px;border-radius:50%;
  background:radial-gradient(circle at 35% 35%,rgba(196,181,253,.55),rgba(124,58,237,.28) 55%,transparent 72%);pointer-events:none}
.hero h2{font-size:25px;margin:0 0 6px;font-weight:700;position:relative}
.hero p{color:var(--muted);margin:0;font-size:14px;line-height:1.6;position:relative;max-width:560px}
.feature-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:11px;margin-top:14px}
.dash-card{border:1px solid var(--line);border-radius:14px;padding:15px;background:rgba(255,255,255,.02)}
.dash-card h3{margin:0 0 10px;font-size:14px;font-weight:650}
.dash-card .helper{margin:0 0 8px}
.activity-list,.list-rows{display:flex;flex-direction:column;gap:6px}
.list-row{display:flex;align-items:center;gap:10px;border:1px solid var(--line);border-radius:11px;
  padding:10px 12px;font-size:13.5px;background:rgba(255,255,255,.02);text-align:left;width:100%}
button.list-row:hover{border-color:rgba(255,255,255,.3)}
.list-row .lr-main{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.list-row small{color:var(--muted);white-space:nowrap;font-size:12px}
.list-row .lr-kind{color:var(--purple);font-size:11px;font-weight:700;text-transform:uppercase;flex:0 0 auto}
.model-radio{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:11px;
  padding:10px 12px;margin-top:8px;cursor:pointer;font-size:13.5px}
.model-radio:hover{border-color:rgba(255,255,255,.3)}
.model-radio input{margin-top:3px;accent-color:var(--purple)}
.model-radio small{display:block;color:var(--muted);font-size:12px;margin-top:2px;line-height:1.45}
.rec-badge{font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:.04em;color:#c4b5fd;
  border:1px solid rgba(167,139,250,.5);border-radius:999px;padding:1px 7px;margin-left:6px}
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:9px}
.stat-box{border:1px solid var(--line);border-radius:11px;padding:10px 12px}
.stat-box strong{font-size:19px;display:block;font-weight:700}
.stat-box small{color:var(--muted);font-size:11.5px}
.composer-chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 2px 0;justify-content:center}
.composer-chips .chip{font-size:12px;padding:4px 11px}
.composer-chips .chip[aria-pressed="true"]{background:rgba(167,139,250,.18);border-color:rgba(167,139,250,.55);color:#e9e2ff}
.composer-chips .chip:disabled{opacity:.45;cursor:not-allowed}
.modal-overlay{position:fixed;inset:0;z-index:100;background:rgba(0,0,0,.62);display:grid;place-items:center;padding:18px}
.modal{width:min(400px,94vw);background:#262626;border:1px solid var(--line);border-radius:16px;padding:22px}
.modal h2{margin:0 0 4px;font-size:19px}
.modal .helper{margin:0 0 12px}
.auth-tabs{display:flex;gap:6px;margin-bottom:14px}
.auth-tabs button{flex:1;padding:8px;border-radius:9px;border:1px solid var(--line);font-weight:650;font-size:13.5px;color:var(--muted)}
.auth-tabs button[aria-pressed="true"]{background:rgba(167,139,250,.18);color:#fff;border-color:rgba(167,139,250,.5)}
.modal label.f{margin-top:10px}
.modal input{width:100%;background:rgba(0,0,0,.35);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:14px}
.auth-error{color:#ffb3b3;font-size:13px;line-height:1.5;margin:10px 0 0;white-space:pre-wrap}
.auth-error:empty{display:none}
.modal .btn{width:100%;margin-top:16px}
.modal-close{float:right;color:var(--muted);font-size:18px;width:30px;height:30px;border-radius:8px}
.modal-close:hover{background:rgba(255,255,255,.08);color:var(--ink)}
.settings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;align-items:start}
.memory-add{display:flex;gap:7px;margin-top:9px}
.memory-add input{flex:1;min-width:0;background:rgba(0,0,0,.35);border:1px solid var(--line);border-radius:9px;padding:8px 11px;font-size:13.5px}
.project-group h3{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted);margin:16px 0 8px}
.gallery figcaption .img-kind{font-weight:800;text-transform:uppercase;font-size:10px;letter-spacing:.05em;color:var(--purple)}
.gallery figcaption a.dl{display:inline-block;margin-top:4px;font-weight:650}
/* v8 VS Code-style code + ResearchMind */
.badge.researchmind{background:rgba(56,189,248,.16);color:#7dd3fc}
body.agent-researchmind{--purple:#38bdf8;--blue:#0284c7;--teal:#7dd3fc}
body.agent-researchmind .model-pill{background:rgba(56,189,248,.14);border-color:rgba(56,189,248,.45);color:#bae6fd}
.code-block{background:#1e1e1e;border:1px solid #3c3c3c;border-radius:8px;overflow:hidden}
.code-head{background:#252526;border-bottom:1px solid #3c3c3c;padding:0 8px 0 0;min-height:34px}
.code-tab{display:inline-flex;align-items:center;gap:7px;background:#1e1e1e;color:#e8e8e8;
  padding:8px 12px;font-size:12px;border-right:1px solid #3c3c3c;border-top:2px solid #007acc}
.code-lang{color:#9cdcfe;text-transform:none;letter-spacing:0}
.code-actions{display:inline-flex;gap:4px;align-items:center;margin-left:auto}
.code-actions button{font-size:11.5px;color:#cccccc;border:1px solid transparent;border-radius:5px;padding:3px 8px}
.code-actions button:hover{background:#3c3c3c;color:#fff}
.code-scroll{display:flex;overflow:auto;background:#1e1e1e}
.code-lines{flex:0 0 auto;text-align:right;padding:12px 10px 12px 14px;color:#858585;
  font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px;line-height:1.55;
  user-select:none;border-right:1px solid #333}
.code-block pre{flex:1 1 auto;padding:12px 14px;color:#d4d4d4;font-size:13px;line-height:1.55}
.code-block.wrap pre{white-space:pre-wrap;word-break:break-word}
.code-block .tok-kw{color:#569cd6;font-weight:600}
.code-block .tok-str{color:#ce9178}
.code-block .tok-com{color:#6a9955;font-style:italic}
.code-block .tok-num{color:#b5cea8}
.code-block .tok-fn{color:#dcdcaa}
.code-block .tok-type{color:#4ec9b0}
.code-block .tok-var{color:#9cdcfe}
.code-block .tok-op{color:#d4d4d4}
.code-diff-add{background:rgba(46,160,67,.18);display:block}
.code-diff-del{background:rgba(248,81,73,.18);display:block}
.code-preview{width:100%;height:280px;border:0;border-top:1px solid #3c3c3c;background:#fff}
.decision-chip{font-size:11px;color:var(--muted)}
/* v9 Trust Panel, personalization, Agent Team, Compare, doc actions */
.trust-panel{margin-top:8px;border:1px solid var(--line);border-radius:11px;padding:8px 11px;background:rgba(255,255,255,.03)}
.trust-panel .trust-head{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;font-weight:700}
.trust-panel .trust-metrics{display:grid;gap:2px;margin-top:6px;font-size:12px}.trust-metric{display:flex;gap:6px;align-items:baseline;flex-wrap:wrap}.tm-mark{flex:0 0 auto;min-width:56px;white-space:nowrap;text-align:left}.tm-pass{color:#7ee2a8}.tm-fail{color:#ff9c9c}.tm-unknown{color:#9aa3b2}.tm-label{min-width:120px;font-weight:600}.tm-detail{opacity:.85}.trust-how{margin-top:6px;font-size:12px;opacity:.9}
.trust-verdict{color:var(--muted);font-size:12px;margin-top:3px;line-height:1.45}
.trust-panel.level-high{border-color:rgba(46,160,67,.45)}
.trust-panel.level-medium{border-color:rgba(255,180,0,.4)}
.trust-panel.level-low{border-color:rgba(248,81,73,.45)}
.trust-panel.level-honest{border-color:rgba(56,189,248,.45)}
.msg.bot .bot-name{display:none}
.reply-more{margin-top:6px;font-size:12.5px;color:var(--muted)}.reply-more>summary{cursor:pointer;list-style:none;display:inline-flex;padding:4px 8px;border-radius:8px}.reply-more>summary::-webkit-details-marker{display:none}.reply-more>summary:hover{background:rgba(255,255,255,.06);color:var(--ink)}.reply-more[open]>summary{margin-bottom:4px}
.personal-banner{margin-top:8px;font-size:12px;color:#c4b5fd;border:1px solid rgba(167,139,250,.35);border-radius:999px;padding:4px 11px;display:inline-block}
.team-steps{display:grid;gap:9px;margin-top:10px}
.team-step{border:1px solid var(--line);border-radius:11px;padding:10px 12px}
.team-step h4{margin:0 0 5px;font-size:13px}
.team-step .step-status{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.compare-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;margin-top:10px}
.compare-card{border:1px solid var(--line);border-radius:11px;padding:11px 13px}
.compare-card.best{border-color:rgba(46,160,67,.55)}
.doc-actions{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.lang-select{max-width:150px}
body.light{--bg:#f4f2fa;--bg2:#f4f2fa;--panel:#fff;--panel2:#fff;--line:rgba(30,20,60,.14);
  --ink:#211d33;--muted:#5f5a75;--teal:#6d28d9;--composer:#fff;--purple:#7c3aed}
body.light .sidebar{background:#ece8f7}
body.light .search-results,body.light .modal,body.light #model-menu,body.light #attach-menu{background:#fff}
body.light select,body.light input[type=text],body.light textarea{background:#fff}
body.light .msg.user{background:#e6defc;color:var(--ink)}
body.light .dash-nav .nav-btn.active{color:var(--ink)}
body.light .modal input,body.light .memory-add input{background:#fff}
body.light .code-block{color:#ececec}
@media(max-width:1080px){.home-grid{grid-template-columns:1fr}}
@media(max-width:640px){.top-agent{display:none}}
@media(max-width:860px){
  .view{padding:16px 13px}
  .top-search{max-width:none}
  #upload-doc-btn .up-label{display:none}
  .hero{padding:18px}
}

/* ---------- v10 declutter + audit fixes ---------- */
:root{--s1:4px;--s2:8px;--s3:12px;--s4:16px;--s5:24px;--r:12px}
html,body{overflow-x:hidden}
.sidebar{gap:var(--s3)}
.logo p{line-height:1.4}
.dash-nav{gap:1px}
.nav-btn{min-height:36px}
.side-section h2{margin-bottom:2px}
#chats-helper{display:none} /* helper text was noise; title/aria remain */
.chat-list{max-height:38dvh;overflow-y:auto}
.usage-card{padding:9px 11px}
.footnote{font-size:10.5px;line-height:1.45}
.view{padding:var(--s5) 20px}
.view-inner{max-width:1080px}
.hero{padding:20px 22px}
.hero h2{font-size:23px}
.feature-grid{grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));gap:10px}
.card-btn{min-height:104px;display:flex;flex-direction:column}
.dash-card{padding:14px}
.model-radio{padding:8px 11px;margin-top:6px}
.stat-box{padding:8px 11px}.stat-box strong{font-size:17px}
.tool-grid{grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))}
.settings-grid{grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))}
.list-row{flex-wrap:wrap}
.list-row .lr-main{flex:1 1 140px}
.composer-chips{flex-wrap:nowrap;overflow-x:auto;justify-content:flex-start;
  padding:2px 2px 6px;scrollbar-width:none}
.composer-chips::-webkit-scrollbar{display:none}
.composer-chips .chip{flex:0 0 auto;min-height:30px}
.toolbar{flex-wrap:wrap;gap:6px 12px;margin:0 2px 6px;font-size:12.5px}
#model-menu{width:min(320px,calc(100vw - 24px))}
.code-head{flex-wrap:wrap}
.gallery{grid-template-columns:repeat(auto-fill,minmax(min(170px,100%),1fr))}
.toast{position:fixed;left:50%;transform:translateX(-50%);bottom:76px;z-index:120;
  max-width:min(520px,92vw);background:#2a2a2a;color:var(--ink);
  border:1px solid var(--line);border-radius:12px;padding:10px 14px;font-size:13px;
  line-height:1.45;box-shadow:0 12px 36px rgba(0,0,0,.5);text-align:center}
.toast.err{border-color:rgba(255,122,122,.55)}
.toast.ok{border-color:rgba(46,160,67,.55)}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.menu-btn{display:none}
.sidebar-close{display:none}
@media(max-width:860px){
  .menu-btn{display:grid!important;place-items:center;width:38px;height:38px;flex:0 0 auto;
    border-radius:9px;border:1px solid var(--line);background:rgba(255,255,255,.06);font-size:17px}
  .sidebar-close{display:grid;place-items:center;margin-left:auto;width:34px;height:34px;
    border-radius:8px;color:var(--muted);font-size:17px}
  .sidebar{visibility:hidden;transition:transform .25s,visibility .25s}
  .sidebar.open{visibility:visible}
  .main{padding-bottom:calc(58px + env(safe-area-inset-bottom))}
  .topbar{gap:8px;padding:8px 10px}
  .top-search{flex:1 1 auto;min-width:0}
  .top-search .kbd{display:none}
  #upload-doc-btn{padding:8px 10px}
  .icon-btn,#send-btn{width:38px;height:38px}
  .answer-actions button{min-height:32px}
  .chat-del{width:34px;height:34px}
  .view{padding:16px 12px}
  .hero h2{font-size:21px}
  .drop-box{padding:34px 22px}
  .toast{bottom:calc(70px + env(safe-area-inset-bottom))}
}
@media(max-width:480px){
  .feature-grid{grid-template-columns:1fr 1fr}
  .card-btn{min-height:0;padding:11px}
  .cards{grid-template-columns:1fr 1fr}
  .empty h2{font-size:23px}
  .hint{font-size:11px}
}
body.light .mobile-nav{background:#ece8f7}
body.light .chunk{background:#f1edfb;color:var(--ink)}
body.light .msg.bot .md pre{background:#f1edfb;color:var(--ink)}
body.light .msg.bot .md code{background:rgba(30,20,60,.08)}
body.light .toast{background:#fff}
body.light .menu-btn{background:rgba(30,20,60,.06)}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}
}

/* ---------- v11 minimal composer, image placeholder, source cards ---------- */
#more-tools-card .toolbar{flex-wrap:wrap;margin:10px 0 4px}
#more-tools-card .composer-chips{flex-wrap:wrap;overflow:visible;justify-content:flex-start;margin-top:12px}
#more-tools-card .auto-toggle{margin-top:6px}

/* v15.7 research visuals */
.research-card{margin:2px 0 14px}
.research-plan{font-size:16px;line-height:1.55;margin:0 0 14px}
.research-stage{display:flex;align-items:center;gap:9px;color:var(--muted);font-size:14.5px;margin:0 0 10px}
.research-spinner{width:17px;height:17px;border-radius:50%;border:2px solid rgba(125,211,252,.25);border-top-color:#7dd3fc;animation:research-spin .8s linear infinite;flex:0 0 auto}
@keyframes research-spin{to{transform:rotate(360deg)}}
@media(prefers-reduced-motion:reduce){.research-spinner{animation:none}}
.research-chips{display:flex;flex-wrap:wrap;gap:7px;border-left:2px solid rgba(255,255,255,.14);padding-left:14px;margin-left:7px}
body.light .research-chips{border-left-color:rgba(0,0,0,.14)}
.research-chip{display:inline-flex;align-items:center;gap:7px;max-width:100%;padding:6px 12px;border-radius:99px;background:rgba(255,255,255,.07);color:inherit;text-decoration:none;font-size:13.5px}
body.light .research-chip{background:rgba(0,0,0,.06)}
.research-chip:hover{background:rgba(255,255,255,.13)}
.research-chip img{width:16px;height:16px;border-radius:50%;object-fit:contain;flex:0 0 auto}
.research-chip .rc-fallback{width:16px;height:16px;border-radius:50%;background:var(--blue,#2563eb);color:#fff;font-size:10px;display:inline-flex;align-items:center;justify-content:center;flex:0 0 auto}
.research-chip span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
button.research-chip{border:0;cursor:pointer;font:inherit}
.research-stages{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:12.5px;margin-top:10px}
.research-stages .active{color:#7dd3fc;font-weight:600}
.research-stages .done{opacity:.75}
sup.cite a{color:#7dd3fc;text-decoration:none}

.bot-status{display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--muted);margin:2px 0 8px}
.bot-status::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--purple);flex:0 0 auto;animation:blink 1.1s infinite}
.image-placeholder{max-width:520px;border:1px solid var(--line);border-radius:16px;overflow:hidden;margin:4px 0 10px;background:rgba(255,255,255,.03)}
.image-placeholder .ip-shimmer{height:190px;background:linear-gradient(110deg,rgba(167,139,250,.10) 30%,rgba(167,139,250,.38) 50%,rgba(56,189,248,.14) 70%);background-size:220% 100%;animation:ip-shimmer 1.6s linear infinite;display:grid;place-items:center;color:var(--muted);font-size:13px}
@keyframes ip-shimmer{from{background-position:180% 0}to{background-position:-40% 0}}
.image-placeholder .ip-body{padding:12px 14px 13px}
.image-placeholder .ip-title{font-weight:650;font-size:14px}
.image-placeholder .ip-prompt{color:var(--muted);font-size:12.5px;line-height:1.45;margin-top:3px;word-break:break-word}
.image-placeholder .ip-track{height:6px;border-radius:99px;background:rgba(255,255,255,.10);overflow:hidden;margin-top:11px}
.image-placeholder .ip-fill{height:100%;width:4%;border-radius:99px;background:linear-gradient(90deg,var(--purple),#38bdf8);transition:width .45s ease}
.image-placeholder .ip-row{display:flex;justify-content:space-between;gap:10px;font-size:12px;color:var(--muted);margin-top:7px}
.source-cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(220px,100%),1fr));gap:8px;margin-top:9px}
.source-card{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:rgba(255,255,255,.03);min-width:0}
.source-card:hover{border-color:rgba(255,255,255,.28)}
.source-num{flex:0 0 auto;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;background:rgba(167,139,250,.18);color:#d6c6ff;font-size:11.5px;font-weight:750}
.source-main{flex:1;min-width:0}
.source-title{font-size:13px;font-weight:650;line-height:1.4;word-break:break-word}
.source-domain{font-size:11.5px;color:var(--muted);margin-top:2px;word-break:break-word}
.source-open{font-size:12px;font-weight:650;display:inline-block;margin-top:5px}
body.light .source-num{color:#6d28d9}
@media(max-width:860px){#mic-btn{display:grid}}
@media(max-width:480px){.composer-row{flex-wrap:nowrap}.composer-spacer{display:block}.model-pill{max-width:40vw}}
@media(prefers-reduced-motion:reduce){.image-placeholder .ip-shimmer,.bot-status::before{animation:none!important}}

/* ===== v12 premium minimal studio workspace ===== */
body{background:linear-gradient(160deg,#14141b,#191922 65%,#1b1b26)}
body.light{background:linear-gradient(160deg,#f6f6f8,#ececf1)}
.sidebar{background:rgba(20,20,27,.96)}
.dash-card,.card-btn{border-radius:14px;box-shadow:none}
.hero-orb{opacity:.35}
.nav-group-label{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);margin:14px 6px 6px;font-weight:700}
.studio-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(260px,100%),1fr));gap:14px}
.studio-card{border:1px solid var(--line);border-radius:14px;padding:16px;background:rgba(255,255,255,.03)}
body.light .studio-card{background:rgba(0,0,0,.03)}
.studio-card h3{margin:0 0 6px;font-size:16px}
.studio-card textarea{width:100%;min-height:84px;border-radius:10px;padding:10px;background:rgba(0,0,0,.18);border:1px solid var(--line);resize:vertical}
body.light .studio-card textarea{background:#fff}
.studio-card select{width:100%;margin:8px 0;padding:9px;border-radius:10px;background:rgba(0,0,0,.18);border:1px solid var(--line)}
.soon-card{opacity:.72}
.chat-pin{flex:0 0 auto;padding:4px 6px;border-radius:8px;color:var(--muted)}
.chat-pin.pinned{color:#f5c542}
.chat-row.pinned-row{border-color:rgba(245,197,66,.35)}
/* model selector on the RIGHT side of the composer (v12) */
.composer-row #attach-btn{order:1}
.composer-row .composer-spacer{order:2}
.composer-row .model-wrap{order:3;margin-left:auto}
.composer-row #mic-btn{order:4}
.composer-row #stop-btn{order:5}
.composer-row #send-btn{order:6}
#stop-btn{width:32px;height:32px;border-radius:50%;background:#e5484d;color:#fff;display:grid;place-items:center;flex:0 0 auto}
#stop-btn[hidden]{display:none!important}
@media(max-width:480px){.model-pill{max-width:34vw}}

/* v13 compact images, feedback, A/B */
.gallery{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.gallery figure{width:92px;border-radius:9px;cursor:zoom-in}
.gallery img{height:64px}
.gallery figcaption{padding:4px 6px;font-size:10px;line-height:1.3}
.gallery figcaption strong{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600}
.gallery .img-credit{display:none}
.gallery figure.expanded{width:min(420px,100%);cursor:zoom-out}
.gallery figure.expanded img{height:auto;max-height:340px;object-fit:contain}
.gallery figure.expanded .img-credit{display:block}
.answer-actions{gap:2px;margin-top:5px}
.answer-actions button{height:24px;min-width:24px;font-size:11.5px;padding:2px 7px}
.feedback-reasons{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px;align-items:center}
.feedback-reasons .fr-label{font-size:11.5px;color:var(--muted)}
.feedback-reasons button{font-size:11.5px;border:1px solid var(--line);border-radius:999px;padding:3px 9px;color:var(--muted)}
.feedback-reasons button:hover{color:var(--ink)}
.ab-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px}
@media(max-width:640px){.ab-grid{grid-template-columns:1fr}}
.ab-card{border:1px solid var(--line);border-radius:11px;padding:11px 13px}
.ab-card.chosen{border-color:rgba(46,160,67,.6)}
.ab-card h4{margin:0 0 6px;font-size:12px;color:var(--muted)}
.ab-choose{margin-top:8px;font-size:12px;border:1px solid var(--line);border-radius:999px;padding:5px 12px}
.trust-panel{padding:6px 10px}
.meta{gap:5px}

/* ===== UI polish: a11y, 360px, touch, contrast (append-only overrides) ===== */
.skip-link{position:absolute;left:12px;top:-60px;z-index:200;background:#fff;color:#211d33;
  padding:10px 16px;border-radius:10px;font-weight:700;transition:top .15s}
.skip-link:focus{top:12px}
:focus-visible{outline:3px solid var(--teal);outline-offset:2px}
.composer-box:focus-within{border-color:var(--teal);box-shadow:0 0 0 2px rgba(183,156,255,.45)}
#q:focus-visible,.search-box input:focus-visible,.top-search input:focus-visible{outline:none}
.search-box:focus-within,.top-search:focus-within{border-color:var(--teal);box-shadow:0 0 0 2px rgba(183,156,255,.4)}
/* touch targets >=36px (40px primary composer controls) */
.icon-btn,#send-btn,#stop-btn{width:40px;height:40px}
.answer-actions button{height:auto;min-height:36px;min-width:36px;padding:6px 10px}
.actions button,.feedback-reasons button,.ab-choose,.followups .chip{min-height:36px}
.composer-chips .chip{min-height:36px}
.chat-del,.chat-pin{min-width:36px;min-height:36px}
.code-actions button,.copy-code{min-height:32px;padding:5px 10px}
.mobile-nav button{min-height:48px}
.nav-btn{min-height:40px}
.chip{min-height:36px}
/* contrast: white text needs the darker end of the user-bubble gradient */
.msg.user{background:linear-gradient(120deg,#6d28d9,#9333ea)}
body.light .status.ok{color:#047857}
body.light .status.err{color:#b91c1c}
body.light .pill{color:#065f46;background:rgba(4,120,87,.12);border-color:rgba(4,120,87,.4)}
body.light .pill.off{color:var(--muted);background:rgba(30,20,60,.06)}
body.light .badge.extractive{color:#065f46}
body.light .badge.ai{color:#1d4ed8}
body.light .badge.abstained,body.light .badge.error{color:#b91c1c}
body.light .notice{color:#92400e;background:rgba(217,119,6,.12);border-color:rgba(217,119,6,.45)}
body.light .lang button[aria-pressed="true"]{color:#065f46}
body.light .chat-row.active{background:rgba(109,40,217,.12);box-shadow:inset 0 0 0 1px rgba(109,40,217,.35)}
body.light .tm-pass{color:#047857}body.light .tm-fail{color:#b91c1c}body.light .tm-unknown{color:#5f5a75}
body.light .source-num{color:#5b21b6}
/* 360px: nothing may force horizontal scroll */
img,video,canvas,table,pre{max-width:100%}
.msg,.md,.chunk,.source-title,.doc{overflow-wrap:anywhere}
.compare-grid{grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr))}
.menu{width:min(340px,calc(100vw - 16px))}
.toolbar select{max-width:100%}
.trust-metric{flex-wrap:wrap}.tm-label{min-width:0}
.doc small{white-space:normal}
.composer{padding-bottom:calc(12px + env(safe-area-inset-bottom))}
@media(max-width:860px){
  /* Later .app{grid-template-columns:272px 1fr} beat the mobile rule,
     squeezing main to 272px on a 360px phone (sidebar is fixed there). */
  .app{grid-template-columns:minmax(0,1fr)}
  .main{width:100%;min-width:0}
}
@media(max-width:480px){
  .cards,.feature-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .card-btn{min-width:0}
  .chat{padding:16px 12px 12px}
  .msg.user{max-width:92%}
  .msg.bot{gap:9px}
  .composer{padding-left:10px;padding-right:10px}
  .hint{text-align:left}
  .empty{margin-top:2vh}
  .gallery figure{max-width:100%}
  /* 360px topbar: search lives in the sidebar; a 40px search box is
     unusable and squeezes Models/theme/upload. */
  .top-search{display:none}
  .topbar{justify-content:flex-end}
  .topbar .menu-btn{margin-right:auto}
  #right-panel-toggle{white-space:nowrap}
  .model-wrap{max-width:40vw}
  .model-pill{display:block;width:100%;max-width:100%;font-size:12px;padding:5px 9px}
  .composer-row{gap:3px}
}
@media(forced-colors:active){
  :focus-visible{outline:3px solid Highlight}
  .btn,#send-btn,.msg.user{forced-color-adjust:none}
  .card-btn,.composer-box,.menu{border:1px solid CanvasText}
}
[aria-busy="true"]{cursor:progress}
/* ===== v15 ChatGPT-style conversation experience =====
   Layout/interaction patterns only — Knov branding/copy/features kept. */
:root{--bg:#212121;--bg2:#171717;--panel:#2f2f2f;--composer:#2f2f2f;
  --line:rgba(255,255,255,.10);--ink:#ececec;--muted:#b4b4b4}
body{background:var(--bg)}
body.light{--bg:#fff;--bg2:#f9f9f9;--panel:#f4f4f4;--composer:#fff;
  --line:rgba(0,0,0,.10);--ink:#0d0d0d;--muted:#5d5d5d;background:#fff}
.app{grid-template-columns:260px minmax(0,1fr)}
.sidebar{background:#171717;padding:12px 10px;gap:10px}
body.light .sidebar{background:#f9f9f9}
.logo p{display:none}.logo h1{font-size:17px}
#new-chat{background:transparent;color:var(--ink);border:1px solid transparent;
  justify-content:flex-start;font-weight:550}
#new-chat:hover{background:rgba(255,255,255,.07)}
body.light #new-chat:hover{background:rgba(0,0,0,.05)}
.nav-btn{border-radius:10px;font-weight:480}
.nav-btn:hover,.chat-row:hover{background:rgba(255,255,255,.06)}
body.light .nav-btn:hover,body.light .chat-row:hover{background:rgba(0,0,0,.05)}
.chat-row.active{background:rgba(255,255,255,.09);box-shadow:none}
.chat-group-label{font-size:11.5px;font-weight:650;color:var(--muted);
  margin:14px 8px 5px}
.chat-ico{display:none}.chat-open{font-size:13.5px}
.chat-pin,.chat-del{opacity:0}.chat-row:hover .chat-pin,.chat-row:hover .chat-del,
.chat-row:focus-within .chat-pin,.chat-row:focus-within .chat-del{opacity:1}
@media(hover:none){.chat-pin,.chat-del{opacity:.65}}
.topbar{border-bottom:0;background:transparent;padding:10px 16px}
.top-search,#upload-doc-btn,#ai-pill-top{display:none}
.top-agent-name{font-size:16px;font-weight:600}
.top-agent-sub{font-size:12px}
#right-panel-toggle{border:0;background:transparent;color:var(--muted)}
.chat{padding:18px 20px 10px}
.chat-inner{max-width:768px;margin:0 auto;gap:26px;width:100%}
.empty{margin:12vh auto 0;max-width:768px}
.empty .logo-mark{display:none}
.empty h2{font-size:30px;font-weight:560;letter-spacing:-.02em}
.empty>p{font-size:14.5px}
.cards{grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.card-btn{border-radius:16px;padding:14px;text-align:left;min-height:0}
.card-btn:hover{background:rgba(255,255,255,.04)}
body.light .card-btn:hover{background:rgba(0,0,0,.03)}
.chips{justify-content:center}
.msg{font-size:16px;line-height:1.65}
.msg.user{align-self:flex-end;background:#2f2f2f;color:var(--ink);
  border-radius:22px;padding:10px 18px;max-width:75%;position:relative}
body.light .msg.user{background:#f4f4f4}
.user-edit{position:absolute;left:-42px;top:50%;transform:translateY(-50%);
  width:34px;height:34px;border-radius:9px;color:var(--muted);opacity:0}
.msg.user:hover .user-edit,.msg.user:focus-within .user-edit{opacity:1}
.user-edit:hover{background:rgba(255,255,255,.08);color:var(--ink)}
@media(hover:none){.user-edit{opacity:.55}}
.msg.bot{gap:0}
.msg.bot .avatar{display:none}
.msg.bot .bot-col{width:100%}
.msg.bot .bot-name{font-size:12px;color:var(--muted);margin-bottom:6px}
.md p{margin:0 0 14px}.md h3{font-size:19px;margin:22px 0 10px}
.md h4{font-size:16.5px;margin:18px 0 8px}
.md ul,.md ol{margin:0 0 14px;padding-left:26px}.md li{margin:5px 0}
.md blockquote{border-left:3px solid var(--line);margin:0 0 14px;
  padding:2px 0 2px 16px;color:var(--muted)}
.md hr{border:0;border-top:1px solid var(--line);margin:22px 0}
.md-table-wrap{overflow-x:auto;margin:0 0 16px;border:1px solid var(--line);
  border-radius:12px}
.md table{border-collapse:collapse;width:100%;font-size:14px}
.md th,.md td{padding:9px 13px;text-align:left;border-bottom:1px solid var(--line);
  vertical-align:top}
.md th{font-weight:650;background:rgba(255,255,255,.04)}
body.light .md th{background:rgba(0,0,0,.03)}
.md tr:last-child td{border-bottom:0}
.math{font-family:Georgia,'Times New Roman',serif;font-style:italic}
.math-block{display:block;text-align:center;font-size:17px;margin:16px 0;
  overflow-x:auto;padding:6px 0}
.md .task-check{accent-color:var(--purple);margin-right:7px}
.answer-actions{opacity:0;transition:opacity .15s}
.msg.bot:hover .answer-actions,.msg.bot:focus-within .answer-actions{opacity:1}
@media(hover:none){.answer-actions{opacity:1}}
.followups .chip{border-radius:999px;padding:7px 13px}
.msg.bot.streaming .md>p:last-child::after,
.msg.bot.streaming .md>li:last-child::after{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:currentColor;
  margin-left:5px;vertical-align:middle;animation:knov-cursor 1s infinite}
@keyframes knov-cursor{0%,100%{opacity:1}50%{opacity:.15}}
.composer{padding:8px 20px 14px;position:sticky;bottom:0;z-index:40;
  background:linear-gradient(transparent,var(--bg) 32%)}
.composer-inner{max-width:768px}
/* v15.9 ChatGPT-pattern polish: plain left reply in central
   column, citation pills, Sources button, Instant pill. */
.cite-pill{display:inline-flex;align-items:center;gap:5px;vertical-align:baseline;
  margin:0 2px;padding:1px 8px 1px 4px;border-radius:99px;font-size:12px;
  line-height:1.5;background:rgba(255,255,255,.08);color:inherit;
  text-decoration:none;white-space:nowrap}
body.light .cite-pill{background:rgba(0,0,0,.06)}
.cite-pill:hover{background:rgba(255,255,255,.16)}
body.light .cite-pill:hover{background:rgba(0,0,0,.11)}
.cite-pill img{width:14px;height:14px;border-radius:50%;object-fit:contain}
.sources-btn{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;
  border-radius:99px;border:1px solid var(--line);background:transparent;
  color:var(--muted);font:inherit;font-size:13px;cursor:pointer}
.sources-btn:hover{color:var(--ink);background:rgba(255,255,255,.07)}
body.light .sources-btn:hover{background:rgba(0,0,0,.05)}
.instant-pill{display:inline-flex;align-items:center;gap:5px;padding:6px 11px;
  border-radius:99px;border:1px solid var(--line);background:transparent;
  color:var(--muted);font:inherit;font-size:13px;cursor:pointer;flex:0 0 auto}
.instant-pill[aria-pressed="true"]{color:var(--ink);
  background:rgba(45,220,190,.16);border-color:rgba(45,220,190,.5)}
.instant-pill .icon{width:14px;height:14px}
@media(max-width:560px){.instant-pill span{display:none}
  .instant-pill{padding:8px}}
.composer-box{border-radius:26px;padding:10px 10px 8px;
  box-shadow:0 2px 18px rgba(0,0,0,.18)}
body.light .composer-box{box-shadow:0 2px 18px rgba(0,0,0,.08)}
#q{font-size:16px;padding:4px 8px}
.hint{text-align:center;font-size:11.5px;color:var(--muted)}
#main-content:focus,.chat:focus{outline:none}
@media(max-width:860px){
  .app{grid-template-columns:minmax(0,1fr)}
  .cards{grid-template-columns:repeat(2,minmax(0,1fr))}
  .empty{margin-top:6vh}.empty h2{font-size:25px}
  .msg.user{max-width:88%}
  .chat{padding:14px 14px 8px}
}
@media(max-width:480px){.cards{grid-template-columns:1fr 1fr}
  .card-btn small{display:none}.msg{font-size:15.5px}}

/* v15.1 professional SVG icons + mobile navigation */
.icon{width:19px;height:19px;flex:0 0 auto;display:inline-block;vertical-align:-4px}
.nav-ico,.ci,.mi-icon{display:inline-grid;place-items:center}
.nav-ico .icon{width:18px;height:18px}.ci .icon{width:20px;height:20px}
.chip,.btn,.nav-btn,.card-btn strong,.discover-btn,.answer-actions button{display:inline-flex;align-items:center;gap:7px}
.card-btn strong .icon,.discover-btn .icon{color:var(--muted)}
.search-box .icon{width:17px;height:17px;color:var(--muted)}
.icon-btn .icon,.menu-btn .icon{width:20px;height:20px}
.check .icon{width:16px;height:16px}
.chat-pin .icon{width:16px;height:16px}
.mobile-nav button .icon{width:21px;height:21px}
@media(max-width:860px){
 .topbar{position:sticky;top:0;z-index:55;min-height:56px;padding:calc(8px + env(safe-area-inset-top)) 12px 8px;
  background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(14px);
  border-bottom:1px solid var(--line);gap:10px}
 .menu-btn{display:grid!important;place-items:center;width:44px;height:44px;border-radius:12px;
  border:1px solid var(--line);background:rgba(255,255,255,.05);color:var(--ink)}
 body.light .menu-btn{background:rgba(0,0,0,.04)}
 .topbar .spacer{display:none}
 .top-agent{display:flex;min-width:0;flex:1}.top-agent-name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .top-agent-sub{display:none}
 #right-panel-toggle,#theme-btn{min-width:44px;min-height:44px;border-radius:12px}
 #right-panel-toggle{font-size:0}#right-panel-toggle .icon{width:20px;height:20px}
 .mobile-nav{display:flex;position:fixed;left:10px;right:10px;bottom:calc(10px + env(safe-area-inset-bottom));z-index:60;
  gap:2px;padding:6px;border:1px solid var(--line);border-radius:20px;
  background:color-mix(in srgb,var(--bg2) 92%,transparent);backdrop-filter:blur(16px);
  box-shadow:0 10px 32px rgba(0,0,0,.28)}
 body.light .mobile-nav{background:rgba(249,249,249,.94)}
 .mobile-nav button{flex:1 1 0;min-width:0;min-height:52px;display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:3px;font-size:10.5px;line-height:1;color:var(--muted);padding:6px 2px;border-radius:14px}
 .mobile-nav button.active{color:var(--ink);background:rgba(255,255,255,.09)}
 body.light .mobile-nav button.active{background:rgba(0,0,0,.06)}
 .main{padding-bottom:calc(86px + env(safe-area-inset-bottom))}
 .composer{padding:8px 10px 10px}
 .composer-box{border-radius:24px}
 .icon-btn,#send-btn,#stop-btn{width:44px;height:44px}
 .answer-actions button,.chip{min-height:40px}
 .chat{padding:16px 14px 8px}
 .empty{margin-top:4vh}
}
@media(max-width:380px){.mobile-nav{left:6px;right:6px}.mobile-nav button{font-size:9.5px}
 .cards{grid-template-columns:1fr 1fr}.card-btn{padding:12px}}

/* v15.2 backend tools: composer-first, capability menu, mode pill,
   category icon rail, command-palette search, grouped rows,
   document-style result with quiet actions. SVG icons only. */
#view-tools .view-inner{max-width:1180px}
.tools-hero{max-width:820px;margin:6px auto 18px;text-align:center}
.tools-hero h3{font-size:28px;line-height:1.2;font-weight:600;letter-spacing:-.02em;margin:0 0 8px}
.tools-hero p{color:var(--muted);font-size:14.5px;line-height:1.55;margin:0}
.tools-composer{max-width:820px;margin:0 auto 14px;position:relative;
  background:var(--composer);border:1px solid var(--line);border-radius:26px;
  padding:12px 12px 10px;box-shadow:0 2px 18px rgba(0,0,0,.18)}
body.light .tools-composer{box-shadow:0 2px 18px rgba(0,0,0,.08)}
.tools-composer:focus-within{border-color:rgba(255,255,255,.28)}
body.light .tools-composer:focus-within{border-color:rgba(0,0,0,.28)}
#tools-prompt{width:100%;border:0;background:transparent;color:var(--ink);
  font:inherit;font-size:16px;line-height:1.5;resize:vertical;min-height:52px;
  max-height:180px;padding:4px 8px;outline:none}
#tools-prompt::placeholder{color:var(--muted)}
.tools-composer-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.tools-plus{width:40px;height:40px;border-radius:50%;display:grid;place-items:center;
  color:var(--ink);border:1px solid var(--line);background:transparent;flex:0 0 auto}
.tools-plus:hover{background:rgba(255,255,255,.07)}
body.light .tools-plus:hover{background:rgba(0,0,0,.05)}
.tools-mode-pill{display:inline-flex;align-items:center;gap:7px;min-height:36px;
  max-width:min(340px,58vw);padding:6px 12px;border-radius:999px;
  border:1px solid var(--line);background:rgba(255,255,255,.05);
  color:var(--ink);font-size:13px;font-weight:600;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
body.light .tools-mode-pill{background:rgba(0,0,0,.04)}
.tools-mode-pill .icon{width:16px;height:16px;color:var(--muted)}
.tools-mode-pill span{overflow:hidden;text-overflow:ellipsis}
.tools-run{margin-left:auto;min-height:40px;border-radius:999px;padding:8px 18px;
  background:var(--ink);color:var(--bg);font-weight:650;display:inline-flex;
  align-items:center;gap:7px}
.tools-run:disabled{opacity:.55}
.tools-cap-menu{position:absolute;left:12px;bottom:calc(100% + 10px);z-index:40;
  width:min(360px,calc(100vw - 40px));max-height:min(480px,70vh);overflow:auto;
  background:#2a2a2a;border:1px solid var(--line);border-radius:16px;padding:8px;
  box-shadow:0 18px 48px rgba(0,0,0,.45)}
body.light .tools-cap-menu{background:#fff}
.tools-cap-menu[hidden]{display:none!important}
.tools-cap-item{width:100%;display:flex;gap:11px;align-items:flex-start;text-align:left;
  padding:10px;border-radius:11px;color:var(--ink)}
.tools-cap-item:hover{background:rgba(255,255,255,.06)}
body.light .tools-cap-item:hover{background:rgba(0,0,0,.05)}
.tools-cap-item .icon{width:19px;height:19px;color:var(--muted);margin-top:1px}
.tools-cap-item strong{display:block;font-size:14px;font-weight:600}
.tools-cap-item small{display:block;color:var(--muted);font-size:12.5px;
  line-height:1.4;margin-top:2px}
.tools-cap-label{font-size:11px;font-weight:700;letter-spacing:.08em;
  text-transform:uppercase;color:var(--muted);margin:10px 10px 4px}
.tools-attached{max-width:820px;margin:0 auto 12px;display:flex;gap:8px;flex-wrap:wrap}
.tools-attached:empty{display:none}
.tools-file-chip{display:inline-flex;align-items:center;gap:8px;max-width:100%;
  border:1px solid var(--line);border-radius:999px;padding:6px 8px 6px 12px;
  font-size:12.5px;color:var(--muted)}
.tools-file-chip span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tools-file-chip button{width:26px;height:26px;border-radius:50%;display:grid;
  place-items:center;color:var(--muted)}
.tools-file-chip button:hover{background:rgba(255,255,255,.08);color:var(--ink)}
.tools-searchbar{max-width:820px;margin:0 auto 16px;display:flex;align-items:center;
  gap:10px;border:1px solid var(--line);border-radius:14px;padding:0 12px;
  background:rgba(255,255,255,.03)}
body.light .tools-searchbar{background:rgba(0,0,0,.03)}
.tools-searchbar .icon{width:18px;height:18px;color:var(--muted);flex:0 0 auto}
#tools-search{flex:1;min-width:0;border:0;background:transparent;color:var(--ink);
  font:inherit;font-size:15px;padding:13px 0;outline:none}
#tools-search::placeholder{color:var(--muted)}
.tools-kbd{font-size:11px;color:var(--muted);border:1px solid var(--line);
  border-radius:6px;padding:2px 6px;white-space:nowrap}
.tools-layout{display:grid;grid-template-columns:196px minmax(0,1fr) 340px;
  gap:16px;align-items:start}
.tools-rail{position:sticky;top:14px;display:flex;flex-direction:column;gap:2px;
  border:1px solid var(--line);border-radius:16px;padding:8px;
  background:rgba(255,255,255,.02)}
body.light .tools-rail{background:rgba(0,0,0,.02)}
.tools-rail button{display:flex;align-items:center;gap:10px;width:100%;
  min-height:42px;padding:8px 10px;border-radius:11px;color:var(--muted);
  font-size:13.5px;font-weight:550;text-align:left}
.tools-rail button .icon{width:19px;height:19px;flex:0 0 auto}
.tools-rail button span{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tools-rail button small{font-size:11.5px;color:var(--muted)}
.tools-rail button:hover{background:rgba(255,255,255,.06);color:var(--ink)}
body.light .tools-rail button:hover{background:rgba(0,0,0,.05)}
.tools-rail button.active{background:rgba(255,255,255,.09);color:var(--ink)}
body.light .tools-rail button.active{background:rgba(0,0,0,.06)}
.tools-catalog{min-width:0}
.tools-group{margin-bottom:18px}
.tools-group h3{font-size:12px;font-weight:700;letter-spacing:.08em;
  text-transform:uppercase;color:var(--muted);margin:0 4px 8px}
.tools-rows{border:1px solid var(--line);border-radius:16px;overflow:hidden;
  background:rgba(255,255,255,.02)}
body.light .tools-rows{background:rgba(0,0,0,.02)}
.tool-row{width:100%;display:flex;align-items:center;gap:12px;text-align:left;
  padding:12px 14px;color:var(--ink);border-bottom:1px solid var(--line)}
.tool-row:last-child{border-bottom:0}
.tool-row:hover{background:rgba(255,255,255,.045)}
body.light .tool-row:hover{background:rgba(0,0,0,.04)}
.tool-row.active{background:rgba(255,255,255,.08)}
body.light .tool-row.active{background:rgba(0,0,0,.06)}
.tool-row .tool-ico{width:36px;height:36px;border-radius:11px;display:grid;
  place-items:center;flex:0 0 auto;background:rgba(255,255,255,.06);color:var(--muted)}
body.light .tool-row .tool-ico{background:rgba(0,0,0,.05)}
.tool-row .tool-ico .icon{width:19px;height:19px}
.tool-row-main{flex:1;min-width:0}
.tool-row-main strong{display:block;font-size:14.5px;font-weight:600;line-height:1.35}
.tool-row-main small{display:block;color:var(--muted);font-size:12.5px;
  line-height:1.45;margin-top:2px;overflow-wrap:anywhere}
.tool-row-meta{font-size:11.5px;color:var(--muted);white-space:nowrap}
.tool-row .chev{color:var(--muted);flex:0 0 auto}
.tool-row .chev .icon{width:17px;height:17px;transform:rotate(-90deg)}
.tools-workspace{position:sticky;top:14px;border:1px solid var(--line);
  border-radius:18px;padding:16px;background:rgba(255,255,255,.025);min-width:0}
body.light .tools-workspace{background:rgba(0,0,0,.025)}
.tools-workspace h3{font-size:17px;font-weight:650;margin:0 0 5px;line-height:1.35}
.tools-workspace .helper{margin:0 0 12px;line-height:1.5}
.tools-field{border-top:1px solid var(--line);padding:12px 0}
.tools-field:first-of-type{border-top:0}
.tools-field label{display:block;font-size:12px;font-weight:700;letter-spacing:.06em;
  text-transform:uppercase;color:var(--muted);margin-bottom:7px}
.tools-field textarea,.tools-field input{width:100%;border:1px solid var(--line);
  border-radius:12px;background:rgba(0,0,0,.16);color:var(--ink);font:inherit;
  font-size:14px;line-height:1.5;padding:10px 11px;resize:vertical}
body.light .tools-field textarea,body.light .tools-field input{background:#fff}
.tools-field textarea{min-height:76px}
#tools-params{min-height:58px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  font-size:12.5px}
.tools-drop{width:100%;display:flex;align-items:center;gap:11px;text-align:left;
  border:1px dashed var(--line);border-radius:13px;padding:12px;color:var(--ink)}
.tools-drop:hover{background:rgba(255,255,255,.045)}
body.light .tools-drop:hover{background:rgba(0,0,0,.04)}
.tools-drop .icon{width:20px;height:20px;color:var(--muted);flex:0 0 auto}
.tools-drop strong{display:block;font-size:14px}
.tools-drop small{display:block;color:var(--muted);font-size:12.5px;margin-top:2px;line-height:1.4}
.tools-workspace .tools-run{width:100%;justify-content:center;margin:4px 0 0}
.tools-result{max-width:820px;margin:18px auto 0;border-top:1px solid var(--line);
  padding-top:18px}
.tools-result[hidden]{display:none!important}
.tools-result-head{display:flex;align-items:flex-start;gap:12px}
.tools-result-head h3{flex:1;min-width:0;font-size:19px;font-weight:650;
  line-height:1.35;margin:0}
.tools-quiet-actions{display:flex;gap:2px;flex:0 0 auto}
.tools-quiet-actions button{min-height:36px;display:inline-flex;align-items:center;
  gap:6px;padding:6px 9px;border-radius:9px;color:var(--muted);font-size:12.5px}
.tools-quiet-actions button:hover{background:rgba(255,255,255,.06);color:var(--ink)}
body.light .tools-quiet-actions button:hover{background:rgba(0,0,0,.05)}
.tools-quiet-actions .icon{width:16px;height:16px}
.tools-result-meta{color:var(--muted);font-size:12.5px;line-height:1.5;margin:6px 0 12px}
.tools-result-text{font-size:15.5px;line-height:1.65;white-space:pre-wrap;
  overflow-wrap:anywhere;margin:0 0 14px}
.tools-code{border:1px solid var(--line);border-radius:13px;overflow:hidden;margin:12px 0}
.tools-code-head{display:flex;align-items:center;gap:8px;padding:7px 10px;
  background:rgba(255,255,255,.045);border-bottom:1px solid var(--line);
  color:var(--muted);font-size:12px;font-weight:650}
body.light .tools-code-head{background:rgba(0,0,0,.04)}
.tools-code-head span{flex:1;min-width:0}
.tools-code-head button{min-height:32px;padding:5px 9px;border-radius:8px;
  color:var(--muted);display:inline-flex;align-items:center;gap:6px}
.tools-code-head button:hover{background:rgba(255,255,255,.07);color:var(--ink)}
body.light .tools-code-head button:hover{background:rgba(0,0,0,.05)}
.tools-code-head .icon{width:15px;height:15px}
.tools-code pre{margin:0;padding:13px;overflow:auto;max-height:420px;
  font:12.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre}
.tools-code.wrap pre{white-space:pre-wrap;overflow-wrap:anywhere}
.tools-download{display:inline-flex;align-items:center;gap:8px;min-height:42px;
  padding:9px 15px;border-radius:999px;background:var(--ink);color:var(--bg);
  font-weight:650;text-decoration:none}
.tools-download .icon{width:17px;height:17px}
.tools-empty{border:1px solid var(--line);border-radius:16px;padding:22px;
  color:var(--muted);text-align:center;line-height:1.55}
.tools-status{max-width:820px;margin:10px auto 0;color:var(--muted);
  font-size:13px;line-height:1.5;text-align:center}
.tools-status.err{color:#f87171}
body.light .tools-status.err{color:#b91c1c}
.tools-studios-title{margin:30px 0 6px;font-size:19px;font-weight:650}
.tools-studios-sub{color:var(--muted);font-size:13.5px;line-height:1.55;margin:0 0 14px}
@media(max-width:1080px){
  .tools-layout{grid-template-columns:180px minmax(0,1fr)}
  .tools-workspace{grid-column:2;position:static}
}
@media(max-width:860px){
  .tools-hero h3{font-size:24px}
  .tools-layout{display:block}
  .tools-rail{position:static;flex-direction:row;overflow-x:auto;padding:6px;
    margin-bottom:14px;scrollbar-width:none}
  .tools-rail::-webkit-scrollbar{display:none}
  .tools-rail button{width:auto;flex:0 0 auto;min-height:44px}
  .tools-rail button span{overflow:visible}
  .tools-workspace{margin-top:16px}
  .tools-kbd{display:none}
  .tool-row-meta{display:none}
  .tools-mode-pill{max-width:52vw}
}
@media(max-width:480px){
  .tools-composer{border-radius:22px;padding:10px}
  .tools-run{padding:8px 14px}
  .tool-row{padding:11px 12px;gap:10px}
  .tools-result-head{display:block}
  .tools-quiet-actions{margin-top:8px}
}

</style>
</head>
<body>
<a class="skip-link" href="#main-content">Skip to main content</a>
<div class="app">
  <nav class="mobile-nav" aria-label="Mobile navigation">
    <button type="button" data-view="home" aria-label="Home"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z"/></svg><span>Home</span></button>
    <button type="button" data-view="chat" aria-label="Chat"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M21 12a8 8 0 0 1-8 8H4l2-3a8 8 0 1 1 15-5z"/></svg><span>Chat</span></button>
    <button type="button" data-view="documents" aria-label="Uploads"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg><span>Uploads</span></button>
    <button type="button" data-view="tools" aria-label="Tools"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M14.7 6.3a4 4 0 0 0-5.4 5L3 17.6V21h3.4l6.3-6.3a4 4 0 0 0 5-5.4l-2.8 2.8-2.4-.6-.6-2.4z"/></svg><span>Tools</span></button>
    <button type="button" data-view="knowledge" aria-label="Library"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg><span>Library</span></button>
    <button type="button" data-view="settings" aria-label="Settings"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.6-2-3.4-2.4 1a7 7 0 0 0-2-1.2L14 3h-4l-.5 2.6a7 7 0 0 0-2 1.2l-2.4-1-2 3.4 2 1.6A7 7 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.6 2 3.4 2.4-1a7 7 0 0 0 2 1.2L10 21h4l.5-2.6a7 7 0 0 0 2-1.2l2.4 1 2-3.4-2-1.6c.1-.4.1-.8.1-1.2z"/></svg><span>Settings</span></button>
  </nav>
  <div class="backdrop" id="backdrop" aria-hidden="true"></div>
  <aside class="sidebar" id="sidebar" aria-label="Chats, documents and settings">
    <div class="logo">
      <button class="sidebar-close" id="sidebar-close" type="button" aria-label="Close menu"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
      <div class="logo-mark" aria-hidden="true"></div>
      <div>
        <h1>Knov <span>AI</span></h1>
        <p>Think · Analyze · Create<br>English · हिन्दी · తెలుగు · world languages · with citations.</p>
      </div>
    </div>

    <div class="search-box">
      <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg></span>
      <input type="text" id="chat-search" placeholder="Search conversations…"
        title="Search your chats" aria-label="Search chats">
      <span class="kbd" aria-hidden="true">Cmd S</span>
    </div>

    <button class="btn" id="new-chat" type="button"
      title="Start a new chat (your previous chats stay saved below)"
      aria-label="New chat — start a fresh conversation">
      <span><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 5v14M5 12h14"/></svg> New Chat</span><span class="kbd" aria-hidden="true">Cmd N</span>
    </button>


    <nav class="dash-nav" aria-label="Dashboard">
      <button class="nav-btn active" type="button" data-view="home" aria-current="page" title="Home dashboard" aria-label="Home"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z"/></svg></span> Home</button>
      <button class="nav-btn" type="button" data-view="chat" title="Chat with Knov-1B / CodeMind-1B" aria-label="Chat"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M21 12a8 8 0 0 1-8 8H4l2-3a8 8 0 1 1 15-5z"/></svg></span> Chat</button>
      <button class="nav-btn" type="button" data-view="documents" title="Your uploaded documents" aria-label="Uploads"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg></span> Uploads</button>
      <button class="nav-btn" type="button" data-view="knowledge" title="Your Library — documents you uploaded" aria-label="Library"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg></span> Library</button>
      <button class="nav-btn" type="button" data-view="templates" title="Prompt templates and discover topics" aria-label="Templates"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 3h12v18l-6-4-6 4z"/></svg></span> Templates</button>
      <button class="nav-btn" type="button" data-view="projects" title="Your saved chats grouped by date" aria-label="Projects"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg></span> Projects</button>
      <button class="nav-btn" type="button" data-view="tools" title="100+ backend tools: PDF, image, text, data, code, web and finance" aria-label="Tools"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M14.7 6.3a4 4 0 0 0-5.4 5L3 17.6V21h3.4l6.3-6.3a4 4 0 0 0 5-5.4l-2.8 2.8-2.4-.6-.6-2.4z"/></svg></span> Tools</button>
      <button class="nav-btn" type="button" data-view="settings" title="Language, images, documents, memory and account" aria-label="Settings view"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.6-2-3.4-2.4 1a7 7 0 0 0-2-1.2L14 3h-4l-.5 2.6a7 7 0 0 0-2 1.2l-2.4-1-2 3.4 2 1.6A7 7 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.6 2 3.4 2.4-1a7 7 0 0 0 2 1.2L10 21h4l.5-2.6a7 7 0 0 0 2-1.2l2.4 1 2-3.4-2-1.6c.1-.4.1-.8.1-1.2z"/></svg></span> Settings</button>
    </nav>

    <nav class="dash-nav" aria-label="Studios">
      <p class="nav-group-label">Studios</p>
      <button class="nav-btn" type="button" data-view="research" aria-label="Research studio"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg></span> Research</button>
      <button class="nav-btn" type="button" data-view="image" aria-label="Image Studio"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/></svg></span> Image Studio</button>
      <button class="nav-btn" type="button" data-view="code" aria-label="Code Studio"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m8 8-4 4 4 4M16 8l4 4-4 4M13 5l-2 14"/></svg></span> Code Studio</button>
      <button class="nav-btn" type="button" data-view="design" aria-label="Design and Poster studio"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><circle cx="8.5" cy="10" r="1"/><circle cx="12" cy="7.5" r="1"/><circle cx="15.5" cy="10" r="1"/><path d="M12 21c4 0 3-3 6-3a3 3 0 0 0 3-3"/></svg></span> Design / Poster</button>
      <button class="nav-btn" type="button" data-view="knowledge" aria-label="Documents and Knowledge Vault"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg></span> Knowledge Vault</button>
      <button class="nav-btn" type="button" data-view="agents" aria-label="AI Agents"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 5a3.5 3.5 0 0 1 0 6.6M17.5 14.5A6.5 6.5 0 0 1 21.5 20"/></svg></span> Agents</button>
      <button class="nav-btn" type="button" data-view="training" aria-label="Training dashboard"><span class="nav-ico" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/></svg></span> Training</button>
    </nav>
    <section class="side-section" aria-label="Chat history">
      <h2>Pinned &amp; Recent Chats</h2>
      <p class="helper" id="chats-helper">Saved in this browser only. Click a chat to reopen it, × to delete it.</p>
      <div class="chat-list" id="chat-list"></div>
      <p class="helper" id="chat-empty-note">No chats yet — ask your first question below.</p>
      <button class="nav-btn" id="view-all-history" type="button"
        title="View all chat history" aria-label="View all history">
        <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg></span> View All History
        <span class="kbd" aria-hidden="true">Cmd A</span></button>
    </section>

    <nav aria-label="Templates, discover and settings" hidden>
      <button class="nav-btn" id="nav-templates" type="button" aria-expanded="false"
        title="Prompt Templates — ready-made prompts"
        aria-label="Prompt Templates">
        <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 3h12v18l-6-4-6 4z"/></svg></span> Prompt Templates
        <span class="kbd" aria-hidden="true">Cmd T</span></button>
      <div class="side-panel" id="panel-templates" hidden>
        <h3>Prompt Templates</h3>
        <button class="template-btn" type="button" data-template="cv-summary"
          aria-label="Template: CV summary">CV summary<small>Summarise my uploaded CV</small></button>
        <button class="template-btn" type="button" data-template="resume-improve"
          aria-label="Template: improve my resume">Improve my resume<small>Stronger bullets, skills and summary</small></button>
        <button class="template-btn" type="button" data-template="explain"
          aria-label="Template: explain simply">Explain simply<small>Explain a topic like I'm new to it</small></button>
        <button class="template-btn" type="button" data-template="translate"
          aria-label="Template: translate any language">Translate any language<small>Translate and explain, any language</small></button>
        <button class="template-btn" type="button" data-template="debug-code"
          aria-label="Template: debug my code">Debug my code<small>Find and fix the bug (CodeMind-1B)</small></button>
        <button class="template-btn" type="button" data-template="explain-code"
          aria-label="Template: explain code">Explain code<small>What does this code do?</small></button>
        <button class="template-btn" type="button" data-template="sql-query"
          aria-label="Template: SQL query">SQL query<small>Write a query for my table</small></button>
        <button class="template-btn" type="button" data-template="python-function"
          aria-label="Template: Python function">Python function<small>Write a function that…</small></button>
        <button class="template-btn" type="button" data-template="interview"
          aria-label="Template: interview prep">Interview prep<small>Practice questions for any role</small></button>
      </div>
      <button class="nav-btn" id="nav-discover" type="button" aria-expanded="false"
        title="Discover — explore world topics"
        aria-label="Discover topics">
        <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5z"/></svg></span> Discover
        <span class="kbd" aria-hidden="true">Cmd D</span></button>
      <div class="side-panel" id="panel-discover" hidden>
        <h3>Discover</h3>
        <button class="discover-btn" type="button" data-discover="world"
          aria-label="Discover the world"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3z"/></svg> World<small>Countries, capitals, history, culture</small></button>
        <button class="discover-btn" type="button" data-discover="science"
          aria-label="Discover science"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M10 3h4M10 3v6l-5.5 9A2 2 0 0 0 6.2 21h11.6a2 2 0 0 0 1.7-3L14 9V3"/><path d="M7.5 15h9"/></svg> Science<small>Space, physics, how things work</small></button>
        <button class="discover-btn" type="button" data-discover="history"
          aria-label="Discover history"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m3 9 9-6 9 6M4 9v10M9 9v10M15 9v10M20 9v10M2 21h20M2 9h20"/></svg> History<small>Empires, inventions, turning points</small></button>
        <button class="discover-btn" type="button" data-discover="india"
          aria-label="Discover India"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 21s7-5.5 7-11a7 7 0 1 0-14 0c0 5.5 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/></svg> India<small>States, festivals, ISRO, everyday life</small></button>
        <button class="discover-btn" type="button" data-discover="careers"
          aria-label="Discover careers"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2M3 13h18"/></svg> Careers<small>Resumes, interviews, skills</small></button>
        <button class="discover-btn" type="button" data-discover="money"
          aria-label="Discover money in India"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M3 7a2 2 0 0 1 2-2h13v3"/><path d="M3 7v10a2 2 0 0 0 2 2h16a1 1 0 0 0 1-1v-8a1 1 0 0 0-1-1H5a2 2 0 0 1-2-2z"/><circle cx="16.5" cy="14" r="1"/></svg> Money · India<small>UPI, savings, income-tax basics</small></button>
      </div>
      <button class="nav-btn" id="nav-settings" type="button" aria-expanded="false"
        title="Settings — language, images, documents"
        aria-label="Settings">
        <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.6-2-3.4-2.4 1a7 7 0 0 0-2-1.2L14 3h-4l-.5 2.6a7 7 0 0 0-2 1.2l-2.4-1-2 3.4 2 1.6A7 7 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.6 2 3.4 2.4-1a7 7 0 0 0 2 1.2L10 21h4l.5-2.6a7 7 0 0 0 2-1.2l2.4 1 2-3.4-2-1.6c.1-.4.1-.8.1-1.2z"/></svg></span> Settings
        <span class="kbd" aria-hidden="true">Cmd G</span></button>
      <div class="side-panel" id="panel-settings" hidden>
        <h3>Settings</h3>
        <p class="helper">Sources are picked automatically from your
          message. Override them here only if you want to.</p>
        <div id="settings-slot"></div>
        <div class="row" style="margin-top:11px">
          <button class="btn ghost small" id="clear-chats" type="button"
            title="Delete all chats saved in this browser"
            aria-label="Clear all chats">Clear chats</button>
          <button class="btn danger small" id="clear-uploads-settings" type="button"
            title="Remove all uploaded documents from server memory"
            aria-label="Clear uploads">Clear uploads</button>
        </div>
      </div>
    </nav>

    <section class="side-section" id="section-documents" aria-label="Your uploaded documents">
      <h2>Your documents</h2>
      <p class="helper">Uploads stay in server memory for this session only
        (auto-deleted after ~2 hours, never saved to disk). Use the + button
        in the message box, or drag &amp; drop a file anywhere.</p>
      <div id="docs"></div>
      <p class="helper" id="docs-empty">Nothing uploaded yet. Try your CV, a PDF or a photo of a document.</p>
      <p class="status" id="upload-status" aria-live="polite"></p>
      <div class="row" style="margin-top:9px">
        <button class="btn ghost small" id="paste-toggle" type="button"
          title="Paste CV or document text instead of uploading a file"
          aria-label="Paste text instead of uploading a file">Paste text instead</button>
        <button class="btn danger small" id="clear-docs" type="button"
          title="Remove all your uploaded documents from server memory"
          aria-label="Clear my uploads from server memory">Clear my uploads</button>
      </div>
      <div id="paste-box" hidden>
        <label class="f" for="paste-name">Document name</label>
        <input type="text" id="paste-name" value="pasted-text.txt">
        <label class="f" for="paste-text">Text to add</label>
        <textarea id="paste-text" placeholder="Paste your CV or any text here…"></textarea>
        <div class="row" style="margin-top:9px">
          <button class="btn small" id="paste-add" type="button"
            aria-label="Add pasted text as a document">Add pasted text</button>
        </div>
      </div>
    </section>

    <section class="side-section" id="section-cv" aria-label="CV guidance">
      <h2>CV guidance</h2>
      <p class="helper" id="cv-helper">Upload your CV first — these buttons then ask about it for you.</p>
      <div class="quick">
        <button type="button" data-cv="summary" disabled
          title="Summarise the CV you uploaded"
          aria-label="Summarise my CV">Summarise my CV<small>Education, experience, skills, projects</small></button>
        <button type="button" data-cv="skills" disabled
          title="List the skills and tools in your uploaded CV"
          aria-label="Skills in my CV">Skills in my CV<small>Tools, languages and technologies listed</small></button>
        <button type="button" data-cv="improve" disabled
          title="Improve your CV or resume"
          aria-label="Improve my CV">Improve my CV<small>Stronger summary, bullets and skills</small></button>
      </div>
      <label class="f" for="jd">Job description (for matching)</label>
      <textarea id="jd" placeholder="Paste a job description here, then match it against your CV…"></textarea>
      <div class="row" style="margin-top:9px">
        <button class="btn small" id="match-jd" type="button" disabled
          title="Compare your uploaded CV with the job description above"
          aria-label="Match my CV to this job description">Match my CV to this job</button>
      </div>
    </section>

    <section class="side-section" id="section-knowledge" aria-label="Your Library">
      <h2>Your Library</h2>
      <details class="sources">
        <summary id="src-summary">Your documents<small>Nothing uploaded yet</small></summary>
        <div class="src-list" id="src-list"></div>
      </details>
      <p class="helper">Only documents you uploaded are shown here.
        Answers cite sources without exposing backend data.</p>
    </section>

    <section class="side-section" id="section-answers" aria-label="Answer options">
      <h2>Answer options</h2>
      <label class="f" for="topk">Answer depth</label>
      <select id="topk" title="How deeply each answer checks evidence"
        aria-label="Answer depth">
        <option value="3">3 — focused</option>
        <option value="5" selected>5 — balanced (recommended)</option>
        <option value="8">8 — broad</option>
      </select>
      <label class="toggle-line">
        <input type="checkbox" id="debug">
        <span>Show my document passages<small>See passages from your own uploads behind each answer.</small></span>
      </label>
    </section>

    <section class="side-section" id="section-ai" aria-label="AI status">
      <h2>AI status</h2>
      <div class="row"><span class="pill off" id="ai-pill"><span class="dot"></span><span class="pill-text">AI: ready</span></span></div>
      <p class="helper" id="ai-status-note" style="margin-top:9px">Checking server AI status…</p>
      <p class="helper">No API key is asked for or stored in this browser.
        AI generation is configured by the operator on the server only.
        Without it, answers stay extractive, cited and offline-capable.</p>
    </section>

    <div class="usage-card" aria-label="Usage">
      <strong>Free Plan</strong>
      <small id="usage-counts">Counting your chats and documents…</small>
      <div class="row">
        <button class="btn ghost small" type="button" disabled
          title="Pro coming soon — no payment is taken today"
          aria-label="Go Pro, coming soon">Go Pro · coming soon</button>
      </div>
    </div>
    <div class="profile" aria-label="Profile">
      <span class="avatar-l" id="profile-avatar" aria-hidden="true">G</span>
      <span class="profile-main"><strong id="profile-name">Guest</strong><small id="profile-sub">Chats saved in this browser</small></span>
      <button class="btn ghost small" id="profile-auth-btn" type="button"
        title="Sign in to sync chats, documents and memory"
        aria-label="Sign in">Sign in</button>
    </div>
    <p class="footnote">Built by Lokesh Chamakuri · For India and the world.<br>
      Knov-1B is our retrieval + server AI engine.
      Answers cite their sources and say so when the documents do not
      contain the answer, instead of guessing.</p>
  </aside>

  <main class="main" id="main-content" tabindex="-1">
    <div class="topbar">
      <button class="menu-btn" id="menu-btn" type="button" aria-label="Open menu" aria-expanded="false" aria-controls="sidebar"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M4 6h16M4 12h16M4 18h16"/></svg></button>
      <div class="top-agent" aria-label="Current agent">
        <span class="top-agent-name" id="top-agent-name">Auto</span>
        <span class="top-agent-sub" id="top-agent-sub">Auto-switches Knov / CodeMind / VisionMind / ResearchMind</span>
      </div>
      <div class="top-search">
        <div class="search-box">
          <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg></span>
          <input type="text" id="global-search" placeholder="Search chats and documents…"
            title="Search chats and documents (Ctrl+K)"
            aria-label="Search chats and documents">
          <span class="kbd" aria-hidden="true">Ctrl K</span>
        </div>
        <div class="search-results" id="search-results" hidden role="listbox"
          aria-label="Search results"></div>
      </div>
      <div class="spacer"></div>
      <button class="btn ghost small" id="right-panel-toggle" type="button" aria-expanded="false" aria-controls="right-panel" title="Show models and stats panel"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M4 6h16M4 12h16M4 18h16"/></svg> Models</button>
      <button class="icon-btn" id="theme-btn" type="button"
        title="Toggle light / dark theme" aria-label="Toggle light or dark theme"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5z"/></svg></button>
      <button class="btn small" id="upload-doc-btn" type="button"
        title="Upload a document (CV, PDF, DOCX, text or image for OCR)"
        aria-label="Upload Document"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 16V4m0 0 4 4m-4-4L8 8"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg> <span class="up-label">Upload Document</span></button>
      <span class="pill off" id="ai-pill-top" title="Whether server AI generation is configured">
        <span class="dot"></span><span class="pill-text">AI: ready</span></span>
    </div>


    <section class="view" id="view-home" aria-label="Home dashboard">
      <div class="view-inner home-grid">
        <div>
          <div class="hero">
            <div class="hero-orb" aria-hidden="true"></div>
            <h2 id="hero-title">Welcome to Knov AI</h2>
            <p>How can I help? Ask anything in your language — English by
              default, Hindi, Telugu and more. Cited document answers,
              code, research and images, for India and the world.</p>
          </div>
          <div class="feature-grid">
            <button class="card-btn" type="button" data-feature="analyze"
              title="Upload a document and get a summary with citations"
              aria-label="Analyze Document">
              <span class="ci" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg></span>
              <strong>Analyze Document</strong>
              <small>Upload a CV or PDF, get key points with citations</small>
            </button>
            <button class="card-btn" type="button" data-feature="chat-docs"
              title="Chat with your uploaded documents"
              aria-label="Chat with Documents">
              <span class="ci" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M21 12a8 8 0 0 1-8 8H4l2-3a8 8 0 1 1 15-5z"/></svg></span>
              <strong>Chat with Documents</strong>
              <small>Ask questions grounded in your uploads</small>
            </button>
            <button class="card-btn" type="button" data-feature="knowledge"
              title="Open your Library of uploaded documents"
              aria-label="My Library">
              <span class="ci" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/></svg></span>
              <strong>My Library</strong>
              <small>Your uploaded documents, ready to ask against</small>
            </button>
            <button class="card-btn" type="button" data-feature="create"
              title="Create content — writing, code or an image prompt"
              aria-label="Create Content">
              <span class="ci" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/></svg></span>
              <strong>Create Content</strong>
              <small>Draft writing, code and ideas with AI</small>
            </button>
          </div>
          <div class="dash-card" style="margin-top:14px">
            <h3>Recent Activity</h3>
            <div class="activity-list" id="recent-activity"></div>
            <p class="helper" id="recent-empty">Nothing yet — ask your first question below.</p>
          </div>
        </div>
        <div class="right-panel-backdrop" id="right-panel-backdrop" hidden></div>
        <aside class="right-panel" id="right-panel" aria-label="Models and quick stats" aria-hidden="true" inert>
          <div class="right-panel-head"><strong>Models &amp; Stats</strong><button class="icon-btn" id="right-panel-close" type="button" aria-label="Close models panel"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div>
          <div class="dash-card">
            <h3>Powerful AI Models</h3>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="knov-1b"
                aria-label="Knov-1B model">
              <span><strong>Knov-1B</strong><span class="rec-badge">Recommended</span>
              <small>Documents, world knowledge and chat</small></span>
            </label>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="codemind-1b"
                aria-label="CodeMind-1B model">
              <span><strong>CodeMind-1B</strong>
              <small>Coding agent — write, debug, explain code</small></span>
            </label>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="visionmind-1b"
                aria-label="VisionMind-1B model">
              <span><strong>VisionMind-1B</strong>
              <small>Image generation agent — describe a picture</small></span>
            </label>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="researchmind-1b"
                aria-label="ResearchMind-1B model">
              <span><strong>ResearchMind-1B</strong>
              <small>Research agent — latest, compare, evidence reports</small></span>
            </label>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="deepseek"
                aria-label="DeepSeek third-party model">
              <span><strong>DeepSeek</strong><span class="rec-badge">Third-party</span>
              <small>Deep reasoning · via Hugging Face / NVIDIA</small></span>
            </label>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="gpt-oss"
                aria-label="gpt-oss-20b third-party model">
              <span><strong>gpt-oss-20b</strong><span class="rec-badge">Third-party</span>
              <small>OpenAI open-weight · not ChatGPT · HF / NVIDIA</small></span>
            </label>
            <label class="model-radio">
              <input type="radio" name="model-radio" value="auto"
                aria-label="Auto Mode">
              <span><strong>Auto Mode</strong>
              <small>Switches Knov / CodeMind / VisionMind / ResearchMind</small></span>
            </label>
          </div>
          <div class="dash-card" style="margin-top:14px">
            <h3>Quick Stats</h3>
            <div class="stat-grid">
              <div class="stat-box"><strong id="stat-chats">–</strong><small>Chats</small></div>
              <div class="stat-box"><strong id="stat-documents">–</strong><small>Documents</small></div>
              <div class="stat-box"><strong id="stat-sources">–</strong><small>Memories</small></div>
              <div class="stat-box"><strong id="stat-messages">–</strong><small>Messages</small></div>
            </div>
            <p class="helper" id="stat-note" style="margin-top:9px">Real counts from your account or this browser — no made-up numbers.</p>
          </div>
        </aside>
      </div>
    </section>

    <section class="view" id="view-documents" aria-label="Documents" hidden>
      <div class="view-inner">
        <h2 class="view-title">Uploads</h2>
        <p class="view-sub" id="documents-sub">Your uploaded documents for this session.</p>
        <div class="row" style="margin-bottom:14px">
          <button class="btn small" id="docs-upload-btn" type="button"
            title="Upload a CV, PDF, DOCX, text file or image for OCR"
            aria-label="Upload a document"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 16V4m0 0 4 4m-4-4L8 8"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg> Upload Document</button>
          <button class="btn ghost small" id="docs-chat-btn" type="button"
            title="Go to chat and ask about your documents"
            aria-label="Chat with documents">Chat with documents</button>
        </div>
        <div class="list-rows" id="documents-list"></div>
        <p class="helper" id="documents-empty">No documents yet. Upload your CV or a PDF to get started.</p>
        <div class="settings-grid" style="margin-top:16px">
          <div class="dash-card" id="docs-slot"></div>
          <div class="dash-card" id="cv-slot"></div>
        </div>
      </div>
    </section>

    <section class="view" id="view-knowledge" aria-label="Library" hidden>
      <div class="view-inner">
        <h2 class="view-title">Library</h2>
        <p class="view-sub">Documents you uploaded. Click one to ask
          about it in chat. Backend data is never listed here.</p>
        <div class="list-rows" id="knowledge-list"></div>
        <p class="helper" id="knowledge-empty">No documents yet — upload a CV or PDF to build your Library.</p>
        <div class="dash-card" id="kb-slot" style="margin-top:16px"></div>
      </div>
    </section>

    <section class="view" id="view-templates" aria-label="Templates" hidden>
      <div class="view-inner">
        <h2 class="view-title">Templates</h2>
        <p class="view-sub">Ready-made prompts. Pick one and it fills the
          composer or asks straight away.</p>
        <div class="feature-grid" id="templates-grid">
          <button class="card-btn" type="button" data-template="cv-summary" aria-label="Template: CV summary"><strong>CV summary</strong><small>Summarise my uploaded CV</small></button>
          <button class="card-btn" type="button" data-template="resume-improve" aria-label="Template: improve my resume"><strong>Improve my resume</strong><small>Stronger bullets, skills and summary</small></button>
          <button class="card-btn" type="button" data-template="explain" aria-label="Template: explain simply"><strong>Explain simply</strong><small>Explain a topic like I'm new to it</small></button>
          <button class="card-btn" type="button" data-template="translate" aria-label="Template: translate any language"><strong>Translate any language</strong><small>Translate and explain, any language</small></button>
          <button class="card-btn" type="button" data-template="debug-code" aria-label="Template: debug my code"><strong>Debug my code</strong><small>Find and fix the bug (CodeMind-1B)</small></button>
          <button class="card-btn" type="button" data-template="explain-code" aria-label="Template: explain code"><strong>Explain code</strong><small>What does this code do?</small></button>
          <button class="card-btn" type="button" data-template="sql-query" aria-label="Template: SQL query"><strong>SQL query</strong><small>Write a query for my table</small></button>
          <button class="card-btn" type="button" data-template="python-function" aria-label="Template: Python function"><strong>Python function</strong><small>Write a function that…</small></button>
          <button class="card-btn" type="button" data-template="interview" aria-label="Template: interview prep"><strong>Interview prep</strong><small>Practice questions for any role</small></button>
        </div>
        <h2 class="view-title" style="margin-top:22px">Discover</h2>
        <p class="view-sub">Explore world topics with one click.</p>
        <div class="feature-grid">
          <button class="card-btn" type="button" data-discover="world" aria-label="Discover the world"><strong><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3z"/></svg> World</strong><small>Countries, capitals, history, culture</small></button>
          <button class="card-btn" type="button" data-discover="science" aria-label="Discover science"><strong><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M10 3h4M10 3v6l-5.5 9A2 2 0 0 0 6.2 21h11.6a2 2 0 0 0 1.7-3L14 9V3"/><path d="M7.5 15h9"/></svg> Science</strong><small>Space, physics, how things work</small></button>
          <button class="card-btn" type="button" data-discover="history" aria-label="Discover history"><strong><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m3 9 9-6 9 6M4 9v10M9 9v10M15 9v10M20 9v10M2 21h20M2 9h20"/></svg> History</strong><small>Empires, inventions, turning points</small></button>
          <button class="card-btn" type="button" data-discover="india" aria-label="Discover India"><strong><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 21s7-5.5 7-11a7 7 0 1 0-14 0c0 5.5 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/></svg> India</strong><small>States, festivals, ISRO, everyday life</small></button>
          <button class="card-btn" type="button" data-discover="careers" aria-label="Discover careers"><strong><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2M3 13h18"/></svg> Careers</strong><small>Resumes, interviews, skills</small></button>
          <button class="card-btn" type="button" data-discover="money" aria-label="Discover money in India"><strong><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M3 7a2 2 0 0 1 2-2h13v3"/><path d="M3 7v10a2 2 0 0 0 2 2h16a1 1 0 0 0 1-1v-8a1 1 0 0 0-1-1H5a2 2 0 0 1-2-2z"/><circle cx="16.5" cy="14" r="1"/></svg> Money · India</strong><small>UPI, savings, income-tax basics</small></button>
        </div>
      </div>
    </section>

    <section class="view" id="view-projects" aria-label="Projects" hidden>
      <div class="view-inner">
        <h2 class="view-title">Projects</h2>
        <p class="view-sub">Your saved chats, grouped by date. Open one to
          continue it, × to delete it.</p>
        <div id="projects-list"></div>
        <p class="helper" id="projects-empty">No saved chats yet.</p>
      </div>
    </section>



    <section class="view" id="view-research" aria-label="Research studio" hidden>
      <div class="view-inner"><h2 class="view-title">Research</h2>
      <p class="view-sub">Quick, deep or academic research with evidence, contradictions and what to verify. Online sources are used when configured; otherwise answers are honestly labelled general knowledge — sources are never invented.</p>
      <div class="studio-grid"><div class="studio-card"><h3>ResearchMind-1B</h3>
      <textarea id="studio-research-q" aria-label="Research question" placeholder="What do you want to research?"></textarea>
      <select id="studio-research-mode" aria-label="Research mode"><option value="quick">Quick research</option><option value="deep">Deep research</option><option value="academic">Academic research</option></select>
      <button class="btn small" id="studio-research-btn" type="button">Start research</button> <button class="btn ghost small" id="studio-sources-btn" type="button">Find cited sources</button><div class="tool-out" id="studio-sources-out" aria-live="polite"></div></div></div></div>
    </section>
    <section class="view" id="view-image" aria-label="Image Studio" hidden>
      <div class="view-inner"><h2 class="view-title">Image Studio</h2>
      <p class="view-sub">Generate images with VisionMind-1B (progress placeholder, download, variations via follow-ups). Retrieved photos are labelled with credit when generation is unavailable.</p>
      <div class="studio-grid">
      <div class="studio-card"><h3>VisionMind-1B</h3>
      <textarea id="studio-image-q" aria-label="Image prompt" placeholder="Describe the image… e.g. a cat with a banana in Hyderabad, poster style"></textarea>
      <select id="studio-image-style" aria-label="Image style"><option value="">Natural style</option><option>photorealistic</option><option>poster</option><option>illustration</option><option>logo</option><option>social media post</option></select>
      <button class="btn small" id="studio-image-btn" type="button">Generate image</button></div>
      <div class="studio-card soon-card"><h3>Video Studio · Coming soon</h3><p class="helper">Not available yet: no free video-generation provider is configured within the €0 budget, so we do not fake it. Image-to-video will arrive when a provider or our own model is hosted.</p><button class="btn ghost small" type="button" disabled aria-disabled="true">Video · coming soon</button></div>
      <div class="studio-card"><h3>Audio Studio</h3><p class="helper">Record in your browser, play/download it, dictate live speech to text, or read text aloud. Audio stays on your device; no server transcription is claimed.</p><textarea id="audio-text" aria-label="Audio studio text" placeholder="Dictated text appears here, or type text to read aloud…"></textarea><div class="row" style="margin-top:8px;flex-wrap:wrap;gap:8px"><button class="btn small" id="audio-record-btn" type="button">Record</button><button class="btn ghost small" id="audio-dictate-btn" type="button">Dictate</button><button class="btn ghost small" id="audio-speak-btn" type="button">Read aloud</button><button class="btn ghost small" id="audio-stop-btn" type="button">Stop voice</button></div><audio id="audio-player" controls style="width:100%;margin-top:10px" hidden></audio><div class="tool-out" id="audio-out" aria-live="polite"></div></div>
      </div></div>
    </section>
    <section class="view" id="view-code" aria-label="Code Studio" hidden>
      <div class="view-inner"><h2 class="view-title">Code Studio</h2>
      <p class="view-sub">CodeMind-1B writes, debugs and explains code with copy/download and a sandboxed JS/HTML preview in chat. Untrusted code is never run on the server.</p>
      <div class="studio-grid"><div class="studio-card"><h3>CodeMind-1B</h3>
      <textarea id="studio-code-q" aria-label="Coding task" placeholder="Build, debug or explain… paste code or describe the app"></textarea>
      <select id="studio-code-lang" aria-label="Programming language"><option value="">Any language</option><option>Python</option><option>JavaScript</option><option>TypeScript</option><option>SQL</option><option>HTML/CSS</option><option>Java</option></select>
      <button class="btn small" id="studio-code-btn" type="button">Ask CodeMind-1B</button></div></div></div>
    </section>
    <section class="view" id="view-design" aria-label="Design and Poster studio" hidden>
      <div class="view-inner"><h2 class="view-title">Design / Poster</h2>
      <p class="view-sub">Poster copy + generated image via the Agent Team poster pipeline. For logos and social posts, describe them in Image Studio.</p>
      <div class="studio-grid"><div class="studio-card"><h3>Poster maker</h3>
      <textarea id="studio-design-q" aria-label="Poster topic" placeholder="Poster topic, e.g. kidney health awareness camp"></textarea>
      <button class="btn small" id="studio-design-btn" type="button">Make poster</button>
      <div class="tool-out" id="studio-design-out" aria-live="polite"></div></div></div></div>
    </section>
    <section class="view" id="view-agents" aria-label="AI Agents" hidden>
      <div class="view-inner"><h2 class="view-title">Agents</h2>
      <p class="view-sub">Specialised agents, one workspace. Pick one, or let Auto switch per message. Agent Team and Compare live in Tools.</p>
      <div class="studio-grid">
      <div class="studio-card"><h3>Knov-1B</h3><p class="helper">Documents, world knowledge and chat with citations and abstention.</p><button class="btn small" type="button" data-agent-pick="knov-1b">Use Knov-1B</button></div>
      <div class="studio-card"><h3>CodeMind-1B</h3><p class="helper">Coding agent — write, debug, explain.</p><button class="btn small" type="button" data-agent-pick="codemind-1b">Use CodeMind-1B</button></div>
      <div class="studio-card"><h3>VisionMind-1B</h3><p class="helper">Image generation agent.</p><button class="btn small" type="button" data-agent-pick="visionmind-1b">Use VisionMind-1B</button></div>
      <div class="studio-card"><h3>ResearchMind-1B</h3><p class="helper">Evidence reports, comparisons, verification.</p><button class="btn small" type="button" data-agent-pick="researchmind-1b">Use ResearchMind-1B</button></div>
      <div class="studio-card"><h3>Agent Team &amp; Compare</h3><p class="helper">All agents collaborate, or answer side by side with Trust Panels.</p><button class="btn ghost small" type="button" data-view="tools">Open in Tools</button></div>
      <div class="studio-card"><h3>Custom Assistants</h3><p class="helper">Create your own assistant locally. Its instructions are added to every chat message until you deactivate it.</p><input id="custom-name" aria-label="Custom assistant name" placeholder="Name, e.g. Telugu Tutor" style="width:100%"><textarea id="custom-instructions" aria-label="Custom assistant instructions" placeholder="Instructions, e.g. Teach in simple Telugu with examples and one quiz question."></textarea><div class="row" style="margin-top:8px;gap:8px;flex-wrap:wrap"><button class="btn small" id="custom-save-btn" type="button">Save + activate</button><button class="btn ghost small" id="custom-off-btn" type="button">Deactivate</button></div><div class="tool-out" id="custom-out" aria-live="polite"></div></div>
      </div></div>
    </section>

    <section class="view" id="view-training" aria-label="Training dashboard" hidden>
      <div class="view-inner"><h2 class="view-title">Training Dashboard</h2>
      <p class="view-sub">Our own Knov model family. Static registry snapshot (updated 2026-12-15) — live training telemetry is not connected yet, so loss/GPU figures update when a run finishes, never faked.</p>
      <div class="studio-grid">
      <div class="studio-card"><h3>Knov-1B · training</h3><p class="helper">Base Qwen/Qwen2.5-1.5B-Instruct (1.5B parameters — product name says 1B, documented accurately; not 3B, not from scratch). QLoRA on Kaggle T4, 28,150 examples (SQuAD v2 20k + Dolly 8k + CV templates 150), 2 epochs. Loss/eval: pending run completion.</p></div>
      <div class="studio-card"><h3>VisionMind-1B · trained</h3><p class="helper">SD1.5 LoRA (~1.07B total), COCO 5,000 pairs, 1,500 steps, final loss 0.2168. CLIPScore 0.3216 → 0.3354. Adapter saved on Kaggle; hosting swap via IMAGE_BASE_URL pending.</p></div>
      <div class="studio-card"><h3>Versions</h3><p class="helper">Knov v1 training · v2 prepared (1,361 instruction examples, coding + conversation) · v3 Indian languages planned (~60k Indic mix). CodeMind/ResearchMind are agent personas over the shared engine today.</p></div>
      <div class="studio-card"><h3>Provider priority</h3><p class="helper">Own Knov models first (KNOV_* endpoint), then own-hosted LLM_*, then external NVIDIA/OpenAI fallbacks — always disclosed, never presented as proprietary.</p></div>
      </div></div>
    </section>

    <section class="view" id="view-tools" aria-label="Tools" hidden>
      <div class="view-inner">
        <h2 class="view-title">Tools</h2>
        <div class="tools-hero">
          <h3>What do you want to do?</h3>
          <p id="tools-count-line">Describe it in your own words. Knov selects
            the right backend tool, or browse every tool below.</p>
        </div>

        <div class="tools-composer" id="tools-composer">
          <label class="sr-only" for="tools-prompt">Describe the tool task</label>
          <textarea id="tools-prompt" rows="2"
            placeholder="Merge these PDFs, resize an image to 800px, calculate EMI, convert CSV to JSON…"></textarea>
          <div class="tools-composer-row">
            <button class="tools-plus" id="tools-plus-btn" type="button"
              aria-haspopup="menu" aria-expanded="false"
              aria-controls="tools-cap-menu" aria-label="Add files or choose a capability">
              <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 5v14M5 12h14"/></svg>
            </button>
            <button class="tools-mode-pill" id="tools-mode-pill" type="button"
              aria-label="Selected tool mode. Activate to browse tools">
              <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/></svg>
              <span id="tools-mode-label">Auto tool</span>
            </button>
            <button class="tools-run" id="tools-route-run-btn" type="button">
              Run tool
            </button>
          </div>
          <div class="tools-cap-menu" id="tools-cap-menu" role="menu"
            aria-label="Add or choose a capability" hidden></div>
          <input id="tools-file-input" type="file" multiple hidden
            aria-label="Choose files for the selected tool">
        </div>
        <div class="tools-attached" id="tools-attached" aria-live="polite"></div>
        <p class="tools-status" id="tools-status" aria-live="polite"></p>

        <div class="tools-searchbar">
          <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
          <label class="sr-only" for="tools-search">Search all backend tools</label>
          <input id="tools-search" type="search" autocomplete="off"
            placeholder="Search tools — PDF, image, CSV, QR, EMI…">
          <span class="tools-kbd" aria-hidden="true">Ctrl K</span>
        </div>

        <div class="tools-layout">
          <nav class="tools-rail" id="tools-rail" aria-label="Tool categories"></nav>
          <div class="tools-catalog" id="tools-catalog" aria-live="polite">
            <div class="tools-empty">Loading backend tools…</div>
          </div>
          <aside class="tools-workspace" id="tools-workspace"
            aria-label="Selected tool workspace">
            <h3 id="tools-selected-name">Auto tool</h3>
            <p class="helper" id="tools-selected-desc">
              Write a prompt above, or select a tool from the list.
              Files and text stay in memory for this request only.
            </p>
            <div class="tools-field">
              <label>Files</label>
              <button class="tools-drop" id="tools-drop-btn" type="button">
                <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 16V4m0 0 4 4m-4-4L8 8"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>
                <span><strong>Add files</strong>
                <small id="tools-file-hint">Up to 10 files · 10 MB each · 20 MB total</small></span>
              </button>
            </div>
            <div class="tools-field">
              <label for="tools-text">Text / data</label>
              <textarea id="tools-text"
                placeholder="Paste text, CSV, JSON, code or a URL…"></textarea>
            </div>
            <div class="tools-field">
              <label for="tools-secondary">Second text (compare / CV / job)</label>
              <textarea id="tools-secondary"
                placeholder="Second version, job description, or other paired text…"></textarea>
            </div>
            <div class="tools-field">
              <label for="tools-params">Options (JSON, optional)</label>
              <textarea id="tools-params" spellcheck="false"
                placeholder='{"pages":"1-3","angle":90}'></textarea>
              <p class="helper" id="tools-params-hint" style="margin:7px 0 0"></p>
            </div>
            <button class="tools-run" id="tools-run-btn" type="button">
              Run selected tool
            </button>
          </aside>
        </div>

        <section class="tools-result" id="tools-result" hidden
          aria-label="Tool result" aria-live="polite"></section>

        <h3 class="tools-studios-title">AI studios</h3>
        <p class="tools-studios-sub">Agent-powered document, exam, poster,
          team and timeline tools.</p>
        <div class="tool-grid">
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg> Document X-Ray</h3>
            <textarea id="xray-text" aria-label="Document text for X-Ray"
              placeholder="Paste document text…"></textarea>
            <div class="row" style="margin-top:8px">
              <button class="btn small" id="xray-btn" type="button">Run X-Ray</button>
            </div>
            <div class="tool-out" id="xray-out" aria-live="polite"></div>
          </div>
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/></svg> CV-to-Job Match</h3>
            <textarea id="cv-text" aria-label="Your CV text"
              placeholder="Paste your CV text…"></textarea>
            <textarea id="job-text" aria-label="Job description text"
              placeholder="Paste the job description…" style="margin-top:8px"></textarea>
            <div class="row" style="margin-top:8px">
              <button class="btn small" id="cv-match-btn" type="button">Match CV</button>
            </div>
            <div class="tool-out" id="cv-match-out" aria-live="polite"></div>
          </div>
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m2 9 10-5 10 5-10 5z"/><path d="M6 11.5V16c0 1.7 2.7 3 6 3s6-1.3 6-3v-4.5M22 9v5"/></svg> Exam Mode</h3>
            <textarea id="exam-text" aria-label="Notes for Exam Mode"
              placeholder="Paste notes / document text…"></textarea>
            <div class="row" style="margin-top:8px">
              <button class="btn small" id="exam-btn" type="button">Make flashcards + quiz</button>
            </div>
            <div id="exam-out"></div>
          </div>
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/></svg> Agent Team Poster</h3>
            <p class="helper">Knov-1B writes the copy, VisionMind-1B
              generates the image.</p>
            <textarea id="poster-topic" aria-label="Poster topic"
              placeholder="Poster topic, e.g. Sri Kamala Hospital kidney health camp"></textarea>
            <div class="row" style="margin-top:8px">
              <button class="btn small" id="poster-btn" type="button">Make poster</button>
            </div>
            <div class="tool-out" id="poster-out" aria-live="polite"></div>
          </div>
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 5a3.5 3.5 0 0 1 0 6.6M17.5 14.5A6.5 6.5 0 0 1 21.5 20"/></svg> Agent Team</h3>
            <p class="helper">ResearchMind + Knov + CodeMind +
              VisionMind collaborate on one task, step by step.</p>
            <textarea id="team-task" aria-label="Agent Team task"
              placeholder="Task, e.g. Build a Python expense tracker app with a poster"></textarea>
            <div class="row" style="margin-top:8px">
              <button class="btn small" id="team-btn" type="button">Run Agent Team</button>
            </div>
            <div class="tool-out" id="team-out" aria-live="polite"></div>
          </div>
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 3v18M6 21h12M12 6H5m7 0h7M5 6l-2.5 6a3.5 3.5 0 0 0 5 0zM19 6l-2.5 6a3.5 3.5 0 0 0 5 0z"/></svg> Compare Agents</h3>
            <p class="helper">Same question, agents side by side,
              best Trust Panel highlighted.</p>
            <textarea id="compare-q" aria-label="Compare question"
              placeholder="Question to compare agents on…"></textarea>
            <div class="row" style="margin-top:8px">
              <button class="btn small" id="compare-btn" type="button">Compare</button>
            </div>
            <div class="tool-out" id="compare-out" aria-live="polite"></div>
          </div>
          <div class="dash-card"><h3>Document Compare</h3><textarea id="compare-a" aria-label="First document" placeholder="First version…"></textarea><textarea id="compare-b" aria-label="Second document" placeholder="Second version…" style="margin-top:8px"></textarea><div class="row" style="margin-top:8px"><button class="btn small" id="doc-compare-btn" type="button">Compare documents</button></div><div class="tool-out" id="doc-compare-out" aria-live="polite"></div></div>
          <div class="dash-card"><h3>Invoice / Field Extractor</h3><p class="helper">Dates, amounts, invoice number, contacts and IDs from OCR or pasted text.</p><textarea id="fields-text" aria-label="Invoice text" placeholder="Paste invoice / receipt / OCR text…"></textarea><div class="row" style="margin-top:8px"><button class="btn small" id="fields-btn" type="button">Extract fields</button></div><div class="tool-out" id="fields-out" aria-live="polite"></div></div>
          <div class="dash-card"><h3>Table / CSV Analyzer</h3><p class="helper">Rows, columns, missing values, numeric totals/averages and top values.</p><textarea id="table-text" aria-label="CSV table" placeholder="name,marks\nAsha,90\nRavi,80"></textarea><div class="row" style="margin-top:8px"><button class="btn small" id="table-btn" type="button">Analyze table</button></div><div class="tool-out" id="table-out" aria-live="polite"></div></div>
          <div class="dash-card">
            <h3><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/></svg> Memory Timeline</h3>
            <p class="helper">Your memories, chats and documents in order.</p>
            <div class="row">
              <button class="btn small" id="timeline-btn" type="button">Load timeline</button>
            </div>
            <div class="tool-out" id="timeline-out" aria-live="polite"></div>
          </div>
        </div>
      </div>
    </section>

    <section class="view" id="view-settings" aria-label="Settings" hidden>
      <div class="view-inner">
        <h2 class="view-title">Settings</h2>
        <p class="view-sub">Language, images, documents, memory and your account.</p>
        <div class="settings-grid">
          <div class="dash-card">
            <h3>Preferences</h3>
            <label class="f" for="settings-source">Document filter</label>
            <select id="settings-source" title="Limit answers to your documents, or search everything"
              aria-label="Settings document filter">
              <option value="">Auto — everything</option>
            </select>
            <label class="toggle-line">
              <input type="checkbox" id="settings-images" checked>
              <span>Images in answers<small>Include credited pictures when relevant (Web Search chip).</small></span>
            </label>
            <div class="row" style="margin-top:12px">
              <span class="helper" style="margin:0">Language</span>
              <span class="lang" role="group" aria-label="Settings language">
                <button type="button" id="settings-lang-en" aria-pressed="true" aria-label="Settings language English">EN</button>
                <button type="button" id="settings-lang-de" aria-pressed="false" aria-label="Settings language German">DE</button>
              </span>
              <button class="btn ghost small" id="settings-theme-btn" type="button"
                title="Toggle light / dark theme" aria-label="Toggle theme in settings"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5z"/></svg> Theme</button>
            </div>
            <div class="row" style="margin-top:14px">
              <button class="btn ghost small" id="settings-clear-chats" type="button"
                title="Delete all saved chats" aria-label="Clear all chats in settings">Clear chats</button>
              <button class="btn danger small" id="settings-clear-uploads" type="button"
                title="Remove uploaded documents" aria-label="Clear uploads in settings">Clear uploads</button>
            </div>
          </div>
          <div class="dash-card">
            <h3>Memory</h3>
            <p class="helper" id="memory-note">Sign in to save facts Knov-1B should remember about you.</p>
            <div class="list-rows" id="memory-list"></div>
            <div class="memory-add">
              <input type="text" id="memory-input" maxlength="500"
                placeholder="e.g. I live in Hyderabad and prefer Telugu replies"
                title="A fact to remember" aria-label="New memory fact">
              <button class="btn small" id="memory-add-btn" type="button"
                title="Save this fact to memory" aria-label="Add memory">Add</button>
            </div>
          </div>
          <div class="dash-card">
            <h3>Account</h3>
            <p class="helper" id="account-info">You are browsing as a guest. Chats stay in this browser.</p>
            <details><summary class="helper" style="cursor:pointer">Engine details</summary><p class="helper" id="account-db"></p>
            <p class="helper" id="visionmind-engine"></p>
            <p class="helper" id="researchmind-engine"></p>
            <p class="helper" id="decider-status"></p>
            <p class="helper" id="whatsapp-status"></p></details>
            <label class="toggle-line">
              <input type="checkbox" id="privacy-mode">
              <span>Offline Privacy Mode<small>Local-only guest flow:
                nothing saved to the database or memory.</small></span>
            </label>
            <label class="f" for="reply-language">Reply language</label>
            <select id="reply-language" aria-label="Reply language">
              <option value="auto" selected>Auto (detect my language)</option>
              <option value="en">English</option>
              <option value="hi">हिन्दी (Hindi)</option>
              <option value="te">తెలుగు (Telugu)</option>
              <option value="ta">தமிழ் (Tamil)</option>
              <option value="kn">ಕನ್ನಡ (Kannada)</option>
              <option value="ml">മലയാളം (Malayalam)</option>
              <option value="mr">मराठी (Marathi)</option>
              <option value="bn">বাংলা (Bengali)</option>
              <option value="gu">ગુજરાતી (Gujarati)</option>
              <option value="pa">ਪੰਜਾਬੀ (Punjabi)</option>
              <option value="or">ଓଡ଼ିଆ (Odia)</option>
              <option value="as">অসমীয়া (Assamese)</option>
              <option value="ur">اردو (Urdu)</option>
              <option value="sa">संस्कृतम् (Sanskrit)</option>
              <option value="de">Deutsch (German)</option>
            </select>
            <p class="helper">Auto: replies in your prompt language, English by default. Mention a language in your prompt to switch.</p>
            <div class="row">
              <button class="btn small" id="account-auth-btn" type="button"
                title="Sign in or create an account" aria-label="Sign in from settings">Sign in</button>
            </div>
            <p class="helper" style="margin-top:10px">Free Plan · Pro coming soon.
              No API key is asked for in this browser; AI is configured on the server.</p>
          </div>
          <div class="dash-card" id="more-tools-card">
            <h3>More tools</h3>
            <p class="helper">Everything optional lives here, so the message box stays simple: attach, model, mic and send.</p>
            <label class="auto-toggle" title="Auto switch agents per message — coding to CodeMind-1B, images to VisionMind-1B, research to ResearchMind-1B; off: locked">
              <span id="auto-label">Auto</span>
              <span class="switch switch-small">
                <input type="checkbox" id="auto-toggle" checked aria-labelledby="auto-label"
                  aria-label="Auto switch agents">
                <span class="track" aria-hidden="true"></span>
              </span>
            </label>
        <div class="toolbar" aria-label="Answer settings">
          <span class="tool">
            <span id="images-label">Images</span>
            <span class="switch">
              <input type="checkbox" id="images" checked aria-labelledby="images-label"
                title="Images on/off — include credited pictures in answers when relevant">
              <span class="track" aria-hidden="true"></span>
            </span>
            <span id="images-state">on</span>
          </span>
          <label class="tool" for="source">
            <span>Documents</span>
            <select id="source" title="Limit answers to your documents, or search everything"
              aria-label="Source filter — which documents to search">
              <option value="">Auto — everything</option>
            </select>
          </label>
          <span class="tool">
            <span id="lang-label">Language</span>
            <span class="lang" role="group" aria-labelledby="lang-label">
              <button type="button" id="lang-en" aria-pressed="true"
                title="Answer language: English" aria-label="Language English">EN</button>
              <button type="button" id="lang-de" aria-pressed="false"
                title="Antwortsprache: Deutsch" aria-label="Language German, Deutsch">DE</button>
            </span>
            <select id="reply-language-quick" class="lang-select"
              aria-label="Reply language, Indian languages"
              title="Reply language — Auto replies in your prompt language, English by default">
              <option value="auto" selected><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3z"/></svg> Auto</option>
              <option value="en">English</option>
              <option value="hi">हिन्दी</option><option value="te">తెలుగు</option>
              <option value="ta">தமிழ்</option><option value="kn">ಕನ್ನಡ</option>
              <option value="ml">മലയാളം</option><option value="mr">मराठी</option>
              <option value="bn">বাংলা</option><option value="gu">ગુજરાતી</option>
              <option value="pa">ਪੰਜਾਬੀ</option><option value="or">ଓଡ଼ିଆ</option>
              <option value="as">অসমীয়া</option><option value="ur">اردو</option>
              <option value="sa">संस्कृतम्</option><option value="de">Deutsch</option>
            </select>
          </span>
        </div>
        <div class="composer-chips" aria-label="Composer tools">
          <button class="chip" type="button" id="chip-attach"
            title="Attach a file — CV, PDF, DOCX or image for OCR"
            aria-label="Attach File"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m21 12.5-8.5 8.5a5.5 5.5 0 0 1-7.8-7.8L13 5a3.7 3.7 0 0 1 5.2 5.2l-8.2 8.2a1.8 1.8 0 0 1-2.6-2.6L14 9.2"/></svg> Attach File</button>
          <button class="chip" type="button" id="chip-web" aria-pressed="true"
            title="Images — include credited pictures in answers"
            aria-label="Images toggle"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/></svg> Images</button>
          <button class="chip" type="button" id="chip-code" aria-pressed="false"
            title="Code Mode — lock to CodeMind-1B coding agent"
            aria-label="Code Mode toggle"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m8 8-4 4 4 4M16 8l4 4-4 4M13 5l-2 14"/></svg> Code Mode</button>
          <button class="chip" type="button" id="chip-voice"
            title="Voice input (browser speech recognition)" aria-label="Voice Input"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg> Voice</button>
          <button class="chip" type="button" id="chip-research" aria-pressed="false"
            title="Research Mode — lock to ResearchMind-1B evidence reports"
            aria-label="Research Mode toggle"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg> Research</button>
          <button class="chip" type="button" id="chip-team" aria-pressed="false"
            title="Agent Team — all agents collaborate on your next message"
            aria-label="Agent Team toggle"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 5a3.5 3.5 0 0 1 0 6.6M17.5 14.5A6.5 6.5 0 0 1 21.5 20"/></svg> Agent Team</button>
          <button class="chip" type="button" id="chip-compare" aria-pressed="false"
            title="Compare — Knov vs ResearchMind side by side"
            aria-label="Compare agents toggle"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 3v18M6 21h12M12 6H5m7 0h7M5 6l-2.5 6a3.5 3.5 0 0 0 5 0zM19 6l-2.5 6a3.5 3.5 0 0 0 5 0z"/></svg> Compare</button>
          <button class="chip" type="button" id="chip-ab" aria-pressed="false"
            title="A/B Train — two answers, you choose the better one to train Knov"
            aria-label="A/B training toggle"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 3v18M6 21h12M12 6H5m7 0h7M5 6l-2.5 6a3.5 3.5 0 0 0 5 0zM19 6l-2.5 6a3.5 3.5 0 0 0 5 0z"/></svg> A/B Train</button>
          <button class="chip" type="button" id="chip-image"
            title="Generate an image with VisionMind-1B — prefixes your prompt"
            aria-label="Generate Image"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/></svg> Generate Image</button>
        </div>
          </div>
          <div class="dash-card" id="answers-slot"></div>
          <div class="dash-card" id="ai-slot"></div>
        </div>
      </div>
    </section>

    <div class="chat" id="chat" hidden role="region" aria-label="Conversation" aria-busy="false">
      <div class="chat-inner" id="chat-inner">
        <div class="empty" id="empty">
          <div class="logo-mark" aria-hidden="true"></div>
          <h2>How can I help?</h2>
          <p>Ask about India and the world, science, money and everyday
             life, upload a document, write code, generate an image, or
             just chat — in your language, English by default.</p>
          <div class="cards">
            <button class="card-btn" type="button" data-action="world"
              title="Ask about the world — fills in an example question"
              aria-label="Ask about the world">
              <span class="ci" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9S14.5 18.4 12 21c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3z"/></svg></span>
              <strong>Ask about the world</strong>
              <small>India, the world, science, history…</small>
            </button>
            <button class="card-btn" type="button" data-action="cv"
              title="Upload your CV for a summary, skills and improvements"
              aria-label="Upload your CV">
              <span class="ci" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5z"/><path d="M14 3v5h5M9 13h6M9 17h6"/></svg></span>
              <strong>Upload your CV</strong>
              <small>Summary, skills and how to improve it</small>
            </button>
            <button class="card-btn" type="button" data-action="pdf"
              title="Upload a PDF and get a summary of it"
              aria-label="Summarise a PDF">
              <span class="ci" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h10"/></svg></span>
              <strong>Summarise a PDF</strong>
              <small>Upload a PDF, get the key points with citations</small>
            </button>
            <button class="card-btn" type="button" data-action="code"
              title="Write code with CodeMind-1B — the coding agent"
              aria-label="Write code with CodeMind-1B">
              <span class="ci" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m8 8-4 4 4 4M16 8l4 4-4 4M13 5l-2 14"/></svg></span>
              <strong>Write code</strong>
              <small>CodeMind-1B writes, debugs &amp; explains code</small>
            </button>
            <button class="card-btn" type="button" data-action="chat"
              title="Just chat — jokes, opinions, advice, stories"
              aria-label="Just chat">
              <span class="ci" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12a8 8 0 0 1-8 8H4l2-3a8 8 0 1 1 15-5z"/></svg></span>
              <strong>Just chat</strong>
              <small>Jokes, opinions, advice, stories &amp; poems</small>
            </button>
            <button class="card-btn" type="button" data-action="images"
              title="Find images with source and licence credit"
              aria-label="Find images">
              <span class="ci" aria-hidden="true"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/></svg></span>
              <strong>Find images</strong>
              <small>Pictures with source &amp; licence attribution</small>
            </button>
          </div>
          <p class="chips-label">Try an example</p>
          <div class="chips" id="chips"></div>
        </div>
      </div>
    </div>

    <div class="composer" id="composer">
      <div class="composer-inner">
        <p class="status" id="composer-status" aria-live="polite"></p>
        <div class="progress" id="progress" role="progressbar" aria-label="Upload or OCR progress"
          aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div id="progress-fill"></div></div>
        <form id="form" onsubmit="return false">
          <div class="composer-box">
            <textarea id="q" rows="1" maxlength="8000" autocomplete="off"
              placeholder="Message Knov-1B…"
              title="Type in any language — replies follow your prompt, English by default"
              aria-label="Message Knov-1B" aria-describedby="composer-hint"></textarea>
            <div class="composer-row">
            <button class="icon-btn" id="attach-btn" type="button" aria-haspopup="menu" aria-expanded="false" aria-controls="attach-menu"
              title="Attach — upload a CV/PDF/DOCX, an image for OCR, or paste a job description"
              aria-label="Attach or add a document"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 5v14M5 12h14"/></svg></button>
            <div class="menu" id="attach-menu" role="menu" aria-label="Attach or add" hidden>
              <button class="menu-item" type="button" role="menuitem" data-attach="doc"
                title="Upload CV, PDF or DOCX"
                aria-label="Upload CV, PDF or DOCX — add a document to ask questions about">
                <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 16V4m0 0 4 4m-4-4L8 8"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg></span>
                <span>
                  <span class="mi-title">Upload CV / PDF / DOCX</span>
                  <span class="mi-sub">Add a document to ask questions about · max 10 MB</span>
                </span>
              </button>
              <button class="menu-item" type="button" role="menuitem" data-attach="image"
                title="Upload an image for OCR — text is read in your browser"
                aria-label="Upload image for OCR — photo or scan, text read in your browser">
                <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/></svg></span>
                <span>
                  <span class="mi-title">Upload image for OCR</span>
                  <span class="mi-sub">Photo or scan · text is read in your browser</span>
                </span>
              </button>
              <button class="menu-item" type="button" role="menuitem" data-attach="jd"
                title="Paste a job description to match against your CV"
                aria-label="Paste job description — match it against your CV">
                <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2"/></svg></span>
                <span>
                  <span class="mi-title">Paste job description</span>
                  <span class="mi-sub">Match its requirements against your CV</span>
                </span>
              </button>
              <p class="menu-foot">Scanned PDFs and images are OCRed in your
                browser — only the extracted text is sent. You can also drag
                &amp; drop a file anywhere on this page.</p>
            </div>
            <button class="instant-pill" id="instant-btn" type="button"
              aria-pressed="false"
              title="Instant — fastest replies: shorter search, no extras"
              aria-label="Instant speed mode"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M13 2 4.5 13.5H11L9.5 22 19 10h-6.5L13 2z"/></svg><span>Instant</span></button>
            <div class="model-wrap">
              <button class="model-pill" id="model-pill" type="button" aria-haspopup="menu" aria-expanded="false" aria-controls="model-menu"
                title="Choose model — Auto, Knov-1B, CodeMind-1B, VisionMind-1B or ResearchMind-1B"
                aria-label="Model selector, currently Auto">Auto · Knov-1B <span aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m6 9 6 6 6-6"/></svg></span></button>
        <div class="menu" id="model-menu" role="menu" aria-label="Choose a model" hidden>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="true"
            data-model="auto"
            title="Auto — Knov-1B chat/documents, CodeMind-1B coding, VisionMind-1B images, ResearchMind-1B research"
            aria-label="Auto, selected. Automatically switches between Knov-1B, CodeMind-1B, VisionMind-1B and ResearchMind-1B">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 12a8 8 0 0 1 14-5l2 2M20 12a8 8 0 0 1-14 5l-2-2"/><path d="M20 4v5h-5M4 20v-5h5"/></svg></span>
            <span>
              <span class="mi-title">Auto</span>
              <span class="mi-sub">Switches agent automatically per message</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="false"
            data-model="knov-1b"
            title="Knov-1B — the active model"
            aria-label="Knov-1B. Fast, documents, world knowledge and chat">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M13 2 4.5 13.5H11L9.5 22 19 10h-6.5L13 2z"/></svg></span>
            <span>
              <span class="mi-title">Knov-1B</span>
              <span class="mi-sub">Fast · documents + world knowledge</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="false"
            data-model="codemind-1b"
            title="CodeMind-1B — coding agent, coding only"
            aria-label="CodeMind-1B coding agent. Write, debug and explain code only">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m8 8-4 4 4 4M16 8l4 4-4 4M13 5l-2 14"/></svg></span>
            <span>
              <span class="mi-title">CodeMind-1B</span>
              <span class="mi-sub">Coding Agent · write, debug, explain code</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="false"
            data-model="visionmind-1b"
            title="VisionMind-1B — image generation agent, images only"
            aria-label="VisionMind-1B image generation agent. Describe a picture to generate it">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.6"/><path d="m21 15-4.5-4.5L9 18"/></svg></span>
            <span>
              <span class="mi-title">VisionMind-1B</span>
              <span class="mi-sub">Image Agent · generate pictures from text</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="false"
            data-model="researchmind-1b"
            title="ResearchMind-1B — research agent, evidence reports"
            aria-label="ResearchMind-1B research agent. Latest, compare and investigate with evidence">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg></span>
            <span>
              <span class="mi-title">ResearchMind-1B</span>
              <span class="mi-sub">Research Agent · latest · compare · evidence</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="false"
            data-model="deepseek"
            title="DeepSeek — third-party provider via Hugging Face / NVIDIA"
            aria-label="DeepSeek, third-party provider. Deep reasoning and complex coding">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg></span>
            <span>
              <span class="mi-title">DeepSeek <span class="badge-soon">Third-party</span></span>
              <span class="mi-sub">Deep reasoning · HF / NVIDIA provider</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item" type="button" role="menuitemradio" aria-checked="false"
            data-model="gpt-oss"
            title="gpt-oss-20b — third-party OpenAI open-weight model, not ChatGPT"
            aria-label="gpt-oss-20b, third-party provider">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 3"/></svg></span>
            <span>
              <span class="mi-title">gpt-oss-20b <span class="badge-soon">Third-party</span></span>
              <span class="mi-sub">OpenAI open-weight · not ChatGPT</span>
            </span>
            <span class="check" aria-hidden="true"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="m4 12.5 5 5L20 6.5"/></svg></span>
          </button>
          <button class="menu-item disabled" type="button" role="menuitemradio" aria-checked="false"
            aria-disabled="true" data-model="knov-2b"
            title="Knov-2B — coming soon, not available yet"
            aria-label="Knov-2B, coming soon, not available yet">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg></span>
            <span>
              <span class="mi-title">Knov-2B <span class="badge-soon">Coming soon</span></span>
              <span class="mi-sub">Larger model, in training</span>
            </span>
          </button>
          <button class="menu-item disabled" type="button" role="menuitemradio" aria-checked="false"
            aria-disabled="true" data-model="knov-3b"
            title="Knov-3B — coming soon, not available yet"
            aria-label="Knov-3B, coming soon, not available yet">
            <span class="mi-icon" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg></span>
            <span>
              <span class="mi-title">Knov-3B <span class="badge-soon">Coming soon</span></span>
              <span class="mi-sub">Larger model, in training</span>
            </span>
          </button>
          <p class="menu-foot">Auto picks Knov-1B for documents/chat,
            CodeMind-1B for coding, VisionMind-1B for image generation
            and ResearchMind-1B for latest/compare research.
            Product names, not parameter-count
            claims. Knov-2B/3B are in training, not selectable yet.</p>
            </div>
            </div>
            <div class="composer-spacer" aria-hidden="true"></div>
            <button class="icon-btn" id="mic-btn" type="button"
              title="Voice input (browser speech recognition)" aria-label="Voice input">
              <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>
            </button>
            <button id="stop-btn" type="button" hidden title="Stop generation" aria-label="Stop generation"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="6" y="6" width="12" height="12" rx="1"/></svg></button>
            <button id="send-btn" type="submit"
              title="Send message (Enter)" aria-label="Send message">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5m0 0-6 6m6-6 6 6"/></svg>
            </button>
            </div>
          </div>
        </form>
        <input type="file" id="file" hidden
          accept=".pdf,.docx,.txt,.md,.csv,.json,.jsonl,.png,.jpg,.jpeg,.webp">

        <p class="hint" id="composer-hint">Knov-1B can make mistakes. Document answers
          cite sources; check important info. · Enter to send ·
          Shift+Enter for a new line ·
          <span id="mode-hint">Checking AI mode…</span></p>
      </div>
    </div>
  </main>
</div>

<div class="toast" id="toast" role="status" aria-live="polite" hidden></div>
<div class="sr-only" id="sr-announcer" aria-live="polite" aria-atomic="true"></div>
<div class="modal-overlay" id="auth-modal" hidden role="dialog" aria-modal="true"
  aria-label="Sign in or create an account">
  <div class="modal">
    <button class="modal-close" id="auth-close" type="button"
      title="Close" aria-label="Close sign in"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M6 6l12 12M18 6 6 18"/></svg></button>
    <h2 id="auth-title">Welcome back</h2>
    <p class="helper">Sign in to sync chats, documents and memory across
      devices. Guests keep working with chats in this browser.</p>
    <div class="auth-tabs" role="group" aria-label="Login or sign up">
      <button type="button" id="auth-tab-login" aria-pressed="true">Log in</button>
      <button type="button" id="auth-tab-signup" aria-pressed="false">Sign up</button>
    </div>
    <form id="auth-form" onsubmit="return false">
      <div id="auth-name-row" hidden>
        <label class="f" for="auth-name">Name</label>
        <input type="text" id="auth-name" autocomplete="name" maxlength="120"
          placeholder="Your name" aria-label="Your name">
      </div>
      <label class="f" for="auth-email">Email</label>
      <input type="email" id="auth-email" autocomplete="email" required maxlength="254"
        placeholder="you@example.com" aria-label="Email">
      <label class="f" for="auth-password">Password</label>
      <input type="password" id="auth-password" autocomplete="current-password" required
        minlength="6" maxlength="200" placeholder="Your password" aria-label="Password">
      <p class="auth-error" id="auth-error" role="alert"></p>
      <button class="btn" id="auth-submit" type="submit">Log in</button>
    </form>
  </div>
</div>
<div class="drop-overlay" id="drop-overlay" aria-hidden="true">
  <div class="drop-box">
    <strong>Drop to upload</strong>
    <span>CV, PDF, DOCX, text or image (OCR in your browser) · max 10 MB.<br>
    It stays in server memory for this session only.</span>
  </div>
</div>
<script>
/* v10.3 error boundary: surface init failures as a toast instead of
   a silently dead page. Registered before the main script runs. */
window.addEventListener("error", function (e) {
  var t = document.getElementById("toast");
  if (t && !window.__dmReady) {
    t.textContent = "Something failed to load — please reload the page.";
    t.className = "toast err"; t.hidden = false;
  }
});
</script>
<script>
"use strict";
/* v10: storage may be blocked (private mode) — fall back to memory
   so the whole app never dies on first localStorage access. */
try { localStorage.setItem("__dm_probe","1"); localStorage.removeItem("__dm_probe"); }
catch (e) {
  const mem = {};
  const shim = { getItem:k=>k in mem?mem[k]:null, setItem:(k,v)=>{mem[k]=String(v);},
    removeItem:k=>{delete mem[k];}, clear:()=>{Object.keys(mem).forEach(k=>delete mem[k]);} };
  try { Object.defineProperty(window,"localStorage",{value:shim}); } catch (e2) {}
}
const ICON_PATHS={"home": '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1z"/>', "chat": '<path d="M21 12a8 8 0 0 1-8 8H4l2-3a8 8 0 1 1 15-5z"/>', "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>', "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 6.5 22H20v-5"/>', "bookmark": '<path d="M6 3h12v18l-6-4-6 4z"/>', "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>', "tool": '<path d="M14.7 6.3a4 4 0 0 0-5.4 5L3 17.6V21h3.4l6.3-6.3a4 4 0 0 0 5-5.4l-2.8 2.8-2.4-.6-.6-2.4z"/>', "settings": '<circle cx="12" cy="12" r="3"/><path d="M19 12a7 7 0 0 0-.1-1.2l2-1.6-2-3.4-2.4 1a7 7 0 0 0-2-1.2L14 3h-4l-.5 2.6a7 7 0 0 0-2 1.2l-2.4-1-2 3.4 2 1.6A7 7 0 0 0 5 12c0 .4 0 .8.1 1.2l-2 1.6 2 3.4 2.4-1a7 7 0 0 0 2 1.2L10 21h4l.5-2.6a7 7 0 0 0 2-1.2l2.4 1 2-3.4-2-1.6c.1-.4.1-.8.1-1.2z"/>', "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>', "image": '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.8"/><path d="m5 19 5-5 3 3 3-3 3 3"/>', "code": '<path d="m8 8-4 4 4 4M16 8l4 4-4 4M13 5l-2 14"/>', "palette": '<circle cx="12" cy="12" r="9"/><circle cx="8.5" cy="10" r="1"/><circle cx="12" cy="7.5" r="1"/><circle cx="15.5" cy="10" r="1"/><path d="M12 21c4 0 3-3 6-3a3 3 0 0 0 3-3"/>', "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>', "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0M16 5a3.5 3.5 0 0 1 0 6.6M17.5 14.5A6.5 6.5 0 0 1 21.5 20"/>', "chart": '<path d="M4 20V10M10 20V4M16 20v-8M22 20H2"/>', "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>', "compass": '<circle cx="12" cy="12" r="9"/><path d="m15.5 8.5-2 5-5 2 2-5z"/>', "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9s-1.3 6.4-3.8 9c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3z"/>', "flask": '<path d="M10 3h4M10 3v6l-5.5 9A2 2 0 0 0 6.2 21h11.6a2 2 0 0 0 1.7-3L14 9V3"/><path d="M7.5 15h9"/>', "landmark": '<path d="m3 9 9-6 9 6M4 9v10M9 9v10M15 9v10M20 9v10M2 21h20M2 9h20"/>', "pin": '<path d="M12 21s7-5.5 7-11a7 7 0 1 0-14 0c0 5.5 7 11 7 11z"/><circle cx="12" cy="10" r="2.5"/>', "briefcase": '<rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2M3 13h18"/>', "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>', "grad": '<path d="m2 9 10-5 10 5-10 5z"/><path d="M6 11.5V16c0 1.7 2.7 3 6 3s6-1.3 6-3v-4.5M22 9v5"/>', "scale": '<path d="M12 3v18M6 21h12M12 6H5m7 0h7M5 6l-2.5 6a3.5 3.5 0 0 0 5 0zM19 6l-2.5 6a3.5 3.5 0 0 0 5 0z"/>', "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/>', "moon": '<path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5z"/>', "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>', "upload": '<path d="M12 16V4m0 0 4 4m-4-4L8 8"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>', "download": '<path d="M12 4v12m0 0 4-4m-4 4-4-4"/><path d="M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2"/>', "paperclip": '<path d="m21 12.5-8.5 8.5a5.5 5.5 0 0 1-7.8-7.8L13 5a3.7 3.7 0 0 1 5.2 5.2l-8.2 8.2a1.8 1.8 0 0 1-2.6-2.6L14 9.2"/>', "mic": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>', "sparkle": '<path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>', "thumbup": '<path d="M7 22V11H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1h3l4-6c1.5 0 2.5 1 2.5 2.5L13 9h7a2 2 0 0 1 2 2.4l-1.2 7A2 2 0 0 1 18.8 20H7z"/>', "thumbdown": '<path d="M17 2v11h3a1 1 0 0 1 1 1v1a1 1 0 0 1-1 1h-3l-4 6c-1.5 0-2.5-1-2.5-2.5L11 15H4a2 2 0 0 1-2-2.4l1.2-7A2 2 0 0 1 5.2 4H17z"/>', "volume": '<path d="M11 5 6 9H3v6h3l5 4zM15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/>', "refresh": '<path d="M20 12a8 8 0 1 1-2.3-5.6L20 8"/><path d="M20 3v5h-5"/>', "shield": '<path d="M12 3 5 5.5v5c0 4.8 3 8.2 7 10 4-1.8 7-5.2 7-10v-5z"/><path d="m9 12 2 2 4-4"/>', "lock": '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>', "check": '<path d="m4 12.5 5 5L20 6.5"/>', "x": '<path d="M6 6l12 12M18 6 6 18"/>', "star": '<path d="m12 3 2.7 5.6 6.1.8-4.5 4.2 1.1 6-5.4-2.9-5.4 2.9 1.1-6L3.2 9.4l6.1-.8z"/>', "play": '<path d="m7 4 13 8-13 8z"/>', "stop": '<rect x="6" y="6" width="12" height="12" rx="1"/>', "chev": '<path d="m6 9 6 6 6-6"/>', "plus": '<path d="M12 5v14M5 12h14"/>', "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>', "edit": '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>', "warn": '<path d="M12 3 2.5 20h19z"/><path d="M12 10v4m0 3h.01"/>', "external": '<path d="M14 4h6v6M20 4l-9 9M18 13v7H4V6h7"/>', "copy": '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'};
function iconEl(name, cls){const s=document.createElementNS("http://www.w3.org/2000/svg","svg");
s.setAttribute("viewBox","0 0 24 24");s.setAttribute("fill","none");s.setAttribute("stroke","currentColor");
s.setAttribute("stroke-width","1.8");s.setAttribute("stroke-linecap","round");s.setAttribute("stroke-linejoin","round");
s.setAttribute("aria-hidden","true");s.setAttribute("class",cls||"icon");
const doc=new DOMParser().parseFromString('<svg xmlns="http://www.w3.org/2000/svg">'+(ICON_PATHS[name]||"")+"</svg>","image/svg+xml");
[...doc.documentElement.childNodes].forEach(n=>s.appendChild(document.importNode(n,true)));return s;}
function iconLabel(name,label){const f=document.createDocumentFragment();f.append(iconEl(name),document.createTextNode(label));return f;}
function setIconLabel(node,name,label){node.replaceChildren(iconEl(name),document.createTextNode(label));}
let toastTimer = null;
function toast(text, ok) {
  const t = document.getElementById("toast");
  if (!t) return;
  t.setAttribute("role", ok === false ? "alert" : "status");
  t.textContent = text;
  t.className = "toast" + (ok===true?" ok":ok===false?" err":"");
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>{ t.hidden = true; }, 4200);
}
function reducedMotion(){ return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches; }
function announce(text){
  const a = document.getElementById("sr-announcer");
  if (!a) return;
  a.textContent = "";
  setTimeout(() => { a.textContent = text; }, 30);
}
/* Copy with fallback: navigator.clipboard needs a secure context and
   permission; plain-http / older browsers fall back to execCommand. */
async function copyText(text) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(String(text));
      return true;
    }
    throw new Error("clipboard unavailable");
  } catch (e) {
    const ta = document.createElement("textarea");
    ta.value = String(text);
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (e2) { ok = false; }
    ta.remove();
    return ok;
  }
}
function flashCopyLabel(btn, ok, restore) {
  if(ok) setIconLabel(btn,"check","Copied"); else btn.textContent="Copy failed";
  announce(ok ? "Copied to clipboard" : "Copy failed");
  clearTimeout(btn._copyTimer);
  btn._copyTimer = setTimeout(() => { setIconLabel(btn,"copy",restore); }, 1600);
}
const $ = id => document.getElementById(id);
const chat = $("chat"), chatInner = $("chat-inner"), q = $("q"),
      form = $("form"), sendBtn = $("send-btn");
const MODEL_ID = "knov-1b";
/* v5.1 agents: selected model + Auto switch (persisted).
   Auto ON  -> payload model "auto" (server switches per message).
   Auto OFF -> locked to the selected Knov-1B / CodeMind-1B. */
const _legacyAgent = localStorage.getItem("knov_agent");
let selectedAgent = ["knov-1b", "codemind-1b", "visionmind-1b", "researchmind-1b", "deepseek", "gpt-oss"].includes(
  localStorage.getItem("knov_selected_agent"))
  ? localStorage.getItem("knov_selected_agent")
  : ["codemind-1b", "visionmind-1b", "researchmind-1b", "deepseek", "gpt-oss"].includes(_legacyAgent)
    ? _legacyAgent : "knov-1b";
let autoSwitch = localStorage.getItem("knov_auto_switch") !== null
  ? localStorage.getItem("knov_auto_switch") === "1"
  : !["knov-1b", "codemind-1b", "visionmind-1b", "researchmind-1b", "deepseek", "gpt-oss"].includes(_legacyAgent);
let agentMode = autoSwitch ? "auto" : selectedAgent;
const AGENT_UI = {
  "auto": { name: "Auto", sub: "Auto-switches Knov / CodeMind / VisionMind / ResearchMind",
            pill: "Auto" },
  "knov-1b": { name: "Knov-1B",
            sub: "Fast · documents + world knowledge + chat",
            pill: "Knov-1B" },
  "codemind-1b": { name: "CodeMind-1B",
            sub: "Coding Agent · coding only",
            pill: "CodeMind-1B" },
  "visionmind-1b": { name: "VisionMind-1B",
            sub: "Image Agent · describe a picture",
            pill: "VisionMind-1B" },
  "researchmind-1b": { name: "ResearchMind-1B",
            sub: "Research Agent · evidence reports",
            pill: "ResearchMind-1B" },
  "deepseek": { name: "DeepSeek (third-party)",
            sub: "Third-party · deep reasoning via HF / NVIDIA",
            pill: "DeepSeek" },
  "gpt-oss": { name: "gpt-oss-20b (third-party)",
            sub: "Third-party · OpenAI open-weight, not ChatGPT",
            pill: "gpt-oss" }
};
function agentPlaceholder() {
  if (!autoSwitch && selectedAgent === "codemind-1b")
    return "Ask CodeMind-1B to code...";
  if (!autoSwitch && selectedAgent === "visionmind-1b")
    return "Describe an image for VisionMind-1B...";
  if (!autoSwitch && selectedAgent === "researchmind-1b")
    return "Ask ResearchMind-1B to investigate...";
  if (!autoSwitch && selectedAgent === "deepseek")
    return "Ask DeepSeek (third-party) a hard question...";
  if (!autoSwitch && selectedAgent === "gpt-oss")
    return "Ask gpt-oss-20b (third-party)...";
  return "Message Knov-1B…";
}
function applyAgentMode() {
  agentMode = autoSwitch ? "auto" : selectedAgent;
  const ui = AGENT_UI[agentMode];
  const sel = AGENT_UI[selectedAgent];
  $("top-agent-name").textContent = ui.name;
  $("top-agent-sub").textContent = ui.sub;
  const pill = $("model-pill");
  pill.replaceChildren(document.createTextNode(
    autoSwitch ? "Auto · " + sel.name + " " : sel.name + " "));
  const chev = iconEl("chev");
  chev.setAttribute("aria-hidden", "true");
  pill.appendChild(chev);
  pill.title = autoSwitch
    ? "Model: Auto (CodeMind-1B coding, VisionMind-1B images, ResearchMind-1B research) — click to choose"
    : "Model: " + sel.name + " (locked) — click to choose";
  pill.setAttribute("aria-label",
    "Model selector, currently " + (autoSwitch ? "Auto" : sel.name));
  $("auto-toggle").checked = autoSwitch;
  document.body.classList.toggle("agent-codemind",
    !autoSwitch && selectedAgent === "codemind-1b");
  document.body.classList.toggle("agent-visionmind",
    !autoSwitch && selectedAgent === "visionmind-1b");
  document.body.classList.toggle("agent-researchmind",
    !autoSwitch && selectedAgent === "researchmind-1b");
  document.querySelectorAll("#model-menu .menu-item").forEach(item => {
    const selected = item.dataset.model === agentMode;
    item.setAttribute("aria-checked", String(selected));
    const check = item.querySelector(".check");
    if (check) check.style.visibility = selected ? "visible" : "hidden";
  });
  q.placeholder = agentPlaceholder();
  if (typeof syncModelRadios === "function") syncModelRadios();
  localStorage.setItem("knov_agent", agentMode);
  localStorage.setItem("knov_selected_agent", selectedAgent);
  localStorage.setItem("knov_auto_switch", autoSwitch ? "1" : "0");
}
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
/* ---------- session ---------- */
let sessionId = localStorage.getItem("knov_session");
if (!sessionId) {
  sessionId = "s-" + (crypto.randomUUID ? crypto.randomUUID().replace(/-/g, "")
    : Math.random().toString(36).slice(2) + Date.now().toString(36));
  localStorage.setItem("knov_session", sessionId);
}
let uploads = [];
/* v6 dashboard state */
let currentUser = null;
let builtInSources = []; /* v8: always empty — backend hidden */
let serverDocuments = [];
let serverStats = null;
let healthFeatures = {};
let currentView = "home";
let lastUploadName = null;
let pendingAfterUpload = null; /* "summarise" after the Summarise-a-PDF card */
let asking = false;
let askController = null; /* v12 stop generation */

/* ---------- language EN/DE ---------- */
let lang = localStorage.getItem("knov_lang") === "de" ? "de" : "en";
function applyLang() {
  $("lang-en").setAttribute("aria-pressed", String(lang === "en"));
  $("lang-de").setAttribute("aria-pressed", String(lang === "de"));
  q.placeholder = agentPlaceholder();
  document.documentElement.lang = lang;
  const _sle = $("settings-lang-en"), _sld = $("settings-lang-de");
  if (_sle) _sle.setAttribute("aria-pressed", String(lang === "en"));
  if (_sld) _sld.setAttribute("aria-pressed", String(lang === "de"));
  localStorage.setItem("knov_lang", lang);
}
$("lang-en").addEventListener("click", () => { lang = "en"; applyLang(); });
$("lang-de").addEventListener("click", () => { lang = "de"; applyLang(); });
applyLang();

/* ---------- menus (model selector + attach) ---------- */
const MENUS = [
  { btn: $("model-pill"), menu: $("model-menu") },
  { btn: $("attach-btn"), menu: $("attach-menu") }
];
function closeMenus(except) {
  MENUS.forEach(({ btn, menu }) => {
    if (menu !== except) { menu.hidden = true; btn.setAttribute("aria-expanded", "false"); }
  });
}
MENUS.forEach(({ btn, menu }) => {
  btn.addEventListener("click", e => {
    e.stopPropagation();
    const open = menu.hidden;
    closeMenus(open ? menu : null);
    menu.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
  });
  menu.addEventListener("click", e => e.stopPropagation());
});
document.addEventListener("click", () => closeMenus(null));
document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  const modal = $("auth-modal");
  if (modal && !modal.hidden) { closeAuth(); return; }
  const ae = document.activeElement;
  const inMenu = ae && ae.closest && ae.closest(".menu");
  const inSidebar = ae && ae.closest && ae.closest("#sidebar");
  closeMenus(null);
  closeSidebar();
  if (inMenu) {
    const btn = MENUS.map(m => m.btn)
      .find(b => b.getAttribute("aria-expanded") !== null &&
        inMenu.id && b.getAttribute("aria-controls") === inMenu.id) ||
      $("attach-btn");
    if (btn) btn.focus();
  } else if (inSidebar && $("menu-btn")) $("menu-btn").focus();
});
document.querySelectorAll("#model-menu .menu-item").forEach(item => {
  item.addEventListener("click", () => {
    if (item.getAttribute("aria-disabled") === "true") return; /* coming soon: do nothing */
    if (item.dataset.model === "auto") {
      autoSwitch = true;
      applyAgentMode();
    } else if (AGENT_UI[item.dataset.model]) {
      selectedAgent = item.dataset.model;
      autoSwitch = false; /* picking a model locks to it */
      applyAgentMode();
    }
    closeMenus(null);
    q.focus();
  });
});
applyAgentMode();
$("auto-toggle").addEventListener("change", e => {
  autoSwitch = e.target.checked;
  applyAgentMode();
});

/* ---------- mobile sidebar ---------- */
function closeSidebar() {
  const sb = $("sidebar");
  const focusInside = sb.contains(document.activeElement);
  sb.classList.remove("open");
  if (focusInside && window.innerWidth <= 860 && $("menu-btn"))
    $("menu-btn").focus();
  $("backdrop").classList.remove("show");
  const mb = $("menu-btn"); if (mb) mb.setAttribute("aria-expanded","false");
  syncSidebarInert();
}
function openSidebar() {
  $("sidebar").classList.add("open");
  const sc = $("sidebar-close");
  if (sc && window.innerWidth <= 860) sc.focus();
  $("backdrop").classList.add("show");
  const mb = $("menu-btn"); if (mb) mb.setAttribute("aria-expanded","true");
  syncSidebarInert();
}
function syncSidebarInert() {
  const sb = $("sidebar");
  const mobileClosed = window.innerWidth <= 860 && !sb.classList.contains("open");
  if ("inert" in sb) sb.inert = mobileClosed;
}
window.addEventListener("resize", syncSidebarInert);

$("backdrop").addEventListener("click", closeSidebar);
if ($("menu-btn")) $("menu-btn").addEventListener("click", openSidebar);
if ($("sidebar-close")) $("sidebar-close").addEventListener("click", closeSidebar);
syncSidebarInert();

/* ---------- AI status (server-configured; no key in browser) ---------- */
try { localStorage.removeItem("knov_llm"); } catch (e) {}
function setAiPills(text, on) {
  [$("ai-pill"), $("ai-pill-top")].forEach(pill => {
    if (!pill) return;
    const label = pill.querySelector(".pill-text");
    if (label) label.textContent = text;
    pill.classList.toggle("off", !on);
  });
}
async function fetchHealthWithTimeout() {
  /* v10.1: health is informational only — 3s timeout, no retry,
     Send/chat never wait on it. */
  for (let attempt = 0; attempt < 1; attempt++) {
    const controller = ("AbortController" in window)
      ? new AbortController() : null;
    const timer = controller
      ? setTimeout(() => controller.abort(), 3000) : null;
    try {
      const res = await fetch("/api/health", controller
        ? { signal: controller.signal, cache: "no-store" }
        : { cache: "no-store" });
      if (!res.ok) throw new Error("health " + res.status);
      return await res.json();
    } catch (e) {
      throw e;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }
}
async function refreshAiStatus() {
  const note = $("ai-status-note"), hint = $("mode-hint");
  try {
    const data = await fetchHealthWithTimeout();
    const features = data.features || {};
    healthFeatures = features;
    applyHealthFeatures();
        if (features.images === false) {
      $("images").checked = false;
      $("images").disabled = true;
      $("images-state").textContent = "unavailable";
    }
    if (features.ai_configured) {
      setAiPills("AI: server-configured", true);
      note.textContent = "AI generation is configured on the server" +
        (features.ai_model ? " (model: " + features.ai_model + ")" : "") +
        ". Document answers are grounded with citations; general " +
        "questions get labelled AI general answers." +
        (features.last_ai_error
          ? " Last AI error: " + features.last_ai_error.replace(/_/g, " ") + "."
          : "");
      hint.textContent = "AI mode — server-configured, grounded in documents.";
    } else {
      setAiPills("AI: extractive mode", false);
      note.textContent = "Server AI is not configured, so answers are " +
        "extractive quotes from the documents, with citations.";
      hint.textContent = "Extractive mode — cited quotes from the documents.";
    }
  } catch (e) {
    /* Error state, not stuck "checking": chat stays fully usable. */
    setAiPills("AI: status unknown — chat works", false);
    if (note) note.textContent = "Could not check server AI status " +
      "(timed out or unreachable). You can still chat — answers use " +
      "documents and server AI when available.";
    if (hint) hint.textContent = "Status check failed — chat still works.";
  } finally {
    if (typeof updateSend === "function") updateSend();
  }
}
refreshAiStatus();

/* ---------- sources + uploads list ---------- */
async function refreshSources() {
  /* v8 Library: only the user's own documents are listed. */
  try {
    const res = await fetch("/api/sources?session_id=" + encodeURIComponent(sessionId));
    const data = await res.json();
    uploads = data.library || data.uploads || [];
    builtInSources = [];
    const summary = $("src-summary");
    summary.replaceChildren();
    summary.appendChild(document.createTextNode(
      "Your documents (" + uploads.length + ")"));
    summary.appendChild(el("small", "",
      uploads.length ? "Click a document in Library to ask about it"
                     : "Upload a CV or PDF to build your Library"));
    const list = $("src-list");
    list.replaceChildren();
    uploads.forEach(d => {
      const row = el("div");
      row.appendChild(el("span", "", d.title || d.source));
      list.appendChild(row);
    });
    const sel = $("source");
    const keep = sel.value;
    sel.replaceChildren();
    const all = el("option", "", "Auto — everything"); all.value = "";
    sel.appendChild(all);
    if (uploads.length) {
      const mine = el("option", "", "My documents only"); mine.value = "__uploads__";
      sel.appendChild(mine);
      uploads.forEach(d => {
        const o = el("option", "", d.title || d.source);
        o.value = d.source;
        sel.appendChild(o);
      });
    }
    sel.value = [...sel.options].some(o => o.value === keep) ? keep : "";
    renderDocs();
    refreshCvButtons();
    renderKnowledge();
    syncSettingsSourceOptions();
    renderDocumentsView();
    updateStatsUI();
  } catch (e) { /* server briefly unavailable; UI still usable */ }
}
function renderDocs() {
  const box = $("docs");
  box.replaceChildren();
  uploads.forEach(d => {
    const row = el("div", "doc");
    row.appendChild(el("span", "", d.source));
    /* passage counts are backend internals */
    box.appendChild(row);
  });
  $("docs-empty").hidden = uploads.length > 0;
}
function refreshCvButtons() {
  const has = uploads.length > 0;
  document.querySelectorAll("[data-cv]").forEach(b => { b.disabled = !has; });
  $("match-jd").disabled = !has;
  $("cv-helper").textContent = has
    ? "Grounded in your uploaded CV and checked sources."
    : "Upload your CV first — these buttons then ask about it for you.";
}

/* ---------- upload + OCR ---------- */
function uploadStatus(text, ok) {
  if (text) toast(text, ok);
  [$("upload-status"), $("composer-status")].forEach(n => {
    n.textContent = text;
    n.className = "status" + (ok === true ? " ok" : ok === false ? " err" : "");
  });
}
function setProgress(pct) {
  const bar = $("progress");
  if (pct === null) { bar.style.display = "none"; return; }
  bar.style.display = "block";
  bar.setAttribute("aria-valuenow", String(Math.round(pct)));
  $("progress-fill").style.width = Math.max(0, Math.min(100, pct)) + "%";
}
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(new Error("Could not read that file."));
    reader.readAsDataURL(file);
  });
}
async function postUpload(payload) {
  const res = await fetch("/api/upload", {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
    body: JSON.stringify(Object.assign({ session_id: sessionId }, payload))
  });
  let data = {};
  try { data = await res.json(); } catch (e) { data = {}; }
  if (!res.ok) throw new Error(data.error || ("Upload failed (HTTP " + res.status + ")."));
  return data;
}
async function afterUpload(filename, message) {
  lastUploadName = filename;
  uploadStatus(message + " Ask about it below, or use CV guidance in the sidebar.", true);
  await refreshSources();
  refreshDocuments(); refreshStats();
  if (pendingAfterUpload === "summarise") {
    pendingAfterUpload = null;
    ask("Summarise the uploaded document " + filename +
        ": key points, important details and conclusions.", "__uploads__");
  }
}
async function uploadText(filename, text, kind) {
  const data = await postUpload({ filename: filename, text: text, kind: kind || "upload" });
  uploads = data.uploads || uploads;
  await afterUpload(filename, data.message);
  return data;
}
const scriptCache = {};
function loadScript(src) {
  if (!scriptCache[src]) {
    scriptCache[src] = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error("Could not load " + src));
      document.head.appendChild(s);
    });
  }
  return scriptCache[src];
}
async function ocrImage(image, label) {
  uploadStatus("Loading OCR engine (Tesseract.js, all Knov languages)… first use downloads it.");
  await loadScript("https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js");
  const worker = await Tesseract.createWorker("eng+deu+hin+tel+tam+kan+mal+mar+ben+guj+pan+ori+urd+asm+san", 1, {
    logger: m => {
      if (m.status === "recognizing text") {
        setProgress(Math.round(m.progress * 100));
        uploadStatus("OCR " + label + "… " + Math.round(m.progress * 100) + "%");
      }
    }
  });
  try {
    const result = await worker.recognize(image);
    return (result.data.text || "").trim();
  } finally {
    await worker.terminate();
    setProgress(null);
  }
}
async function ocrPdf(file) {
  uploadStatus("Scanned PDF detected. Rendering pages in your browser for OCR…");
  await loadScript("https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/pdf.min.js");
  pdfjsLib.GlobalWorkerOptions.workerSrc =
    "https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/pdf.worker.min.js";
  const buffer = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: buffer }).promise;
  const pages = Math.min(pdf.numPages, 5);
  let text = "";
  for (let p = 1; p <= pages; p++) {
    const page = await pdf.getPage(p);
    const viewport = page.getViewport({ scale: 2 });
    const canvas = document.createElement("canvas");
    canvas.width = viewport.width;
    canvas.height = viewport.height;
    await page.render({ canvasContext: canvas.getContext("2d"), viewport: viewport }).promise;
    const pageText = await ocrImage(canvas, "page " + p + "/" + pages);
    if (pageText) text += pageText + "\n\n";
  }
  if (pdf.numPages > pages) {
    uploadStatus("OCR done for first " + pages + " pages (of " + pdf.numPages + ").", true);
  }
  return text.trim();
}
const IMAGE_RE = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i;
async function handleFile(file) {
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    pendingAfterUpload = null;
    uploadStatus("File is too large (max 10 MB).", false);
    return;
  }
  try {
    setProgress(12);
    if (IMAGE_RE.test(file.name)) {
      addUserImage(file);
      const text = await ocrImage(file, file.name);
      if (!text) throw new Error("OCR found no text in that image. Try a clearer image or paste the text instead.");
      setProgress(85);
      await uploadText(file.name.replace(/\.[^.]+$/, "") + "-ocr.txt", text, "ocr");
      setProgress(null);
      return;
    }
    uploadStatus("Uploading " + file.name + "…");
    const data = await postUpload({
      filename: file.name,
      content_base64: await fileToBase64(file)
    });
    if (data.needs_ocr) {
      if (/\.pdf$/i.test(file.name)) {
        const text = await ocrPdf(file);
        if (!text) throw new Error("OCR found no text in that PDF. Try uploading a page image/screenshot or paste the text instead.");
        setProgress(85);
        await uploadText(file.name, text, "ocr");
      } else {
        throw new Error(data.message || "This file needs OCR in the browser.");
      }
      setProgress(null);
      return;
    }
    uploads = data.uploads || uploads;
    setProgress(100);
    await afterUpload(file.name, data.message);
    setProgress(null);
  } catch (err) {
    pendingAfterUpload = null;
    setProgress(null);
    uploadStatus(
      (err && err.message ? err.message : "Upload failed.") +
      " If OCR could not load (offline/CDN blocked), paste the text instead (sidebar → Paste text instead).",
      false
    );
  }
}
const fileInput = $("file");
const ACCEPT_DOC = ".pdf,.docx,.txt,.md,.csv,.json,.jsonl";
const ACCEPT_ALL = ACCEPT_DOC + ",.png,.jpg,.jpeg,.webp";
function pickFile(accept, pending) {
  pendingAfterUpload = pending || null;
  fileInput.accept = accept;
  fileInput.click();
}
fileInput.addEventListener("cancel", () => { pendingAfterUpload = null; });
fileInput.addEventListener("change", async () => {
  const files = [...fileInput.files];
  fileInput.value = "";
  if (!files.length) { pendingAfterUpload = null; return; }
  for (const f of files) await handleFile(f);
});
/* Drag & drop anywhere, with a full-page overlay. */
let dragDepth = 0;
document.addEventListener("dragenter", e => {
  e.preventDefault();
  dragDepth++;
  $("drop-overlay").classList.add("show");
});
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("dragleave", e => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $("drop-overlay").classList.remove("show");
});
document.addEventListener("drop", e => {
  e.preventDefault();
  dragDepth = 0;
  $("drop-overlay").classList.remove("show");
  if (e.dataTransfer && e.dataTransfer.files.length) { const fs=[...e.dataTransfer.files]; (async()=>{ for (const f of fs) await handleFile(f); })(); }
});
$("paste-toggle").addEventListener("click", () => {
  $("paste-box").hidden = !$("paste-box").hidden;
  if (!$("paste-box").hidden) $("paste-text").focus();
});
$("paste-add").addEventListener("click", async () => {
  const text = $("paste-text").value.trim();
  if (!text) { uploadStatus("Paste some text first.", false); return; }
  try {
    await uploadText($("paste-name").value.trim() || "pasted-text.txt", text);
    $("paste-text").value = "";
  } catch (err) {
    uploadStatus(err.message || "Could not add that text.", false);
  }
});
$("clear-docs").addEventListener("click", async () => {
  if (!confirm("Remove all your uploaded documents?")) return;
  try {
    await fetch("/api/session/clear", {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
      body: JSON.stringify({ session_id: sessionId })
    });
    uploads = [];
    lastUploadName = null;
    uploadStatus("Your uploads were cleared from server memory.", true);
    await refreshSources();
  } catch (e) {
    uploadStatus("Could not clear uploads. Is the server running?", false);
  }
});
/* Attach menu actions. */
document.querySelectorAll("[data-attach]").forEach(item => {
  item.addEventListener("click", () => {
    closeMenus(null);
    const kind = item.dataset.attach;
    if (kind === "doc") pickFile(ACCEPT_DOC);
    else if (kind === "image") pickFile("image/*");
    else if (kind === "jd") {
      showView("documents");
      $("jd").focus();
      uploadStatus(uploads.length
        ? "Paste the job description in Documents, then “Match my CV to this job”."
        : "Paste the job description in Documents — and upload your CV first so it can be matched.");
    }
  });
});

/* ---------- chat history (multiple chats, localStorage) ---------- */
function newId() {
  return "c-" + (crypto.randomUUID ? crypto.randomUUID().replace(/-/g, "")
    : Math.random().toString(36).slice(2) + Date.now().toString(36));
}
let chats = [];
try { chats = JSON.parse(localStorage.getItem("knov_chats") || "[]"); } catch (e) { chats = []; }
if (!Array.isArray(chats)) chats = [];
/* Migrate the single-chat history saved by the previous UI. */
try {
  const old = JSON.parse(localStorage.getItem("knov_chat") || "[]");
  if (Array.isArray(old) && old.length && !chats.length) {
    chats = [{ id: newId(), title: chatTitle(old), updated: Date.now(), turns: old.slice(-60) }];
  }
  localStorage.removeItem("knov_chat");
} catch (e) {}
let activeChatId = localStorage.getItem("knov_active_chat");
if (!chats.some(c => c.id === activeChatId)) {
  activeChatId = chats.length ? chats[0].id : null;
}
function chatTitle(turns) {
  const first = (turns || []).find(t => t.role === "user");
  const text = first ? String(first.content || "").trim() : "";
  return text ? (text.length > 44 ? text.slice(0, 44) + "…" : text) : "New chat";
}
function activeChat() { return chats.find(c => c.id === activeChatId) || null; }
function historyTurns() {
  const c = activeChat();
  return c ? c.turns : [];
}
function saveChats() {
  chats = chats.slice(0, 40);
  if (currentUser) return; /* server chats live in the DB, not localStorage */
  localStorage.setItem("knov_chats", JSON.stringify(chats));
  if (activeChatId) localStorage.setItem("knov_active_chat", activeChatId);
}
function pinnedChatIds() {
  try { return new Set(JSON.parse(localStorage.getItem("knov_pinned_chats") || "[]")); }
  catch (e) { return new Set(); }
}
function togglePinChat(id) {
  const pinned = pinnedChatIds();
  if (pinned.has(id)) pinned.delete(id); else pinned.add(id);
  try { localStorage.setItem("knov_pinned_chats", JSON.stringify([...pinned])); } catch (e) {}
  renderChatList();
}
function renderChatList() {
  const list = $("chat-list");
  list.replaceChildren();
  const query = ($("chat-search").value || "").trim().toLowerCase();
  const pinned = pinnedChatIds();
  let lastGroup = "";
  const groupOf = c => {
    if (pinned.has(c.id)) return "Pinned";
    const day = 86400000, now = new Date();
    const start = new Date(now.getFullYear(), now.getMonth(),
      now.getDate()).getTime();
    if (c.updated >= start) return "Today";
    if (c.updated >= start - day) return "Yesterday";
    if (c.updated >= start - 7 * day) return "Previous 7 days";
    if (c.updated >= start - 30 * day) return "Previous 30 days";
    return "Older";
  };
  [...chats].sort((a, b) =>
      (pinned.has(b.id) - pinned.has(a.id)) || (b.updated - a.updated))
    .filter(c => !query || (c.title || "").toLowerCase().includes(query) ||
      (c.turns || []).some(t => String(t.content || "").toLowerCase().includes(query)))
    .forEach(c => {
    if (!query) {
      const group = groupOf(c);
      if (group !== lastGroup) {
        lastGroup = group;
        list.appendChild(el("div", "chat-group-label", group));
      }
    }
    const isPinned = pinned.has(c.id);
    const row = el("div", "chat-row" + (c.id === activeChatId ? " active" : "") +
      (isPinned ? " pinned-row" : ""));
    const ico = el("span", "chat-ico"); ico.appendChild(iconEl("chat"));
    ico.setAttribute("aria-hidden", "true");
    row.appendChild(ico);
    const open = el("button", "chat-open", c.title || "New chat");
    open.type = "button";
    open.title = "Reopen chat: " + (c.title || "New chat");
    open.setAttribute("aria-label", "Reopen chat: " + (c.title || "New chat"));
    open.addEventListener("click", () => openChat(c.id));
    const del = el("button", "chat-del", "×");
    del.type = "button";
    del.title = "Delete this chat from this browser";
    del.setAttribute("aria-label", "Delete chat: " + (c.title || "New chat"));
    del.addEventListener("click", () => deleteChat(c.id));
    const pin = el("button", "chat-pin" + (isPinned ? " pinned" : "")); pin.appendChild(iconEl(isPinned ? "pin" : "star"));
    pin.type = "button";
    pin.title = isPinned ? "Unpin chat" : "Pin chat";
    pin.setAttribute("aria-label", (isPinned ? "Unpin chat: " : "Pin chat: ") + (c.title || "New chat"));
    pin.setAttribute("aria-pressed", String(isPinned));
    pin.addEventListener("click", () => togglePinChat(c.id));
    row.appendChild(open);
    row.appendChild(pin);
    row.appendChild(del);
    list.appendChild(row);
  });
  const shown = list.querySelectorAll(".chat-row").length;
  const note = $("chat-empty-note");
  note.hidden = shown > 0;
  note.textContent = query
    ? "No conversations match \u201c" + query + "\u201d."
    : "No chats yet — ask your first question below.";
  if (typeof renderProjects === "function") renderProjects();
  if (typeof renderRecent === "function") renderRecent();
}
function showEmpty(show) { $("empty").hidden = !show; }
function renderTurns() {
  if (asking) return; /* never detach a streaming answer */
  [...chatInner.querySelectorAll(".msg")].forEach(n => n.remove());
  const turns = historyTurns();
  showEmpty(!turns.length);
  turns.forEach(turn => {
    if (turn.role === "user") chatInner.appendChild(userMsgEl(turn.content));
    else {
      const shell = botShell(turn.content);
      chatInner.appendChild(shell.box);
      if (turn.generated_images && turn.generated_images.length)
        addGallery(shell.col, turn.generated_images, "generated");
      if (turn.images && turn.images.length) {
        const more = replyMore();
        addGallery(more, turn.images, "retrieved");
        shell.col.appendChild(more);
      }
    }
  });
  scrollChat();
}
async function openChat(id) {
  activeChatId = id;
  saveChats();
  renderChatList();
  showView("chat");
  const c = activeChat();
  if (currentUser && c && c.serverId && !c.loaded) {
    renderTurns();
    await loadServerChatMessages(c);
  }
  renderTurns();
  closeSidebar();
  q.focus();
}
async function deleteChat(id) {
  const target = chats.find(c => c.id === id);
  if (!confirm("Delete chat \u201c" + ((target && target.title) || "New chat") + "\u201d?")) return;
  if (currentUser && target && target.serverId) {
    try { await apiFetch("/api/chats/" + encodeURIComponent(target.serverId),
      { method: "DELETE" }); } catch (e) {}
    refreshStats();
  }
  chats = chats.filter(c => c.id !== id);
  if (activeChatId === id) {
    activeChatId = chats.length ? chats[0].id : null;
    renderTurns();
  }
  saveChats();
  renderChatList();
}
function ensureChat() {
  let c = activeChat();
  if (!c) {
    c = { id: newId(), title: "New chat", updated: Date.now(), turns: [] };
    chats.unshift(c);
    activeChatId = c.id;
  }
  return c;
}
$("new-chat").addEventListener("click", () => {
  const current = activeChat();
  if (!current || current.turns.length) {
    const c = { id: newId(), title: "New chat", updated: Date.now(), turns: [] };
    chats.unshift(c);
    activeChatId = c.id;
    saveChats();
  }
  renderChatList();
  renderTurns();
  showView("chat");
  closeSidebar();
  q.focus();
});

/* ---------- example chips + suggestion cards ---------- */
const EXAMPLES = [
  "What is the capital of India and when was the Taj Mahal built?",
  "How does UPI work, and is it safe for everyday payments?",
  "Explain how photosynthesis and the water cycle work",
  "Tell me about ISRO and the Chandrayaan missions",
  "Translate 'thank you very much' into Hindi and Telugu",
  "Explain income tax basics in India in simple words",
  "Generate an image of the Taj Mahal at sunrise",
  "Write a Python function to check for prime numbers",
  "Tell me a joke and let's just chat"
];
EXAMPLES.forEach(t => {
  const b = el("button", "chip", t);
  b.type = "button";
  b.title = "Ask: " + t;
  b.setAttribute("aria-label", "Ask example: " + t);
  b.addEventListener("click", () => ask(t));
  $("chips").appendChild(b);
});
function fillComposer(text) {
  showView("chat");
  if (q.value.trim() && q.value.trim() !== text.trim() &&
      !confirm("Replace your current draft with this template?")) return;
  q.value = text;
  autoGrow();
  updateSend();
  q.focus();
}
document.querySelectorAll("[data-action]").forEach(card => {
  card.addEventListener("click", () => {
    const action = card.dataset.action;
    if (action === "world") {
      fillComposer("What is the capital of India and when was the Taj Mahal built?");
    } else if (action === "cv") {
      pickFile(ACCEPT_DOC);
    } else if (action === "pdf") {
      pickFile(".pdf", "summarise");
    } else if (action === "code") {
      fillComposer("Write a Python function that ");
    } else if (action === "chat") {
      fillComposer("Tell me a joke and let's just chat");
    } else if (action === "images") {
      if (!$("images").disabled) { $("images").checked = true; syncImagesState(); }
      fillComposer("Show me pictures of the Taj Mahal and Hampi");
    }
  });
});

/* ---------- safe markdown (DOM nodes + textContent only) ---------- */
function renderInline(parent, text) {
  const re = /(\*\*[^*]+\*\*|~~[^~\n]+~~|\$[^$\n]+\$|\*[^*\n]+\*|`[^`\n]+`|\[[^\]]+\]\(https?:\/\/[^\s)]+\))/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith("**")) parent.appendChild(el("strong", "", tok.slice(2, -2)));
    else if (tok.startsWith("~~")) parent.appendChild(el("del", "", tok.slice(2, -2)));
    else if (tok.startsWith("$")) parent.appendChild(el("span", "math", tok.slice(1, -1)));
    else if (tok.startsWith("`")) parent.appendChild(el("code", "", tok.slice(1, -1)));
    else if (tok.startsWith("[")) {
      const close = tok.indexOf("](");
      const a = el("a", "", tok.slice(1, close));
      a.href = tok.slice(close + 2, -1);
      a.target = "_blank"; a.rel = "noopener noreferrer";
      parent.appendChild(a);
    } else parent.appendChild(el("em", "", tok.slice(1, -1)));
    last = m.index + tok.length;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}

/* ---------- v5: code blocks (highlight + copy, XSS-safe) ---------- */
const CODE_KEYWORDS = new Set((
  "def return if elif else for while import from class try except " +
  "finally with as pass break continue and or not in is None True " +
  "False lambda yield raise global nonlocal assert del async await " +
  "function const let var new typeof instanceof switch case default " +
  "throw catch void int float double char bool public private " +
  "static final extends implements interface enum package " +
  "SELECT FROM WHERE GROUP BY ORDER LIMIT JOIN LEFT INNER OUTER " +
  "ON INSERT INTO VALUES UPDATE DELETE CREATE TABLE AS DISTINCT " +
  "COUNT SUM AVG HAVING UNION ALL AND OR NOT NULL"
).split(/\s+/));
function highlightCode(codeEl, code, langName) {
  /* VS Code Dark+-style tokenizer: comments, strings, keywords,
     numbers, types, variables, function calls, diff lines.
     DOM text nodes only — never raw HTML injection. */
  const isDiff = langName === "diff" || /^[+-]{3} /m.test(code);
  const lines = String(code).split("\n");
  lines.forEach((line, lineIdx) => {
    const lineEl = el("span", isDiff && line.startsWith("+") &&
      !line.startsWith("+++") ? "code-diff-add"
      : isDiff && line.startsWith("-") && !line.startsWith("---")
      ? "code-diff-del" : "");
    const re = /(\/\/[^\n]*|#[^\n]*|--[^\n]*|\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|\b(\d+(?:\.\d+)?)\b|([A-Za-z_][A-Za-z0-9_]*)/g;
    let last = 0, m;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last)
        lineEl.appendChild(document.createTextNode(line.slice(last, m.index)));
      let cls = "";
      if (m[1]) cls = "tok-com";
      else if (m[2]) cls = "tok-str";
      else if (m[3]) cls = "tok-num";
      else if (m[4] && CODE_KEYWORDS.has(m[4])) cls = "tok-kw";
      else if (m[4] && line[re.lastIndex] === "(") cls = "tok-fn";
      else if (m[4] && /^[A-Z]/.test(m[4])) cls = "tok-type";
      else if (m[4]) cls = "tok-var";
      if (cls) lineEl.appendChild(el("span", cls, m[0]));
      else lineEl.appendChild(document.createTextNode(m[0]));
      last = m.index + m[0].length;
    }
    if (last < line.length)
      lineEl.appendChild(document.createTextNode(line.slice(last)));
    codeEl.appendChild(lineEl);
    if (lineIdx < lines.length - 1)
      codeEl.appendChild(document.createTextNode("\n"));
  });
}
const CODE_EXT = { python: "py", javascript: "js", typescript: "ts",
  html: "html", css: "css", sql: "sql", java: "java", c: "c",
  cpp: "cpp", "c++": "cpp", json: "json", bash: "sh", shell: "sh",
  diff: "diff", markdown: "md", text: "txt" };
function codeFilename(code, langName) {
  const ext = CODE_EXT[langName] || "txt";
  /* v10.3: never write a literal HTML comment opener inside this
     inline script — combined with a later script-tag string it puts
     the HTML parser in script-data-double-escaped state and the
     closing tag stops closing, killing ALL page JS. \x3c escapes it. */
  const named = String(code).match(
    /(?:^|\n)\s*(?:#|\/\/|\x3c!--)\s*([\w.-]+\.[a-z0-9]+)/i);
  if (named) return named[1];
  const fn = String(code).match(
    /(?:def|function|class)\s+([A-Za-z_][A-Za-z0-9_]*)/);
  return (fn ? fn[1] : "snippet") + "." + ext;
}
function codeBlock(code, langName) {
  const wrap = el("div", "code-block");
  const head = el("div", "code-head");
  const filename = codeFilename(code, langName);
  const tab = el("span", "code-tab");
  tab.appendChild(el("span", "", filename));
  tab.appendChild(el("span", "code-lang", langName || "code"));
  head.appendChild(tab);
  const actions = el("span", "code-actions");
  function codeBtn(label, title, handler) {
    const b = el("button", "", label);
    b.type = "button"; b.title = title;
    b.setAttribute("aria-label", title);
    b.addEventListener("click", () => handler(b));
    actions.appendChild(b);
    return b;
  }
  codeBtn("Copy", "Copy code", async b => {
    flashCopyLabel(b, await copyText(code), "Copy");
  });
  codeBtn("Download", "Download code file", () => {
    const url = URL.createObjectURL(
      new Blob([code], { type: "text/plain" }));
    const a = el("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  });
  codeBtn("Wrap", "Toggle word wrap", b => {
    wrap.classList.toggle("wrap");
    b.setAttribute("aria-pressed",
      String(wrap.classList.contains("wrap")));
  });
  const runnable = ["javascript", "js", "html"].includes(langName);
  if (runnable) {
    codeBtn("Run", "Run in sandboxed preview", b => {
      let frame = wrap.querySelector(".code-preview");
      if (frame) { frame.remove(); b.textContent = "Run"; return; }
      frame = document.createElement("iframe");
      frame.className = "code-preview";
      frame.title = "Sandboxed code preview";
      /* Sandbox: scripts only, no same-origin access to Knov. */
      frame.setAttribute("sandbox", "allow-scripts");
      frame.srcdoc = langName === "html" ? code
        : "<!DOCTYPE html><html><body><pre id=o></pre><scr" + "ipt>" +
          "const log=(...a)=>{document.getElementById('o')" +
          ".textContent+=a.join(' ')+'\\n'};" +
          "console.log=log;console.error=log;\n" +
          code.replace(/<\/script>/gi, "<\\/script>") +
          "\n<\/script></body></html>";
      wrap.appendChild(frame);
      b.textContent = "Stop";
    });
  }
  head.appendChild(actions);
  wrap.appendChild(head);
  const scroll = el("div", "code-scroll");
  const lineCount = String(code).split("\n").length;
  const gutter = el("div", "code-lines",
    Array.from({ length: lineCount }, (_, i) => i + 1).join("\n"));
  gutter.setAttribute("aria-hidden", "true");
  scroll.appendChild(gutter);
  const pre = el("pre");
  const codeEl = el("code");
  if (langName) codeEl.className = "language-" + langName;
  highlightCode(codeEl, code, langName);
  pre.appendChild(codeEl);
  scroll.appendChild(pre);
  wrap.appendChild(scroll);
  if (langName === "python" || langName === "py") {
    const note = el("div", "helper",
      "Python runs on your machine — Copy or Download to execute.");
    note.style.padding = "6px 12px";
    wrap.appendChild(note);
  }
  return wrap;
}
function renderMarkdown(container, text) {
  container.replaceChildren();
  container.classList.add("md");
  const lines = String(text || "").split("\n");
  let list = null, inCode = false, codeBuf = [], codeLang = "";
  const flushList = () => { list = null; };
  const cells = row => row.trim().replace(/^\||\|$/g, "")
    .split("|").map(c => c.trim());
  const isTableSep = row => /^\s*\|?[\s:|-]+\|?\s*$/.test(row) &&
    row.includes("-") && row.includes("|");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim().startsWith("```")) {
      if (inCode) {
        container.appendChild(codeBlock(codeBuf.join("\n"), codeLang));
        codeBuf = []; codeLang = ""; inCode = false;
      } else {
        inCode = true; flushList();
        codeLang = line.trim().slice(3).trim().split(/\s+/)[0]
          .replace(/[^a-zA-Z0-9+#-]/g, "").toLowerCase();
      }
      continue;
    }
    if (inCode) { codeBuf.push(line); continue; }
    if (line.trim().startsWith("$$")) {
      flushList();
      let math = line.trim().slice(2);
      if (!math.endsWith("$$")) {
        const buf = [math];
        while (++i < lines.length && !lines[i].trim().endsWith("$$"))
          buf.push(lines[i]);
        if (i < lines.length) buf.push(lines[i].trim().slice(0, -2));
        math = buf.join("\n");
      } else math = math.slice(0, -2);
      container.appendChild(el("span", "math math-block", math.trim()));
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length &&
        isTableSep(lines[i + 1])) {
      flushList();
      const wrap = el("div", "md-table-wrap");
      const table = el("table");
      const head = el("tr");
      cells(line).forEach(c => {
        const th = el("th"); renderInline(th, c); head.appendChild(th);
      });
      table.appendChild(head);
      i += 2;
      for (; i < lines.length && lines[i].includes("|") &&
           lines[i].trim(); i++) {
        const tr = el("tr");
        cells(lines[i]).forEach(c => {
          const td = el("td"); renderInline(td, c); tr.appendChild(td);
        });
        table.appendChild(tr);
      }
      i--;
      wrap.appendChild(table);
      container.appendChild(wrap);
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    const quote = line.match(/^\s*>\s?(.*)$/);
    if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) {
      flushList(); container.appendChild(el("hr"));
    } else if (heading) {
      flushList();
      const h = el(heading[1].length <= 2 ? "h3" : "h4");
      renderInline(h, heading[2]);
      container.appendChild(h);
    } else if (quote) {
      flushList();
      const bq = el("blockquote");
      renderInline(bq, quote[1]);
      container.appendChild(bq);
    } else if (bullet || numbered) {
      const tag = bullet ? "ul" : "ol";
      if (!list || list.tagName !== tag.toUpperCase()) {
        list = el(tag);
        container.appendChild(list);
      }
      const li = el("li");
      let content = (bullet || numbered)[1];
      const task = content.match(/^\[( |x|X)\]\s+(.*)$/);
      if (task) {
        const box = document.createElement("input");
        box.type = "checkbox"; box.className = "task-check";
        box.checked = task[1].toLowerCase() === "x";
        box.disabled = true;
        li.appendChild(box);
        content = task[2];
      }
      renderInline(li, content);
      list.appendChild(li);
    } else if (line.trim()) {
      flushList();
      const para = el("p");
      renderInline(para, line.trim());
      container.appendChild(para);
    } else flushList();
  }
  if (inCode && codeBuf.length)
    container.appendChild(codeBlock(codeBuf.join("\n"), codeLang));
}

/* ---------- message rendering ---------- */
function scrollChat() { chat.scrollTop = chat.scrollHeight; }
function userMsgEl(t) {
  const box = el("div", "msg user");
  box.appendChild(el("span", "", t));
  const edit = el("button", "user-edit"); edit.appendChild(iconEl("edit"));
  edit.type = "button";
  edit.title = "Edit and resend";
  edit.setAttribute("aria-label", "Edit and resend this message");
  edit.addEventListener("click", () => {
    q.value = t;
    autoGrow(); updateSend(); q.focus();
    toast("Edit your message, then press Enter to resend.");
  });
  box.appendChild(edit);
  return box;
}
function addUser(t) {
  showEmpty(false);
  chatInner.appendChild(userMsgEl(t));
  scrollChat();
}
function addUserImage(file) {
  showEmpty(false);
  const box = el("div", "msg user");
  const img = document.createElement("img");
  img.className = "preview";
  img.alt = file.name;
  img.src = URL.createObjectURL(file);
  box.appendChild(img);
  box.appendChild(el("div", "", "Uploaded image: " + file.name + " (OCR in your browser)"));
  chatInner.appendChild(box);
  scrollChat();
}
function botShell(markdownText) {
  const box = el("div", "msg bot");
  box.appendChild(el("div", "avatar")).setAttribute("aria-hidden", "true");
  const col = el("div", "bot-col");
  col.appendChild(el("div", "bot-name", "Knov-1B"));
  const bodyEl = el("div");
  if (markdownText !== undefined) renderMarkdown(bodyEl, markdownText);
  col.appendChild(bodyEl);
  box.appendChild(col);
  return { box: box, col: col, bodyEl: bodyEl };
}

/* ---------- v11 image placeholder + progress status ---------- */
const IMAGE_GEN_RE = /\b(generate|create|draw|make|design|render)\b[^.]{0,80}\b(image|picture|photo|poster|illustration|artwork|logo)\b|\b(image|picture|poster)\s+of\b/i;
function isImageGenRequest(text) { return IMAGE_GEN_RE.test(text || ""); }
function shellStatus(shell, text) {
  if (!shell || !shell.col) return;
  if (!shell._statusEl) {
    shell._statusEl = el("div", "bot-status");
    shell._statusEl.setAttribute("aria-live", "polite");
    shell.col.insertBefore(shell._statusEl, shell.bodyEl);
  }
  shell._statusEl.textContent = text;
}
function clearShellStatus(shell) {
  if (shell && shell._statusEl) { shell._statusEl.remove(); shell._statusEl = null; }
}
function imageStageFor(pct) {
  return pct < 18 ? "Queued" : pct < 75 ? "Generating" : "Refining";
}
function updateImageProgress(shell, stage, label, percent) {
  const st = shell && shell._img;
  if (!st) return;
  if (typeof percent === "number" && isFinite(percent))
    st.pct = Math.max(0, Math.min(100, Math.round(percent)));
  st.fill.style.width = Math.max(4, st.pct) + "%";
  st.track.setAttribute("aria-valuenow", String(st.pct));
  st.stageEl.textContent = label || stage || imageStageFor(st.pct);
  st.pctEl.textContent = st.pct + "%";
}
function showImagePlaceholder(shell, prompt) {
  if (!shell || shell._img) return;
  const typing = shell.bodyEl.querySelector(".typing");
  if (typing) typing.remove();
  clearShellStatus(shell);
  const card = el("div", "image-placeholder");
  card.setAttribute("role", "status");
  card.setAttribute("aria-label", "Preparing your image");
  const shimmer = el("div", "ip-shimmer", "VisionMind-1B");
  shimmer.setAttribute("aria-hidden", "true");
  card.appendChild(shimmer);
  const body = el("div", "ip-body");
  body.appendChild(el("div", "ip-title", "Preparing your image…"));
  if (prompt) body.appendChild(el("div", "ip-prompt", prompt));
  const track = el("div", "ip-track");
  track.setAttribute("role", "progressbar");
  track.setAttribute("aria-label", "Image generation progress");
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", "100");
  track.setAttribute("aria-valuenow", "4");
  const fill = el("div", "ip-fill");
  track.appendChild(fill);
  body.appendChild(track);
  const row = el("div", "ip-row");
  const stageEl = el("span", "", "Queued");
  const pctEl = el("span", "", "4%");
  row.appendChild(stageEl); row.appendChild(pctEl);
  body.appendChild(row);
  card.appendChild(body);
  shell.col.insertBefore(card, shell.bodyEl);
  const st = { el: card, fill: fill, track: track, stageEl: stageEl,
               pctEl: pctEl, pct: 4, serverSeen: false, timer: null };
  shell._img = st;
  /* Honest estimate only until the server reports real progress:
     eases toward, and never past, 92% on its own. */
  st.timer = setInterval(() => {
    if (st.serverSeen || st.pct >= 92) return;
    const step = st.pct < 40 ? 6 : st.pct < 70 ? 4 : 2;
    updateImageProgress(shell, null, null, Math.min(92, st.pct + step));
  }, 800);
  scrollChat();
}
function clearImagePlaceholder(shell) {
  const st = shell && shell._img;
  if (!st) return;
  if (st.timer) clearInterval(st.timer);
  st.el.remove();
  shell._img = null;
}
function handleProgressEvent(shell, data, question) {
  const stage = String(data.stage || "");
  const label = String(data.label || "");
  const text = (stage + " " + label).toLowerCase();
  const pct = typeof data.percent === "number" ? data.percent : null;
  const imageLike = /image|vision|refin|render|draw/.test(text);
  if (imageLike || shell._img) {
    showImagePlaceholder(shell, question);
    if (shell._img) {
      shell._img.serverSeen = true;
      if (shell._img.timer) { clearInterval(shell._img.timer); shell._img.timer = null; }
      updateImageProgress(shell, stage, label || stage, pct);
    }
    return;
  }
  const base = label || stage || "Working…";
  shellStatus(shell, pct !== null ? base + " " + Math.round(pct) + "%" : base);
  scrollChat();
}

/* ---------- v15.7 research visuals ---------- */
function researchChip(src) {
  const a = el("a", "research-chip");
  a.href = src.url; a.target = "_blank"; a.rel = "noopener noreferrer";
  a.title = src.title || src.domain || "";
  const domain = src.domain || src.source || "website";
  if (src.favicon) {
    const img = document.createElement("img");
    img.src = src.favicon; img.alt = ""; img.loading = "lazy";
    img.addEventListener("error", () => {
      const f = el("span", "rc-fallback", domain.charAt(0).toUpperCase());
      img.replaceWith(f);
    });
    a.appendChild(img);
  } else a.appendChild(el("span", "rc-fallback", domain.charAt(0).toUpperCase()));
  const label = (src.title && src.title !== domain)
    ? src.title : domain;
  a.appendChild(el("span", "", label));
  return a;
}
function ensureResearchCard(shell, plan) {
  if (shell._research) return shell._research;
  const card = el("div", "research-card");
  card.setAttribute("aria-live", "polite");
  const planEl = el("p", "research-plan", plan || "");
  const stageEl = el("div", "research-stage");
  const chipsEl = el("div", "research-chips");
  const stagesEl = el("div", "research-stages");
  ["Searching", "Reading", "Comparing", "Writing"].forEach(name => {
    const st = el("span", "", name); st.dataset.stage = name.toLowerCase();
    stagesEl.appendChild(st);
  });
  card.append(planEl, stageEl, chipsEl, stagesEl);
  shell.col.insertBefore(card, shell.bodyEl);
  shell._research = { card, planEl, stageEl, chipsEl, stagesEl, expanded: false };
  return shell._research;
}
function updateResearch(shell, data, done) {
  const r = ensureResearchCard(shell, data.plan);
  if (data.plan) r.planEl.textContent = data.plan;
  const sources = data.sources || data.research_sources || [];
  const count = typeof data.count === "number" ? data.count
    : (data.research_source_count || sources.length);
  const stage = String(data.stage || (done ? "done" : "searching"));
  r.stageEl.replaceChildren();
  if (!done) r.stageEl.appendChild(el("span", "research-spinner"));
  let label = data.label || "";
  if (done) label = count ? "Searched " + count + (count === 1 ? " website" : " websites")
    : "No websites found — answered from general knowledge";
  else if (stage === "searching" && count)
    label = "Searching " + count + " websites";
  r.stageEl.appendChild(el("span", "", label));
  const order = ["searching", "reading", "comparing", "writing"];
  const idx = done ? 4 : order.indexOf(stage);
  r.stagesEl.querySelectorAll("span").forEach((st, i) => {
    st.className = i < idx ? "done" : i === idx ? "active" : "";
  });
  if (done) r.stagesEl.remove();
  r.chipsEl.replaceChildren();
  const visible = r.expanded ? sources : sources.slice(0, 6);
  visible.forEach(src => r.chipsEl.appendChild(researchChip(src)));
  if (sources.length > 6) {
    const more = el("button", "research-chip",
      r.expanded ? "Show less" : "+" + (sources.length - 6) + " more");
    more.type = "button";
    more.setAttribute("aria-expanded", String(r.expanded));
    more.addEventListener("click", () => {
      r.expanded = !r.expanded; updateResearch(shell, data, done);
    });
    r.chipsEl.appendChild(more);
  }
  r.chipsEl.style.display = sources.length ? "" : "none";
  scrollChat();
}
function linkifyCitations(shell, sources) {
  if (!sources || !sources.length) return;
  const walker = document.createTreeWalker(shell.bodyEl, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement.closest("pre,code,a"))
      nodes.push(walker.currentNode);
  }
  nodes.forEach(node => {
    if (!/\[\d+\]/.test(node.textContent)) return;
    const frag = document.createDocumentFragment();
    node.textContent.split(/(\[\d+\])/).forEach(part => {
      const m = part.match(/^\[(\d+)\]$/);
      const src = m && sources[Number(m[1]) - 1];
      if (src && src.url) {
        const a = el("a", "cite-pill");
        a.href = src.url; a.target = "_blank"; a.rel = "noopener noreferrer";
        a.title = src.title || src.domain || "";
        const fav = src.favicon || (src.domain
          ? "https://" + src.domain + "/favicon.ico" : "");
        if (fav) { const img = document.createElement("img");
          img.src = fav; img.alt = ""; img.loading = "lazy";
          img.addEventListener("error", () => img.remove());
          a.appendChild(img); }
        a.appendChild(el("span", "", src.domain || ("Source " + m[1])));
        frag.appendChild(a);
      } else frag.appendChild(document.createTextNode(part));
    });
    node.replaceWith(frag);
  });
}

function modeLabel(data) {
  if (data.abstained) return ["abstained", "Abstained — not in the documents"];
  if (data.mode === "ai" || data.mode === "llm") return ["ai", "AI answer · documents"];
  if (data.active_agent === "CodeMind-1B")
    return ["codemind", data.label || "CodeMind-1B coding answer"];
  if (data.active_agent === "VisionMind-1B")
    return ["visionmind", data.label || "VisionMind-1B generated image"];
  if (data.active_agent === "ResearchMind-1B" || data.mode === "research")
    return ["researchmind", data.label || "ResearchMind-1B research report"];
  if (data.mode === "general-ai") return ["general", data.label || "AI general answer — not from documents"];
  if (data.mode === "chat") return ["chat", "Chat"];
  if (data.mode === "task") return ["task", data.label || "Knov task"];
  if (data.mode === "error") return ["error", "Error"];
  return ["extractive", "Extractive answer · documents"];
}
function addGallery(col, images, kind) {
  if (!images || !images.length) return;
  const gallery = el("div", "gallery");
  gallery.setAttribute("aria-label", kind === "generated"
    ? "Generated images" : "Images with attribution");
  images.forEach(im => {
    if (typeof im === "string") im = { url: im };
    const fig = el("figure");
    const fullUrl = im.url || im.image || im.thumbnail || "";
    const link = el("a");
    link.href = fullUrl;
    link.title = (im.title || im.prompt || "Image") + " — click to expand";
    link.addEventListener("click", ev => {
      ev.preventDefault(); fig.classList.toggle("expanded"); });
    const img = document.createElement("img");
    img.src = im.thumbnail || fullUrl;
    img.alt = im.title || im.prompt || (kind === "generated" ? "Generated image" : "Retrieved image");
    img.loading = "lazy";
    link.appendChild(img);
    fig.appendChild(link);
    const cap = el("figcaption");
    cap.appendChild(el("div", "img-kind",
      kind === "generated" ? "Generated · VisionMind-1B" : "Retrieved"));
    cap.appendChild(el("strong", "", im.title || im.prompt || "Image"));
    const credit = [im.attribution, im.license, im.provider].filter(Boolean).join(" · ");
    if (credit) cap.appendChild(el("div", "img-credit", credit));
    if (im.source_page) {
      const src = el("a", "", "Source");
      src.href = im.source_page;
      src.target = "_blank"; src.rel = "noopener noreferrer";
      cap.appendChild(src);
    }
    if (kind === "generated" && fullUrl) {
      const dl = el("a", "dl", "Download image");
      dl.href = fullUrl;
      dl.download = "visionmind-generated.png";
      dl.target = "_blank"; dl.rel = "noopener noreferrer";
      dl.title = "Download this generated image";
      dl.setAttribute("aria-label", "Download generated image");
      cap.appendChild(dl);
    }
    fig.appendChild(cap);
    gallery.appendChild(fig);
  });
  col.appendChild(gallery);
}
const TTS_LOCALES = {en:"en-US",de:"de-DE",hi:"hi-IN",te:"te-IN",
  ta:"ta-IN",kn:"kn-IN",ml:"ml-IN",mr:"mr-IN",bn:"bn-IN",
  gu:"gu-IN",pa:"pa-IN",or:"or-IN",as:"as-IN",ur:"ur-PK",sa:"sa-IN"};
function replyMore() {
  const d = el("details", "reply-more");
  d.appendChild(el("summary", "", "More"));
  return d;
}
function trustPanelEl(panel) {
  if (!panel) return null;
  const box = el("div", "trust-panel level-" + (panel.level || "general"));
  box.setAttribute("aria-label", "Trust Panel");
  const head = el("div", "trust-head");
  head.appendChild(el("span", "", "Trust Panel"));
  head.appendChild(el("span", "", panel.summary || ""));
  box.appendChild(head);
  if (panel.verdict)
    box.appendChild(el("div", "trust-verdict", panel.verdict +
      (panel.abstain_recommended && !panel.abstained
        ? " · Decision engine suggests caution." : "")));
  /* v14: separated honest metrics — labels + evidence, no
     fabricated Truth %. Grounding 0 = no documents used, not wrong. */
  const labels = {factual_correctness: "Factual correctness",
    grounding: "Document grounding", relevance: "Relevance",
    instruction_compliance: "Instruction compliance",
    language: "Language", script: "Script", context: "Context"};
  const marks = {pass: "Pass", fail: "Fail", unknown: "Unknown"};
  if (panel.metrics) {
    const list = el("div", "trust-metrics");
    Object.keys(labels).forEach(k => {
      const m = panel.metrics[k];
      if (!m) return;
      const row = el("div", "trust-metric");
      row.appendChild(el("span", "tm-mark tm-" + m.status,
        marks[m.status] || "—"));
      row.appendChild(el("span", "tm-label", labels[k]));
      row.appendChild(el("span", "tm-detail", m.detail || ""));
      list.appendChild(row);
    });
    box.appendChild(list);
  }
  if (panel.how_calculated) {
    const det = el("details", "trust-how");
    det.appendChild(el("summary", "", "How is this calculated?"));
    det.appendChild(el("div", "", panel.how_calculated));
    box.appendChild(det);
  }
  box.title = panel.method || "";
  return box;
}
async function exportAnswer(format, data, question, btn) {
  try {
    const res = await apiFetch("/api/export", { method: "POST",
      body: JSON.stringify({ format: format, question: question || "",
        answer: data.answer || "", agent: data.active_agent || "",
        trust_panel: data.trust_panel || null,
        citations: data.citations || [] }) });
    const ex = res.export;
    let blob;
    if (ex.content_base64) {
      const bin = atob(ex.content_base64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      blob = new Blob([bytes], { type: ex.mime });
    } else blob = new Blob([ex.content], { type: ex.mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = ex.filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    btn.textContent = "Exported";
  } catch (e) { btn.textContent = "Export failed"; }
}

function postFeedback(payload) {
  fetch("/api/feedback", { method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
    body: JSON.stringify(payload) }).catch(() => {});
}
function showFeedbackReasons(col, kind, question, data) {
  col.querySelectorAll(".feedback-reasons").forEach(n => n.remove());
  const row = el("div", "feedback-reasons");
  row.appendChild(el("span", "fr-label",
    kind === "like" ? "Thanks! What was good?" : "Sorry — what went wrong?"));
  const reasons = kind === "like"
    ? [["helpful","Helpful"],["accurate","Accurate"],["other","Other"]]
    : [["wrong","Wrong"],["too_long","Too long"],["unclear","Unclear"],
       ["image_irrelevant","Images irrelevant"],["wrong_script","Wrong script/language"],["not_helpful","Not helpful"]];
  reasons.forEach(([code, label]) => {
    const b = el("button", "", label); b.type = "button";
    b.addEventListener("click", () => {
      postFeedback({ rating: kind, reason: code, question: question || "",
        answer: data.answer || "", agent: data.active_agent || "" });
      row.replaceChildren(el("span", "fr-label",
        "Saved — used to train Knov."));
    });
    row.appendChild(b);
  });
  col.appendChild(row);
}
let abMode = localStorage.getItem("knov_ab") === "1";
async function askAB(question) {
  showView("chat");
  if (!ensureChat()) return;
  addUser(question);
  const shell = botShell(); chatInner.appendChild(shell.box);
  shell.bodyEl.textContent = "Generating two options…";
  scrollChat();
  const base = { model: agentMode, language: lang,
    session_id: sessionId, history: historyTurns().slice(-12),
    images: false, reply_language:
      localStorage.getItem("knov_reply_language") || "auto" };
  const call = q => fetch("/api/ask", { method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
    body: JSON.stringify({ ...base, question: q }) })
    .then(r => r.json()).catch(() => ({ answer: "Could not generate." }));
  const [a, b] = await Promise.all([
    call(question),
    call(question + "\n\nAnswer differently: shorter, simple words, one everyday example.")]);
  shell.bodyEl.replaceChildren();
  shell.bodyEl.appendChild(el("p", "", "Which answer is better? Your choice trains Knov."));
  const grid = el("div", "ab-grid");
  [["Option A", a, b], ["Option B", b, a]].forEach(([label, mine, other]) => {
    const card = el("div", "ab-card");
    card.appendChild(el("h4", "", label));
    const body = el("div"); renderMarkdown(body, mine.answer || "");
    card.appendChild(body);
    const choose = el("button", "ab-choose", "Choose " + label);
    choose.type = "button";
    choose.addEventListener("click", () => {
      grid.querySelectorAll(".ab-card").forEach(c => c.classList.remove("chosen"));
      card.classList.add("chosen");
      fetch("/api/preference", { method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
        body: JSON.stringify({ prompt: question,
          chosen: mine.answer || "", rejected: other.answer || "" }) })
        .then(() => toast("Saved as training preference pair."))
        .catch(() => toast("Could not save choice.", false));
    });
    card.appendChild(choose);
    grid.appendChild(card);
  });
  shell.bodyEl.appendChild(grid);
  scrollChat();
}
function finalizeBot(shell, data, question, sourceOverride) {
  shell.box.classList.remove("streaming");
  clearImagePlaceholder(shell);
  clearShellStatus(shell);
  const col = shell.col;
  renderMarkdown(shell.bodyEl, data.answer);
  if (data.research_plan || (data.research_sources && data.research_sources.length)
      || shell._research)
    updateResearch(shell, { plan: data.research_plan,
      sources: data.research_sources || [],
      count: data.research_source_count }, true);
  linkifyCitations(shell, data.research_sources || []);
  if (data.llm_error) col.appendChild(el("div", "notice", data.llm_error));
  const meta = el("div", "meta");
  const nameEl = col.querySelector(".bot-name");
  if (nameEl && data.active_agent) nameEl.textContent = data.active_agent;
  const [cls, label] = modeLabel(data);
  meta.appendChild(el("span", "badge " + cls, label));
  if (data.auto_switched) {
    meta.appendChild(el("span", "route-chip autoswitch",
      "Auto-switched to " + (data.active_agent || "CodeMind-1B")));
  }
  if (data.sources_used && data.sources_used.length) {
    meta.appendChild(el("span", "route-chip",
      data.sources_used.join(" · ")));
  } else if (data.mode === "general-ai") {
    meta.appendChild(el("span", "route-chip",
      data.active_agent === "CodeMind-1B"
        ? "CodeMind-1B coding agent"
        : data.active_agent === "VisionMind-1B"
        ? "VisionMind-1B image agent"
        : "AI general knowledge"));
  }
  if (typeof data.decision_confidence === "number") {
    const dc = el("span", "decision-chip",
      "Routing confidence " +
      Math.round(data.decision_confidence * 100) + "%");
    dc.title = "Agent routing confidence only — not answer correctness";
    meta.appendChild(dc);
  }
  /* Confidence is only meaningful for document-grounded answers —
     never for greetings, general AI answers or abstentions. */
  const documentAnswer = !data.abstained &&
    (data.mode === "ai" || data.mode === "llm" || data.mode === "extractive");
  if (documentAnswer) {
    const pct = Math.round((data.confidence || 0) * 100);
    meta.appendChild(el("span", "", "Confidence " + pct + "%"));
    const meter = el("div", "meter"), fill = el("div");
    meter.setAttribute("role", "meter");
    meter.setAttribute("aria-label", "Answer confidence");
    meter.setAttribute("aria-valuemin", "0");
    meter.setAttribute("aria-valuemax", "100");
    meter.setAttribute("aria-valuenow", String(pct));
    fill.style.width = pct + "%";
    meter.appendChild(fill);
    meta.appendChild(meter);
  }
  if (data.memory_used) {
    meta.appendChild(el("span", "route-chip",
      "Memory used" + (typeof data.memory_used === "number"
        ? " (" + data.memory_used + ")" : "")));
  }
  if (data.truth_score) {
    const ts = data.truth_score;
    const badge = el("span", "badge truth",
      ts.citation_count ? ts.citation_count + " citation(s)"
                        : "No documents used");
    badge.title = ts.verdict + " · sources: " + ts.source_count +
      " · citations: " + ts.citation_count +
      (ts.contradictions && ts.contradictions.length
        ? " · Warning: " + ts.contradictions.join(" ") : "") +
      " · " + ts.method;
    meta.appendChild(badge);
  }
  if (data.privacy_mode)
    meta.appendChild(el("span", "route-chip privacy-on",
      "Privacy Mode — not saved"));
  const more = replyMore();
  more.appendChild(meta);
  if (data.personalization && data.personalization.banner)
    more.appendChild(el("div", "personal-banner",
      data.personalization.banner));
  const panelEl = trustPanelEl(data.trust_panel);
  if (panelEl) more.appendChild(panelEl);
  addGallery(col, data.generated_images, "generated");
  addGallery(more, data.images, "retrieved");
  if (data.citations && data.citations.length) {
    const det = el("details", "cites");
    det.appendChild(el("summary", "", "Sources (" + data.citations.length + ")"));
    const cards = el("div", "source-cards");
    data.citations.forEach((c, i) => {
      const card = el("div", "source-card");
      card.appendChild(el("span", "source-num", String(c.number || i + 1)));
      const main = el("div", "source-main");
      main.appendChild(el("div", "source-title",
        c.title || c.source || "Source checked"));
      let domain = "";
      if (c.url) { try { domain = new URL(c.url).hostname; } catch (e) {} }
      const sub = [domain || c.source, c.heading].filter(Boolean).join(" · ");
      if (sub) main.appendChild(el("div", "source-domain", sub));
      if (c.url && /^https?:\/\//i.test(c.url)) {
        const a = el("a", "source-open", "Open source");
        a.href = c.url; a.target = "_blank";
        a.rel = "noopener noreferrer";
        main.appendChild(a);
      }
      card.appendChild(main);
      cards.appendChild(card);
    });
    det.appendChild(cards);
    more.appendChild(det);
    /* Citation Graph: answer node -> source nodes (SVG). */
    const graphBtn = el("button", "chip", "Citation Graph");
    graphBtn.type = "button";
    graphBtn.setAttribute("aria-label", "Toggle citation graph");
    const graphBox = el("div", "cite-graph");
    graphBox.hidden = true;
    graphBtn.addEventListener("click", () => {
      graphBox.hidden = !graphBox.hidden;
      if (!graphBox.hidden && !graphBox.firstChild)
        graphBox.appendChild(citationGraph(data.citations, det));
    });
    more.appendChild(graphBtn);
    more.appendChild(graphBox);
  }
  if ($("debug").checked && data.chunks && data.chunks.length) {
    const det = el("details", "cites");
    det.appendChild(el("summary", "", "My document passages (" + data.chunks.length + ")"));
    data.chunks.forEach((c, i) => {
      const d = el("div", "chunk");
      d.appendChild(el("strong", "", "#" + (i + 1) + " " + c.source +
        (c.heading ? " — " + c.heading : "")));
      d.appendChild(el("div", "", c.text));
      det.appendChild(d);
    });
    more.appendChild(det);
  }
  const iconActions = el("div", "answer-actions");
  const feedbackKey = "knov_feedback";
  let feedback = {};
  try { feedback = JSON.parse(localStorage.getItem(feedbackKey) || "{}"); } catch (e) {}
  const fbId = (question || "") + "|" + String(data.answer || "").slice(0, 80);
  [["like", "thumbup", "Like this answer"], ["dislike", "thumbdown", "Dislike this answer"]]
    .forEach(([kind, glyph, label]) => {
      const b = el("button", ""); b.appendChild(iconEl(glyph));
      b.type = "button";
      b.title = label;
      b.setAttribute("aria-label", label);
      b.setAttribute("aria-pressed", String(feedback[fbId] === kind));
      b.addEventListener("click", () => {
        feedback[fbId] = feedback[fbId] === kind ? null : kind;
        try { localStorage.setItem(feedbackKey, JSON.stringify(feedback)); } catch (e) {}
        iconActions.querySelectorAll("button").forEach(x =>
          x.setAttribute("aria-pressed", "false"));
        b.setAttribute("aria-pressed", String(feedback[fbId] === kind));
        if (feedback[fbId] === kind)
          showFeedbackReasons(col, kind, question, data);
      });
      iconActions.appendChild(b);
    });
  const actions = iconActions;
  const copyBtn = el("button", ""); setIconLabel(copyBtn,"copy","Copy");
  copyBtn.type = "button";
  copyBtn.title = "Copy this answer to the clipboard";
  copyBtn.setAttribute("aria-label", "Copy answer");
  copyBtn.addEventListener("click", async () => {
    flashCopyLabel(copyBtn,
      await copyText(data.answer_full || data.answer), "Copy");
  });
  actions.appendChild(copyBtn);
  const ttsBtn = el("button", ""); setIconLabel(ttsBtn,"volume","Listen");
  ttsBtn.type = "button";
  ttsBtn.title = "Read this answer aloud";
  ttsBtn.setAttribute("aria-label", "Listen to answer");
  ttsBtn.addEventListener("click", () => {
    if (!("speechSynthesis" in window)) {
      ttsBtn.textContent = "No TTS"; return;
    }
    speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(
      String(data.answer || "").slice(0, 600));
    utter.lang = TTS_LOCALES[data.reply_language] || "en-US";
    speechSynthesis.speak(utter);
  });
  actions.appendChild(ttsBtn);
  if (question) {
    const regen = el("button", ""); setIconLabel(regen,"refresh","Regenerate");
    regen.type = "button";
    regen.title = "Ask the same question again";
    regen.setAttribute("aria-label", "Regenerate answer");
    regen.addEventListener("click", () => ask(question, sourceOverride, true));
    actions.appendChild(regen);
  }
  [["markdown", "MD"], ["pdf", "PDF"],
   ["share_card", "Share card"]].forEach(([fmt, label]) => {
    const b = el("button", ""); setIconLabel(b,"download",label);
    b.type = "button";
    b.title = "Export this answer as " + fmt.replace("_", " ");
    b.setAttribute("aria-label", "Export answer as " + fmt);
    b.addEventListener("click", () => exportAnswer(fmt, data, question, b));
    actions.appendChild(b);
  });
  if (data.download && data.download.content_base64) {
    const dl = el("button", "");
    setIconLabel(dl, "download", data.download.filename || "Download");
    dl.type = "button";
    dl.title = "Download the file created by the backend tool";
    dl.setAttribute("aria-label", "Download tool result file");
    dl.addEventListener("click", () => {
      const a = document.createElement("a");
      a.href = base64Download(data.download);
      a.download = data.download.filename || "knov-tool-output";
      document.body.appendChild(a);
      a.click();
      a.remove();
    });
    actions.appendChild(dl);
  }
  const _srcs = data.research_sources || [];
  if (_srcs.length) {
    const sb = el("button", "sources-btn",
      "Sources · " + _srcs.length);
    sb.type = "button";
    sb.setAttribute("aria-label",
      "Show the " + _srcs.length + " sources used");
    sb.addEventListener("click", () => {
      if (shell._research) {
        shell._research.expanded = true;
        updateResearch(shell, { sources: _srcs,
          count: _srcs.length }, true);
        shell._research.card.scrollIntoView(
          { behavior: reducedMotion() ? "auto" : "sm" + "ooth", block: "nearest" });
      }
    });
    actions.appendChild(sb);
  }
  col.appendChild(actions);
  if (more.childElementCount > 1) col.appendChild(more);
  if (false && data.mode !== "error") {
    const follow = el("div", "followups");
    follow.setAttribute("aria-label", "Suggested follow-ups");
    const followUps = (data.suggestions && data.suggestions.length)
      ? data.suggestions
      : ["Tell me more about this", "Explain it simply", "Give me an example"];
    followUps.forEach(t => {
      const chip = el("button", "chip", t);
      chip.type = "button";
      chip.title = "Follow-up: " + t;
      chip.setAttribute("aria-label", "Follow-up question: " + t);
      chip.addEventListener("click", () => {
        if (t === "Open Tools") { showView("tools"); return; }
        ask(t);
      });
      follow.appendChild(chip);
    });
    col.appendChild(follow);
  }
  scrollChat();
}

/* ---------- v9 Agent Team + Compare ---------- */
let teamMode = false;
let compareMode = false;
function syncTeamCompareChips() {
  const t = $("chip-team"), c = $("chip-compare");
  if (t) t.setAttribute("aria-pressed", String(teamMode));
  if (c) c.setAttribute("aria-pressed", String(compareMode));
}
async function askTeamOrCompare(question) {
  if (asking) return;
  asking = true;
  showView("chat");
  ensureChat();
  addUser(question);
  sendBtn.disabled = true;
  const shell = botShell();
  const nameEl = shell.col.querySelector(".bot-name");
  if (nameEl) nameEl.textContent = teamMode ? "Agent Team" : "Compare Agents";
  shell.bodyEl.appendChild(el("div", "helper", teamMode
    ? "ResearchMind → Knov → CodeMind → VisionMind working…"
    : "Asking agents side by side…"));
  chatInner.appendChild(shell.box);
  if (isImageGenRequest(question)) showImagePlaceholder(shell, question);
  scrollChat();
  const payload = {
    session_id: sessionId,
    reply_language: localStorage.getItem("knov_reply_language") || "auto",
    privacy_mode: localStorage.getItem("knov_privacy") === "1"
  };
  try {
    if (teamMode) {
      const data = await apiFetch("/api/team", { method: "POST",
        body: JSON.stringify({ ...payload, task: question }) });
      const team = data.team;
      renderMarkdown(shell.bodyEl, team.final_answer || "");
      const panelEl = trustPanelEl(team.trust_panel);
      if (panelEl) { const m = replyMore(); m.appendChild(panelEl);
        shell.col.appendChild(m); }
      const steps = el("div", "team-steps");
      steps.setAttribute("aria-label", "Agent Team steps");
      team.steps.forEach(step => {
        const card = el("div", "team-step");
        card.appendChild(el("div", "step-status",
          "Step " + step.step + " · " + step.role + " · " + step.status));
        card.appendChild(el("h4", "", step.agent));
        const body = el("div", "");
        renderMarkdown(body, step.answer || "");
        card.appendChild(body);
        const p = trustPanelEl(step.trust_panel);
        if (p) { const m = replyMore(); m.appendChild(p);
          card.appendChild(m); }
        steps.appendChild(card);
      });
      shell.col.appendChild(steps);
    } else {
      const data = await apiFetch("/api/compare", { method: "POST",
        body: JSON.stringify({ ...payload, question: question,
          agents: ["knov-1b", "researchmind-1b"] }) });
      const cmp = data.compare;
      renderMarkdown(shell.bodyEl,
        "Side-by-side answers. Best Trust Panel: **" +
        (cmp.best_trust_agent || "—") + "**");
      const grid = el("div", "compare-grid");
      grid.setAttribute("aria-label", "Compare agents side by side");
      cmp.results.forEach(result => {
        const card = el("div", "compare-card" +
          (result.agent === cmp.best_trust_agent ? " best" : ""));
        card.appendChild(el("h4", "", result.agent +
          (result.agent === cmp.best_trust_agent ? " · best trust" : "")));
        const body = el("div", "");
        renderMarkdown(body, result.answer || "");
        card.appendChild(body);
        const p = trustPanelEl(result.trust_panel);
        if (p) { const m = replyMore(); m.appendChild(p);
          card.appendChild(m); }
        grid.appendChild(card);
      });
      shell.col.appendChild(grid);
    }
  } catch (e) {
    const errBox = el("div", "notice",
      "Error: " + (e.message || "request failed"));
    errBox.setAttribute("role", "alert");
    shell.bodyEl.replaceChildren(errBox);
  }
  clearImagePlaceholder(shell);
  clearShellStatus(shell);
  asking = false;
  sendBtn.disabled = false;
  updateSend();
  scrollChat();
  q.focus();
}

/* ---------- ask (SSE streaming, /api/ask fallback) ---------- */
async function ask(question, sourceOverride, isRegenerate) {
  question = (question || "").trim();
  if (!question) return;
  if (asking) { toast("Still answering — wait a moment, then send again."); return; }
  let failed = false;
  try { await askInner(question, sourceOverride, isRegenerate); }
  catch (e) {
    failed = true;
    toast("Something went wrong: " + (e.message || e), false);
  }
  finally {
    asking = false;
    sendBtn.title = "Send message (Enter)";
    sendBtn.setAttribute("aria-label", "Send message");
    updateSend();
    announce(failed ? "Something went wrong. Please try again."
                    : "Answer ready");
  }
}
async function askInner(question, sourceOverride, isRegenerate) {
  asking = true;
  showView("chat");
  const chatRecord = ensureChat();
  const privacyOn = localStorage.getItem("knov_privacy") === "1";
  if (currentUser && !chatRecord.serverId && !isRegenerate && !privacyOn)
    await ensureServerChat(chatRecord, question);
  if (!isRegenerate) addUser(question);
  sendBtn.disabled = true;
  sendBtn.title = "Knov-1B is answering…";
  sendBtn.setAttribute("aria-label", "Answering, please wait");
  const shell = botShell();
  chatInner.appendChild(shell.box);
  if (isImageGenRequest(question) ||
      (!autoSwitch && selectedAgent === "visionmind-1b")) {
    showImagePlaceholder(shell, question);
  } else {
    const typing = el("span", "typing");
    typing.setAttribute("aria-label", "Knov-1B is typing");
    typing.appendChild(el("i")); typing.appendChild(el("i")); typing.appendChild(el("i"));
    shell.bodyEl.appendChild(typing);
  }
  scrollChat();
  const payload = {
    question: activeAssistantPrefix() + question,
    model: agentMode,
    language: lang,
    top_k: parseInt($("topk").value, 10),
    source: sourceOverride !== undefined ? sourceOverride : ($("source").value || null),
    session_id: sessionId,
    history: historyTurns().slice(-12),
    images: $("images").checked,
    speed: localStorage.getItem("knov_speed") === "instant" ? "instant" : "auto"
  };
  if (chatRecord.serverId) payload.chat_id = chatRecord.serverId;
  payload.privacy_mode = localStorage.getItem("knov_privacy") === "1";
  if (payload.privacy_mode) delete payload.chat_id;
  payload.reply_language =
    localStorage.getItem("knov_reply_language") || "auto";
  if (isRegenerate) payload.regenerate = true;
  if (payload.images === undefined) delete payload.images;
  let streamedText = "";
  let finalData = null;
  try {
    askController = ("AbortController" in window) ? new AbortController() : null;
    const res = await fetch("/api/ask/stream", {
      method: "POST", credentials: "same-origin",
      signal: askController ? askController.signal : undefined,
      headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
      body: JSON.stringify(payload)
    });
    if (!res.ok || !res.body) throw new Error("stream unavailable");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let event = "message", dataText = "";
        block.split("\n").forEach(line => {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          if (line.startsWith("data:")) dataText += line.slice(5).trim();
        });
        if (!dataText) continue;
        const data = JSON.parse(dataText);
        if (event === "meta") {
          const nameEl = shell.col.querySelector(".bot-name");
          if (nameEl && data.active_agent) nameEl.textContent = data.active_agent;
          if (data.intent === "image_generate" ||
              data.active_agent === "VisionMind-1B")
            showImagePlaceholder(shell, question);
          if (data.auto_switched) {
            $("model-pill").textContent = data.active_agent;
            document.body.classList.toggle("agent-codemind",
              data.active_agent === "CodeMind-1B");
            document.body.classList.toggle("agent-visionmind",
              data.active_agent === "VisionMind-1B");
            document.body.classList.toggle("agent-researchmind",
              data.active_agent === "ResearchMind-1B");
          }
        } else if (event === "research") {
          const typing = shell.bodyEl.querySelector(".typing");
          if (typing) typing.remove();
          updateResearch(shell, data, false);
        } else if (event === "progress") {
          if (!shell._research) handleProgressEvent(shell, data, question);
        } else if (event === "delta") {
          clearShellStatus(shell);
          streamedText += data.text || "";
          shell.box.classList.add("streaming");
          renderMarkdown(shell.bodyEl, streamedText);
          scrollChat();
        } else if (event === "done") {
          finalData = data;
        } else if (event === "error") {
          finalData = { answer: data.error || "Something went wrong.", confidence: 0,
                        abstained: true, mode: "error", citations: [], chunks: [], images: [] };
        }
      }
    }
    if (!finalData) throw new Error("stream ended early");
  } catch (err) {
    if (err && err.name === "AbortError") {
      finalData = { answer: streamedText || "Generation stopped.",
        confidence: 0, abstained: false, mode: "stopped",
        citations: [], chunks: [], images: [] };
    } else if (!streamedText) {
      try {
        const res = await fetch("/api/ask", {
          method: "POST", credentials: "same-origin",
          headers: { "Content-Type": "application/json", "X-Knov-Request": "1" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        finalData = res.ok ? data : {
          answer: data.error || "Something went wrong.", confidence: 0,
          abstained: true, mode: "error", citations: [], chunks: [], images: []
        };
      } catch (e2) {
        finalData = {
          answer: "Could not reach the Knov server. Is it still running?",
          confidence: 0, abstained: true, mode: "error",
          citations: [], chunks: [], images: []
        };
      }
    } else {
      finalData = {
        answer: streamedText, confidence: 0, abstained: false,
        mode: "extractive", citations: [], chunks: [], images: []
      };
    }
  }
  if (finalData && finalData.chat_id) {
    chatRecord.serverId = finalData.chat_id;
    chatRecord.loaded = true;
  }
  finalizeBot(shell, finalData, question, sourceOverride);
  applyAgentMode(); /* restore pill/accent after any auto-switch */
  if (!isRegenerate) {
    chatRecord.turns.push({ role: "user", content: question });
    chatRecord.turns.push({ role: "assistant", content: finalData.answer || "",
      generated_images: finalData.generated_images || [],
      images: finalData.images || [] });
    chatRecord.turns = chatRecord.turns.slice(-60);
    chatRecord.title = chatTitle(chatRecord.turns);
    chatRecord.updated = Date.now();
    saveChats();
    renderChatList();
    if (currentUser) refreshStats();
  }
  asking = false;
  sendBtn.title = "Send message (Enter)";
  sendBtn.setAttribute("aria-label", "Send message");
  updateSend();
  q.focus();
}

/* ---------- composer ---------- */
function autoGrow() {
  q.style.height = "auto";
  q.style.height = Math.min(q.scrollHeight, 180) + "px";
}
function updateSend() {
  sendBtn.disabled = asking || !q.value.trim();
  chat.setAttribute("aria-busy", String(asking));
  const stop = $("stop-btn");
  if (stop) stop.hidden = !asking;
}
$("stop-btn").addEventListener("click", () => {
  if (askController) askController.abort();
  toast("Stopping generation…");
});
q.addEventListener("input", () => { autoGrow(); updateSend(); });
q.addEventListener("keyup", updateSend);
q.addEventListener("change", updateSend);
q.addEventListener("paste", () => setTimeout(updateSend, 0));
/* v9.1 watchdog: Send can never stay stuck disabled while text exists
   (covers autofill, programmatic value sets, missed input events). */
setInterval(updateSend, 1000);
updateSend();
q.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    form.requestSubmit();
  }
});
form.addEventListener("submit", e => {
  e.preventDefault();
  const question = q.value.trim();
  if (!question) return;
  if (asking) { toast("Still answering — your text is kept, send again in a moment."); return; }
  q.value = "";
  autoGrow();
  updateSend();
  if (abMode) { askAB(question).catch(()=>{}); }
  else if (teamMode || compareMode) {
    const run = askTeamOrCompare(question);
    teamMode = false; compareMode = false; syncTeamCompareChips();
    run.catch(()=>{});
  } else ask(question);
});
function syncImagesState() {
  $("images-state").textContent = $("images").checked ? "on" : "off";
  const chip = $("chip-web");
  if (chip) chip.setAttribute("aria-pressed", String($("images").checked));
  const si = $("settings-images");
  if (si) si.checked = $("images").checked;
}
$("images").addEventListener("change", syncImagesState);
syncImagesState();

/* ---------- CV guidance quick actions ---------- */
const CV_QUESTIONS = {
  summary: {
    q: "Summarise my CV: education, work experience, skills, projects and languages in my uploaded CV resume.",
    source: "__uploads__"
  },
  skills: {
    q: "Which skills, tools, programming languages and technologies are listed in my uploaded CV resume?",
    source: "__uploads__"
  },
  improve: {
    q: "How can I improve my CV? Review my uploaded CV summary, experience bullets and skills, and suggest stronger wording and anything important that is missing.",
    source: null
  }
};
document.querySelectorAll("[data-cv]").forEach(btn => {
  btn.addEventListener("click", () => {
    const item = CV_QUESTIONS[btn.dataset.cv];
    if (item) { closeSidebar(); ask(item.q, item.source); }
  });
});
$("match-jd").addEventListener("click", async () => {
  const jd = $("jd").value.trim();
  if (!jd) { uploadStatus("Paste a job description first.", false); return; }
  try {
    await uploadText("job-description.txt", jd);
    closeSidebar();
    ask(
      "Match my CV to this job description: which required skills and experience match, " +
      "which requirements are missing or weak, and what should I improve or highlight?",
      null
    );
  } catch (err) {
    uploadStatus(err.message || "Could not add the job description.", false);
  }
});

/* ---------- init ---------- */
renderChatList();
renderTurns();
refreshSources();
autoGrow();
updateSend();
if (window.innerWidth > 860) q.focus();

/* ---------- v4: search, panels, templates, discover, settings ---------- */
/* v11: answer toolbar + chips live in Settings > More tools. */
$("chat-search").addEventListener("input", renderChatList);
$("view-all-history").addEventListener("click", () => {
  $("chat-search").value = "";
  renderChatList();
  showView("projects");
});
function togglePanel(btnId, panelId) {
  const btn = $(btnId), panel = $(panelId);
  btn.addEventListener("click", () => {
    const open = panel.hidden;
    ["panel-templates", "panel-discover", "panel-settings"].forEach(id => {
      if (id !== panelId) $(id).hidden = true;
    });
    ["nav-templates", "nav-discover", "nav-settings"].forEach(id => {
      if (id !== btnId) $(id).setAttribute("aria-expanded", "false");
    });
    panel.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
  });
}
togglePanel("nav-templates", "panel-templates");
togglePanel("nav-discover", "panel-discover");
togglePanel("nav-settings", "panel-settings");
function openSettings() {
  if ($("panel-settings").hidden) $("nav-settings").click();
  $("sidebar").classList.add("open");
  $("backdrop").classList.add("show");
  $("panel-settings").scrollIntoView({ behavior: reducedMotion() ? "auto" : "sm" + "ooth", block: "nearest" });
}
const _gear = $("settings-gear");
if (_gear) _gear.addEventListener("click", () => showView("settings"));
$("clear-chats").addEventListener("click", () => clearAllChats());
$("clear-uploads-settings").addEventListener("click", () => $("clear-docs").click());
const TEMPLATES = {
  "cv-summary": () => uploads.length
    ? ask("Summarise my CV: education, experience, skills and projects",
          "__uploads__")
    : (() => { toast("Upload your CV first with the + button, then tap CV summary again."); pickFile(ACCEPT_ALL, "summarise"); })(),
  "resume-improve": () => fillComposer(
    "Improve my resume: stronger summary, bullets and skills for "),
  "job-match": () => fillComposer(
    "Match my CV to this job description: "),
  "explain": () => fillComposer("Explain simply: "),
  "translate": () => fillComposer(
    "Translate this into Hindi and explain it simply: "),
  "debug-code": () => fillComposer("Debug my code: "),
  "explain-code": () => fillComposer("Explain this code: "),
  "sql-query": () => fillComposer(
    "Write a SQL query to count users per city from a users table"),
  "python-function": () => fillComposer(
    "Write a Python function that "),
  "interview": () => ask(
    "Give me interview practice questions and model answers for a data analyst role")
};
document.querySelectorAll("[data-template]").forEach(btn => {
  btn.addEventListener("click", () => {
    closeSidebar();
    (TEMPLATES[btn.dataset.template] || (() => {}))();
  });
});
const DISCOVER = {
  india: "Tell me about India: its states, festivals, ISRO and everyday life",
  world: "What is the capital of France and when was the Eiffel Tower built?",
  science: "Explain how photosynthesis and the water cycle work",
  history: "Tell me a turning point in world history and why it mattered",
  careers: "What skills does a data analyst need, and how do I build them?",
  money: "Explain money basics in India: UPI, savings and income tax in simple words"
};
document.querySelectorAll("[data-discover]").forEach(btn => {
  btn.addEventListener("click", () => {
    closeSidebar();
    ask(DISCOVER[btn.dataset.discover]);
  });
});
document.addEventListener("keydown", e => {
  if (!(e.metaKey || e.ctrlKey) || e.altKey) return;
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
  if (!$("auth-modal").hidden) return;
  const key = e.key.toLowerCase();
  if (key === "s") { e.preventDefault(); openSidebar(); $("chat-search").focus(); }
  else if (key === "g") { e.preventDefault(); showView("settings"); }
});
/* ---------- v6 dashboard: views, auth, server data ---------- */
async function apiFetch(path, options) {
  options = options || {};
  const method = (options.method || "GET").toUpperCase();
  const headers = Object.assign({}, options.headers || {});
  if (method !== "GET" && method !== "HEAD") {
    headers["X-Knov-Request"] = "1";
    if (options.body && !headers["Content-Type"])
      headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, Object.assign({}, options, {
    method: method, headers: headers, credentials: "same-origin"
  }));
  let data = {};
  try { data = await res.json(); } catch (e) { data = {}; }
  if (!res.ok) throw new Error(data.error || data.message ||
    ("Request failed (" + res.status + ")"));
  return data;
}
function pickList(data, keys) {
  if (Array.isArray(data)) return data;
  for (const k of keys) if (data && Array.isArray(data[k])) return data[k];
  return [];
}
function parseTime(v) {
  if (typeof v === "number") return v < 1e12 ? v * 1000 : v;
  const t = Date.parse(v || "");
  return isNaN(t) ? Date.now() : t;
}
function fmtDate(v) {
  const d = new Date(parseTime(v));
  return d.toLocaleDateString(undefined,
    { day: "numeric", month: "short", year: "numeric" });
}
const VIEW_IDS = ["home", "chat", "documents", "knowledge", "templates",
                  "projects", "tools", "settings", "research", "image",
                  "code", "design", "agents", "training"];
function showView(name, opts) {
  if (!VIEW_IDS.includes(name)) name = "home";
  currentView = name;
  closeMenus(null);
  const sr = $("search-results"); if (sr) sr.hidden = true;
  if (location.hash !== "#" + name)
    history.replaceState(null, "", "#" + name);
  VIEW_IDS.forEach(v => {
    if (v === "chat") { $("chat").hidden = name !== "chat"; return; }
    const section = $("view-" + v);
    if (section) section.hidden = name !== v;
  });
  $("composer").hidden = !["home","chat","research","image","code","design","agents"].includes(name);
  document.querySelectorAll("[data-view]").forEach(btn => {
    const active = btn.dataset.view === name;
    btn.classList.toggle("active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
  closeSidebar();
  if (name === "documents") { renderDocumentsView(); refreshDocuments(); }
  if (name === "knowledge") renderKnowledge();
  if (name === "projects") renderProjects();
  if (name === "settings") { renderMemory(); syncSettingsSourceOptions(); }
  if (name === "tools" && typeof loadBackendTools === "function")
    loadBackendTools();
  if (name === "home") { renderRecent(); updateStatsUI(); }
  if (!(opts && opts.noFocus)) {
    const sec = name === "chat" ? null : $("view-" + name);
    const h = sec && sec.querySelector(".view-title");
    if (h) { h.setAttribute("tabindex", "-1"); h.focus({ preventScroll: true }); }
  }
}
document.querySelectorAll("[data-view]").forEach(btn =>
  btn.addEventListener("click", () => showView(btn.dataset.view)));
document.querySelectorAll("[data-feature]").forEach(btn =>
  btn.addEventListener("click", () => {
    const f = btn.dataset.feature;
    if (f === "analyze") pickFile(ACCEPT_ALL, "summarise");
    else if (f === "chat-docs") {
      if (uploads.length || serverDocuments.length)
        ask("Summarise my uploaded documents: key points and important details.",
            "__uploads__");
      else { showView("documents"); }
    }
    else if (f === "knowledge") showView("knowledge");
    else if (f === "create")
      fillComposer("Write a piece of content about ");
  }));
$("upload-doc-btn").addEventListener("click", () => pickFile(ACCEPT_ALL));
$("docs-upload-btn").addEventListener("click", () => pickFile(ACCEPT_ALL));
$("docs-chat-btn").addEventListener("click", () => { showView("chat"); q.focus(); });

/* theme (dark default, moon toggles light) */
function applyTheme(light) {
  document.body.classList.toggle("light", !!light);
  $("theme-btn").replaceChildren(iconEl(light ? "sun" : "moon"));
  localStorage.setItem("knov_theme", light ? "light" : "dark");
}
function toggleTheme() {
  applyTheme(!document.body.classList.contains("light"));
}
$("theme-btn").addEventListener("click", toggleTheme);
$("settings-theme-btn").addEventListener("click", toggleTheme);
applyTheme(localStorage.getItem("knov_theme") === "light");


/* v10.2 right side panel: hidden by default, drawer toggle */
(function(){
  const panel=$("right-panel"), back=$("right-panel-backdrop"),
        toggle=$("right-panel-toggle"), closeBtn=$("right-panel-close");
  if(!panel||!toggle) return;
  function setOpen(open,persist){
    panel.classList.toggle("open",open);
    panel.setAttribute("aria-hidden",open?"false":"true");
    if(open) panel.removeAttribute("inert"); else panel.setAttribute("inert","");
    if(back) back.hidden=!open;
    toggle.setAttribute("aria-expanded",open?"true":"false");
    if(persist!==false){try{localStorage.setItem("knov_right_panel",open?"1":"0")}catch(e){}}
  }
  let saved="0"; try{saved=localStorage.getItem("knov_right_panel")||"0"}catch(e){}
  setOpen(saved==="1",false);
  toggle.addEventListener("click",()=>setOpen(!panel.classList.contains("open")));
  if(closeBtn) closeBtn.addEventListener("click",()=>setOpen(false));
  if(back) back.addEventListener("click",()=>setOpen(false));
  document.addEventListener("keydown",e=>{if(e.key==="Escape")setOpen(false)});
})();

/* model radios (right panel) + composer chips stay in sync */
function syncModelRadios() {
  const value = autoSwitch ? "auto" : selectedAgent;
  document.querySelectorAll('input[name="model-radio"]').forEach(r => {
    r.checked = r.value === value;
  });
  const code = $("chip-code");
  if (code) code.setAttribute("aria-pressed",
    String(!autoSwitch && selectedAgent === "codemind-1b"));
  const research = $("chip-research");
  if (research) research.setAttribute("aria-pressed",
    String(!autoSwitch && selectedAgent === "researchmind-1b"));
}
document.querySelectorAll('input[name="model-radio"]').forEach(r =>
  r.addEventListener("change", () => {
    if (r.value === "auto") { autoSwitch = true; }
    else { selectedAgent = r.value; autoSwitch = false; }
    applyAgentMode();
  }));
$("chip-attach").addEventListener("click", () => pickFile(ACCEPT_ALL));
$("chip-web").addEventListener("click", () => {
  if ($("images").disabled) {
    uploadStatus("Images are unavailable on this server.", false);
    return;
  }
  $("images").checked = !$("images").checked;
  syncImagesState();
  uploadStatus($("images").checked
    ? "Web Search on — credited images can appear in answers."
    : "Web Search off — text answers only.", true);
});
$("chip-code").addEventListener("click", () => {
  showView("chat");
  if (!autoSwitch && selectedAgent === "codemind-1b") {
    autoSwitch = true;
    uploadStatus("Code Mode off — Auto switching restored.", true);
  } else {
    selectedAgent = "codemind-1b";
    autoSwitch = false; /* Code Mode locks CodeMind-1B */
    uploadStatus("Code Mode on — locked to CodeMind-1B.", true);
  }
  applyAgentMode();
  q.focus();
});
$("chip-research").addEventListener("click", () => {
  showView("chat");
  if (!autoSwitch && selectedAgent === "researchmind-1b") {
    autoSwitch = true;
    uploadStatus("Research Mode off — Auto switching restored.", true);
  } else {
    selectedAgent = "researchmind-1b";
    autoSwitch = false;
    uploadStatus("Research Mode on — ResearchMind-1B evidence reports.", true);
  }
  applyAgentMode();
  q.focus();
});
$("chip-team").addEventListener("click", () => {
  showView("chat");
  teamMode = !teamMode;
  if (teamMode) compareMode = false;
  syncTeamCompareChips();
  uploadStatus(teamMode
    ? "Agent Team on — all agents collaborate on your next message."
    : "Agent Team off.", true);
  q.focus();
});
$("chip-compare").addEventListener("click", () => {
  showView("chat");
  compareMode = !compareMode;
  if (compareMode) teamMode = false;
  syncTeamCompareChips();
  uploadStatus(compareMode
    ? "Compare on — Knov vs ResearchMind side by side."
    : "Compare off.", true);
  q.focus();
});
const abChip = $("chip-ab");
if (abChip) {
  abChip.setAttribute("aria-pressed", String(abMode));
  abChip.addEventListener("click", () => {
    abMode = !abMode;
    localStorage.setItem("knov_ab", abMode ? "1" : "0");
    abChip.setAttribute("aria-pressed", String(abMode));
    toast(abMode ? "A/B Train on — two answers, you choose."
                 : "A/B Train off.");
  });
}
$("chip-image").addEventListener("click", () => {
  showView("chat");
  const prefix = "Generate an image of ";
  if (!q.value.startsWith(prefix)) q.value = prefix + q.value;
  autoGrow(); updateSend(); q.focus();
  q.setSelectionRange(q.value.length, q.value.length);
});
function applyHealthFeatures() {
  const db = $("account-db");
  if (db) db.textContent = healthFeatures.db === "supabase"
    ? "Data stored in Supabase" : "";
  const vm = $("visionmind-engine");
  if (vm) vm.textContent = healthFeatures.visionmind_engine
    ? "VisionMind-1B engine: " + healthFeatures.visionmind_engine
      + " (server-configured; own trained model swaps in via env)"
    : "VisionMind-1B engine: not configured on this server yet";
  const rm = $("researchmind-engine");
  if (rm) rm.textContent = healthFeatures.researchmind_engine
    ? "ResearchMind-1B engine: " + healthFeatures.researchmind_engine +
      (healthFeatures.perplexity_configured
        ? " (Perplexity Sonar, separate paid API)"
        : " (server AI + retrieval; Perplexity Sonar needs its own key)")
    : "";
  const dc = $("decider-status");
  if (dc) dc.textContent = healthFeatures.decider_enabled
    ? "Decision Engine: Perplexity Decider V1.3 on NVIDIA" +
      (healthFeatures.decider_key_source
        ? " (" + healthFeatures.decider_key_source + ")" : "")
    : healthFeatures.decider_available
    ? "Decision Engine: local router (Decider available — set DECIDER_API_KEY to enable)"
    : "Decision Engine: local router";
  const wa = $("whatsapp-status");
  if (wa) wa.textContent = healthFeatures.whatsapp_webhook
    ? "WhatsApp webhook: verify token configured (Meta setup)"
    : "WhatsApp webhook: not configured yet (see README setup)";
  const chip = $("chip-image");
  if (chip && healthFeatures.image_generation === false) {
    chip.disabled = true;
    chip.title = "Image generation is unavailable on this server";
  } else if (chip) {
    chip.disabled = false;
    chip.title = "Generate an image with VisionMind-1B — prefixes your prompt";
  }
}

/* ---------- stats, usage, recent activity ---------- */
async function refreshStats() {
  try { serverStats = await apiFetch("/api/stats"); }
  catch (e) { serverStats = null; }
  updateStatsUI();
  renderRecent();
}
function localCounts() {
  return {
    chats: chats.length,
    documents: currentUser ? serverDocuments.length : uploads.length,
    messages: chats.reduce((n, c) => n + (c.turns ? c.turns.length : 0), 0),
    memories: memoryItems.length
  };
}
function updateStatsUI() {
  const local = localCounts();
  const st = serverStats || {};
  const counts = {
    chats: currentUser && typeof st.chats === "number" ? st.chats : local.chats,
    documents: currentUser && typeof st.documents === "number"
      ? st.documents : local.documents,
    messages: currentUser && typeof st.messages === "number"
      ? st.messages : local.messages,
    memories: currentUser && typeof st.memories === "number"
      ? st.memories : local.memories
  };
  $("stat-chats").textContent = counts.chats;
  $("stat-documents").textContent = counts.documents;
  $("stat-sources").textContent = counts.memories;
  $("stat-messages").textContent = counts.messages;
  $("usage-counts").textContent = counts.chats + " chats · " +
    counts.documents + " documents · " + counts.memories + " memories";
  $("stat-note").textContent = currentUser
    ? "Real counts from your account."
    : "Real counts from this browser — your chats and documents only.";
}
function renderRecent() {
  const box = $("recent-activity");
  if (!box) return;
  box.replaceChildren();
  let items = [];
  if (serverStats && Array.isArray(serverStats.recent) && serverStats.recent.length)
    items = serverStats.recent.slice(0, 6).map(r => ({
      kind: r.type || "activity", title: r.title || "Untitled",
      when: r.created_at, id: r.id || r.chat_id || null
    }));
  else
    items = [...chats].sort((a, b) => b.updated - a.updated).slice(0, 6)
      .map(c => ({ kind: "chat", title: c.title || "New chat",
                   when: c.updated, id: c.id }));
  items.forEach(item => {
    const row = el("button", "list-row");
    row.type = "button";
    row.title = "Open: " + item.title;
    row.setAttribute("aria-label", "Recent " + item.kind + ": " + item.title);
    row.appendChild(el("span", "lr-kind", item.kind));
    row.appendChild(el("span", "lr-main", item.title));
    if (item.when) row.appendChild(el("small", "", fmtDate(item.when)));
    row.addEventListener("click", () => {
      if (item.kind === "document") { showView("documents"); return; }
      const target = chats.find(c => c.id === item.id ||
        String(c.serverId) === String(item.id));
      if (target) openChat(target.id);
      else showView("projects");
    });
    box.appendChild(row);
  });
  $("recent-empty").hidden = items.length > 0;
}

/* ---------- documents view ---------- */
async function refreshDocuments() {
  if (!currentUser) { renderDocumentsView(); return; }
  try {
    const data = await apiFetch("/api/documents");
    serverDocuments = pickList(data, ["documents", "items"]);
  } catch (e) { /* keep last known list */ }
  renderDocumentsView();
  updateStatsUI();
}
function docName(d) {
  return d.filename || d.name || d.source || d.title || "Document";
}
function renderDocumentsView() {
  const box = $("documents-list");
  if (!box) return;
  const docs = currentUser ? serverDocuments : uploads;
  $("documents-sub").textContent = currentUser
    ? "Documents saved to your account. Ask about them in chat."
    : "Session uploads (server memory, auto-deleted after ~2 hours). " +
      "Sign in to keep documents in your account.";
  box.replaceChildren();
  docs.forEach(d => {
    const row = el("div", "list-row");
    row.appendChild(el("span", "lr-kind", "doc"));
    row.appendChild(el("span", "lr-main", docName(d)));
    const meta = [];
    if (d.created_at) meta.push(fmtDate(d.created_at));
    if (meta.length) row.appendChild(el("small", "", meta.join(" · ")));
    const askBtn = el("button", "btn ghost small", "Ask");
    askBtn.type = "button";
    askBtn.title = "Ask about " + docName(d);
    askBtn.setAttribute("aria-label", "Ask about " + docName(d));
    askBtn.addEventListener("click", () =>
      ask("Summarise the document " + docName(d) +
          ": key points, important details and conclusions.",
          currentUser ? null : "__uploads__"));
    row.appendChild(askBtn);
    const actions = el("div", "doc-actions");
    [["Poster", "Make a poster from the document " + docName(d) +
        ": headline, key points and a generated image."],
     ["Exam", "Make exam flashcards and a quiz from the document " +
        docName(d) + "."],
     ["CV Match", "Match my CV document " + docName(d) +
        " against a job I am applying for and list missing skills."],
     ["X-Ray", "X-Ray the document " + docName(d) +
        ": summary, dates, risks and missing items."]
    ].forEach(([label, prompt]) => {
      const b = el("button", "chip", label);
      b.type = "button";
      b.title = label + " — one click from this document";
      b.setAttribute("aria-label", label + " for " + docName(d));
      b.addEventListener("click", () =>
        ask(prompt, currentUser ? null : "__uploads__"));
      actions.appendChild(b);
    });
    row.appendChild(actions);
    const del = el("button", "chat-del", "×");
    del.type = "button";
    del.title = currentUser && d.id !== undefined
      ? "Delete this document from your account"
      : "Clear session uploads (guest uploads are cleared together)";
    del.setAttribute("aria-label", currentUser && d.id !== undefined ? "Delete document: " + docName(d) : "Clear all session uploads");
    del.addEventListener("click", () => deleteDocument(d));
    row.appendChild(del);
    box.appendChild(row);
  });
  $("documents-empty").hidden = docs.length > 0;
}
async function deleteDocument(d) {
  if (currentUser && d.id !== undefined && d.id !== null) {
    try {
      await apiFetch("/api/documents/" + encodeURIComponent(d.id),
        { method: "DELETE" });
      serverDocuments = serverDocuments.filter(x => x.id !== d.id);
      uploadStatus("Deleted " + docName(d) + ".", true);
    } catch (e) {
      uploadStatus(e.message || "Could not delete that document.", false);
    }
    renderDocumentsView(); refreshStats(); refreshSources();
  } else {
    $("clear-docs").click();
    setTimeout(() => { renderDocumentsView(); refreshStats(); }, 400);
  }
}

/* ---------- Library view (user documents only, v8) ---------- */
function renderKnowledge() {
  const box = $("knowledge-list");
  if (!box) return;
  box.replaceChildren();
  const docs = currentUser ? serverDocuments : uploads;
  docs.forEach(d => {
    const row = el("button", "list-row");
    row.type = "button";
    row.title = "Ask about " + docName(d) + " in chat";
    row.setAttribute("aria-label", "Ask about " + docName(d));
    row.appendChild(el("span", "lr-kind", "doc"));
    row.appendChild(el("span", "lr-main", docName(d)));
    if (d.created_at)
      row.appendChild(el("small", "", fmtDate(d.created_at)));
    row.addEventListener("click", () =>
      ask("Summarise the document " + docName(d) +
          ": key points, important details and conclusions.",
          currentUser ? null : "__uploads__"));
    box.appendChild(row);
  });
  $("knowledge-empty").hidden = docs.length > 0;
  if (!docs.length)
    $("knowledge-empty").textContent =
      "No documents yet — upload a CV or PDF to build your Library.";
}

/* ---------- projects view (chats grouped by date) ---------- */
function renderProjects() {
  const box = $("projects-list");
  if (!box) return;
  box.replaceChildren();
  const now = new Date(); now.setHours(0, 0, 0, 0);
  const groups = [["Today", []], ["Yesterday", []],
                  ["Previous 7 days", []], ["Older", []]];
  [...chats].sort((a, b) => b.updated - a.updated).forEach(c => {
    const age = now.getTime() - parseTime(c.updated);
    const idx = age < 0 || age < 864e5 ? 0 : age < 2 * 864e5 ? 1
      : age < 8 * 864e5 ? 2 : 3;
    groups[idx][1].push(c);
  });
  groups.forEach(([label, list]) => {
    if (!list.length) return;
    const group = el("div", "project-group");
    group.appendChild(el("h3", "", label));
    const rows = el("div", "list-rows");
    list.forEach(c => {
      const row = el("div", "list-row");
      row.appendChild(el("span", "lr-kind", "chat"));
      const open = el("button", "lr-main", c.title || "New chat");
      open.type = "button";
      open.style.textAlign = "left";
      open.title = "Open chat: " + (c.title || "New chat");
      open.setAttribute("aria-label", "Open project chat: " + (c.title || "New chat"));
      open.addEventListener("click", () => openChat(c.id));
      row.appendChild(open);
      row.appendChild(el("small", "", fmtDate(c.updated)));
      const del = el("button", "chat-del", "×");
      del.type = "button";
      del.title = "Delete this chat";
      del.setAttribute("aria-label", "Delete chat: " + (c.title || "New chat"));
      del.addEventListener("click", () => deleteChat(c.id));
      row.appendChild(del);
      rows.appendChild(row);
    });
    group.appendChild(rows);
    box.appendChild(group);
  });
  $("projects-empty").hidden = chats.length > 0;
}

/* ---------- memory ---------- */
let memoryItems = [];
async function loadMemory() {
  if (!currentUser) { memoryItems = []; renderMemory(); return; }
  try {
    const data = await apiFetch("/api/memory");
    memoryItems = pickList(data, ["memory", "memories", "items"]);
  } catch (e) { memoryItems = []; }
  renderMemory();
}
function renderMemory() {
  const box = $("memory-list");
  if (!box) return;
  $("memory-note").textContent = currentUser
    ? "Facts Knov-1B remembers about you in answers."
    : "Sign in to save facts Knov-1B should remember about you.";
  box.replaceChildren();
  if (!memoryItems.length)
    box.appendChild(el("p", "helper", currentUser
      ? "Nothing remembered yet — add a fact below."
      : "Sign in, then add facts to remember."));
  memoryItems.forEach(m => {
    const text = typeof m === "string" ? m
      : (m.content || m.text || m.fact || "");
    const row = el("div", "list-row");
    row.appendChild(el("span", "lr-main", text));
    const del = el("button", "chat-del", "×");
    del.type = "button";
    del.title = "Forget this";
    del.setAttribute("aria-label", "Delete memory: " + text);
    del.addEventListener("click", async () => {
      if (!confirm("Forget this memory?")) return;
      if (m && m.id !== undefined) {
        try {
          await apiFetch("/api/memory/" + encodeURIComponent(m.id),
            { method: "DELETE" });
        } catch (e) { uploadStatus(e.message, false); return; }
      }
      memoryItems = memoryItems.filter(x => x !== m);
      renderMemory();
    });
    row.appendChild(del);
    box.appendChild(row);
  });
}
async function addMemory() {
  const input = $("memory-input");
  const text = input.value.trim();
  if (!currentUser) { openAuth("signup"); return; }
  if (!text) { uploadStatus("Type a fact to remember first.", false); return; }
  try {
    await apiFetch("/api/memory", { method: "POST",
      body: JSON.stringify({ content: text, text: text }) });
    input.value = "";
    await loadMemory();
    uploadStatus("Saved to memory.", true);
  } catch (e) {
    uploadStatus(e.message || "Could not save that memory.", false);
  }
}
$("memory-add-btn").addEventListener("click", addMemory);
$("memory-input").addEventListener("keydown", e => {
  if (e.key === "Enter") { e.preventDefault(); addMemory(); }
});

/* ---------- settings sync ---------- */
function syncSettingsSourceOptions() {
  const sel = $("settings-source");
  if (!sel) return;
  const keep = $("source").value;
  sel.replaceChildren();
  const all = el("option", "", "Auto — everything"); all.value = "";
  sel.appendChild(all);
  if (uploads.length || serverDocuments.length) {
    const mine = el("option", "", "My documents only");
    mine.value = "__uploads__";
    sel.appendChild(mine);
    uploads.forEach(d => {
      const o = el("option", "", d.title || d.source);
      o.value = d.source;
      sel.appendChild(o);
    });
  }
  sel.value = [...sel.options].some(o => o.value === keep) ? keep : "";
}
$("settings-source").addEventListener("change", e => {
  $("source").value = e.target.value;
});
$("source").addEventListener("change", syncSettingsSourceOptions);
$("settings-images").addEventListener("change", e => {
  if ($("images").disabled) { e.target.checked = false; return; }
  $("images").checked = e.target.checked;
  syncImagesState();
});
$("settings-lang-en").addEventListener("click", () => { lang = "en"; applyLang(); });
$("settings-lang-de").addEventListener("click", () => { lang = "de"; applyLang(); });
$("settings-clear-chats").addEventListener("click", () => clearAllChats());
$("settings-clear-uploads").addEventListener("click", () => {
  $("clear-docs").click();
  setTimeout(() => { renderDocumentsView(); refreshStats(); }, 400);
});

/* ---------- server chats ---------- */
function normalizeServerChat(c) {
  const messages = pickList(c, ["messages", "turns"]);
  return {
    id: "srv-" + c.id, serverId: c.id,
    title: c.title || "New chat",
    updated: parseTime(c.updated_at || c.created_at || c.updated),
    turns: messages.map(normalizeMessage),
    loaded: messages.length > 0
  };
}
function normalizeMessage(m) {
  return {
    role: (m.role || m.sender || "assistant") === "user" ? "user" : "assistant",
    content: m.content || m.text || m.message || "",
    generated_images: m.generated_images || [],
    images: m.images || []
  };
}
async function loadServerChats() {
  const data = await apiFetch("/api/chats");
  chats = pickList(data, ["chats", "items"]).map(normalizeServerChat)
    .sort((a, b) => b.updated - a.updated);
  activeChatId = chats.length ? chats[0].id : null;
  renderChatList();
  if (chats.length && !chats[0].loaded)
    await loadServerChatMessages(chats[0]);
  renderTurns();
}
async function loadServerChatMessages(chatRecord) {
  try {
    const data = await apiFetch("/api/chats/" +
      encodeURIComponent(chatRecord.serverId));
    const messages = pickList(data, ["messages", "turns"]);
    const nested = data.chat ? pickList(data.chat, ["messages", "turns"]) : [];
    chatRecord.turns = (messages.length ? messages : nested)
      .map(normalizeMessage);
    if (data.chat && data.chat.title) chatRecord.title = data.chat.title;
    if (data.title) chatRecord.title = data.title;
    chatRecord.loaded = true;
    renderChatList();
  } catch (e) { /* keep placeholder turns */ }
}
async function ensureServerChat(chatRecord, question) {
  try {
    const data = await apiFetch("/api/chats", { method: "POST",
      body: JSON.stringify({ title: question.slice(0, 80) }) });
    const created = data.chat || data;
    if (created && created.id !== undefined) {
      chatRecord.serverId = created.id;
      chatRecord.loaded = true;
    }
  } catch (e) {
    uploadStatus("Could not create a saved chat (" + e.message +
      "); answering without saving.", false);
  }
}
async function clearAllChats() {
  if (!confirm("Delete all chats? This cannot be undone.")) return;
  let failed = 0;
  if (currentUser) {
    const ids = chats.filter(c => c.serverId).map(c => c.serverId);
    const results = await Promise.allSettled(ids.map(id =>
      apiFetch("/api/chats/" + encodeURIComponent(id), { method: "DELETE" })));
    failed = results.filter(r => r.status === "rejected").length;
  }
  chats = [];
  activeChatId = null;
  try {
    localStorage.removeItem("knov_chats");
    localStorage.removeItem("knov_active_chat");
  } catch (e) {}
  saveChats();
  renderChatList();
  renderTurns();
  refreshStats();
  uploadStatus(failed
    ? "Chats cleared here, but " + failed + " server chat(s) could not be deleted."
    : "All chats cleared.", !failed);
}

/* ---------- auth ---------- */
let authMode = "login";
let authReturnFocus = null;
function openAuth(mode) {
  authReturnFocus = document.activeElement;
  setAuthMode(mode || "login");
  $("auth-error").textContent = "";
  $("auth-modal").hidden = false;
  (mode === "signup" ? $("auth-name") : $("auth-email")).focus();
}
function closeAuth() {
  $("auth-modal").hidden = true;
  $("auth-password").value = "";
  if (authReturnFocus && authReturnFocus.focus) authReturnFocus.focus();
}
function setAuthMode(mode) {
  authMode = mode;
  const signup = mode === "signup";
  $("auth-tab-login").setAttribute("aria-pressed", String(!signup));
  $("auth-tab-signup").setAttribute("aria-pressed", String(signup));
  $("auth-name-row").hidden = !signup;
  $("auth-title").textContent = signup ? "Create your account" : "Welcome back";
  $("auth-submit").textContent = signup ? "Sign up" : "Log in";
  $("auth-password").autocomplete = signup ? "new-password" : "current-password";
}
$("auth-tab-login").addEventListener("click", () => setAuthMode("login"));
$("auth-tab-signup").addEventListener("click", () => setAuthMode("signup"));
$("auth-close").addEventListener("click", closeAuth);
$("auth-modal").addEventListener("keydown", e => {
  if (e.key !== "Tab") return;
  const focusables = [...$("auth-modal").querySelectorAll(
    "button:not([disabled]), input:not([hidden])")]
    .filter(n => n.offsetParent !== null);
  if (!focusables.length) return;
  const first = focusables[0], last = focusables[focusables.length - 1];
  if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});
$("auth-modal").addEventListener("click", e => {
  if (e.target === $("auth-modal")) closeAuth();
});
function renderProfile() {
  const name = currentUser
    ? (currentUser.name || currentUser.email || "Account") : "Guest";
  $("profile-name").textContent = name;
  $("profile-sub").textContent = currentUser
    ? (currentUser.email || "Signed in") : "Chats saved in this browser";
  $("profile-avatar").textContent = name.trim().charAt(0).toUpperCase() || "G";
  const btn = $("profile-auth-btn");
  btn.textContent = currentUser ? "Log out" : "Sign in";
  btn.title = currentUser ? "Log out" : "Sign in to sync chats, documents and memory";
  btn.setAttribute("aria-label", currentUser ? "Log out" : "Sign in");
  $("account-info").textContent = currentUser
    ? "Signed in as " + name + (currentUser.email
        ? " (" + currentUser.email + ")" : "") +
      ". Chats, documents and memory sync to your account."
    : "You are browsing as a guest. Chats stay in this browser.";
  $("account-auth-btn").textContent = currentUser ? "Log out" : "Sign in";
  $("chats-helper").textContent = currentUser
    ? "Saved to your account. Click a chat to reopen it, × to delete it."
    : "Saved in this browser only. Click a chat to reopen it, × to delete it.";
  const hero = $("hero-title");
  if (hero) hero.textContent = currentUser && currentUser.name
    ? "Welcome, " + currentUser.name.split(" ")[0]
    : "Welcome to Knov AI";
  applyHealthFeatures();
}
async function reloadAccountData() {
  renderProfile();
  await Promise.allSettled([
    loadServerChats(), refreshDocuments(), loadMemory(), refreshStats(),
    refreshSources()
  ]);
  renderChatList(); renderTurns(); renderDocumentsView();
  renderMemory(); updateStatsUI(); renderRecent();
}
async function logout() {
  try { await apiFetch("/api/auth/logout", { method: "POST", body: "{}" }); }
  catch (e) {}
  currentUser = null;
  serverDocuments = []; serverStats = null; memoryItems = [];
  try { chats = JSON.parse(localStorage.getItem("knov_chats") || "[]"); }
  catch (e) { chats = []; }
  if (!Array.isArray(chats)) chats = [];
  activeChatId = chats.length ? chats[0].id : null;
  renderProfile(); renderChatList(); renderTurns();
  renderDocumentsView(); renderMemory(); updateStatsUI(); renderRecent();
  refreshStats();
  uploadStatus("Logged out. Guest chats in this browser are back.", true);
}
$("profile-auth-btn").addEventListener("click", () =>
  currentUser ? logout() : openAuth("login"));
$("account-auth-btn").addEventListener("click", () =>
  currentUser ? logout() : openAuth("login"));
$("auth-form").addEventListener("submit", async e => {
  e.preventDefault();
  const email = $("auth-email").value.trim();
  const password = $("auth-password").value;
  const name = $("auth-name").value.trim();
  const err = $("auth-error");
  err.textContent = "";
  if (!email || !password) {
    err.textContent = "Enter your email and password.";
    return;
  }
  if (authMode === "signup" && password.length < 6) {
    err.textContent = "Password must be at least 6 characters.";
    return;
  }
  $("auth-submit").disabled = true;
  try {
    const payload = { email: email, password: password };
    if (authMode === "signup" && name) payload.name = name;
    const data = await apiFetch(
      authMode === "signup" ? "/api/auth/signup" : "/api/auth/login", {
      method: "POST", body: JSON.stringify(payload)
    });
    currentUser = data.user || data;
    $("auth-password").value = "";
    closeAuth();
    await reloadAccountData();
    uploadStatus("Signed in as " +
      (currentUser.email || currentUser.name || "your account") + ".", true);
    showView("home");
  } catch (ex) {
    err.textContent = ex.message || "Sign in failed. Please try again.";
  } finally {
    $("auth-submit").disabled = false;
  }
});
async function initAuth() {
  try {
    const data = await apiFetch("/api/auth/me");
    if (data && data.user) {
      currentUser = data.user;
      await reloadAccountData();
      return;
    }
  } catch (e) { /* guest mode */ }
  currentUser = null;
  renderProfile();
  refreshStats();
}

/* ---------- top search (Ctrl+K) ---------- */
function searchItems(query) {
  const ql = query.toLowerCase();
  const items = [];
  chats.forEach(c => {
    if ((c.title || "").toLowerCase().includes(ql))
      items.push({ kind: "chat", label: c.title || "New chat",
                   action: () => openChat(c.id) });
  });
  (currentUser ? serverDocuments : uploads).forEach(d => {
    if (docName(d).toLowerCase().includes(ql))
      items.push({ kind: "document", label: docName(d),
                   action: () => showView("documents") });
  });
  return items.slice(0, 10);
}
function renderSearchResults() {
  const input = $("global-search");
  const box = $("search-results");
  const query = input.value.trim();
  box.replaceChildren();
  if (!query) { box.hidden = true; return; }
  const items = searchItems(query);
  if (!items.length) {
    box.appendChild(el("div", "sr-empty",
      "No chats or documents match “" + query + "”."));
  }
  items.forEach(item => {
    const btn = el("button");
    btn.type = "button";
    btn.setAttribute("role", "option");
    btn.appendChild(el("span", "sr-kind", item.kind));
    btn.appendChild(el("span", "", item.label));
    btn.addEventListener("click", () => {
      box.hidden = true;
      input.value = "";
      item.action();
    });
    box.appendChild(btn);
  });
  box.hidden = false;
  return items;
}
$("global-search").addEventListener("input", renderSearchResults);
$("global-search").addEventListener("focus", renderSearchResults);
$("global-search").addEventListener("keydown", e => {
  if (e.key === "Enter") {
    e.preventDefault();
    const items = searchItems($("global-search").value.trim());
    if (items.length) {
      $("search-results").hidden = true;
      $("global-search").value = "";
      items[0].action();
    }
  }
});
document.addEventListener("click", e => {
  if (!e.target.closest(".top-search")) $("search-results").hidden = true;
});
document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    $("global-search").focus();
    $("global-search").select();
  }
  if (e.key === "Escape") {
    closeAuth();
    $("search-results").hidden = true;
  }
});


/* ---------- v7 tools ---------- */
function citationGraph(citations, det) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  const h = Math.max(70, citations.length * 34 + 20);
  svg.setAttribute("viewBox", "0 0 520 " + h);
  svg.setAttribute("width", "100%");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Citation graph");
  function node(x, y, label, fill) {
    const g = document.createElementNS(NS, "g");
    g.setAttribute("class", "cite-node");
    const c = document.createElementNS(NS, "circle");
    c.setAttribute("cx", x); c.setAttribute("cy", y);
    c.setAttribute("r", 9); c.setAttribute("fill", fill);
    const t = document.createElementNS(NS, "text");
    t.setAttribute("x", x + 14); t.setAttribute("y", y + 4);
    t.setAttribute("fill", "currentColor");
    t.setAttribute("font-size", "11");
    t.textContent = label.slice(0, 52);
    g.appendChild(c); g.appendChild(t);
    return g;
  }
  svg.appendChild(node(30, h / 2, "Answer", "#8b5cf6"));
  citations.forEach((c, i) => {
    const y = 24 + i * 34;
    const line = document.createElementNS(NS, "line");
    line.setAttribute("x1", 39); line.setAttribute("y1", h / 2);
    line.setAttribute("x2", 191); line.setAttribute("y2", y);
    line.setAttribute("stroke", "currentColor");
    line.setAttribute("stroke-opacity", ".35");
    svg.appendChild(line);
    const g = node(200, y,
      "[" + c.number + "] " + (c.title || c.source || "Source checked") +
      (c.heading ? " — " + c.heading : ""), "#2ea043");
    g.addEventListener("click", () => {
      det.open = true;
      det.querySelectorAll(".src").forEach((row, j) => {
        row.style.fontWeight = j === i ? "700" : "";
      });
      det.scrollIntoView({ behavior: reducedMotion() ? "auto" : "sm" + "ooth", block: "nearest" });
    });
    svg.appendChild(g);
  });
  return svg;
}
async function toolPost(path, payload, outId, render, btn) {
  const out = $(outId);
  const vals = Object.values(payload || {}).filter(v => typeof v === "string");
  if (vals.length && vals.every(v => !v.trim())) {
    out.textContent = "Paste some text first, then run this tool.";
    toast("Paste some text first.", false);
    return;
  }
  if (btn) btn.disabled = true;
  out.textContent = "Working…";
  try {
    const data = await apiFetch(path, {
      method: "POST", body: JSON.stringify(payload) });
    render(data, out);
  } catch (e) { out.textContent = "Error: " + (e.message || "request failed"); }
  finally { if (btn) btn.disabled = false; }
}
function lines(title, items) {
  return items && items.length
    ? "\n" + title + ":\n" + items.map(x => "• " + x).join("\n") : "";
}
$("xray-btn").addEventListener("click", () =>
  toolPost("/api/xray", { text: $("xray-text").value }, "xray-out",
    (data, out) => {
      const x = data.xray;
      out.textContent = "Summary:\n" + x.summary.join("\n") +
        lines("Dates", x.dates) + lines("Entities", x.entities) +
        lines("Amounts", x.amounts) + lines("Risks", x.risks) +
        lines("Missing", x.missing) +
        lines("You can ask", x.answerable_questions);
    }));
$("cv-match-btn").addEventListener("click", () =>
  toolPost("/api/cv-match",
    { cv_text: $("cv-text").value, job_text: $("job-text").value },
    "cv-match-out", (data, out) => {
      const m = data.match;
      out.textContent = "Match: " + m.match_pct + "%" +
        lines("Present skills", m.present_skills) +
        lines("Missing skills", m.missing_skills) +
        lines("Bullet rewrites",
          m.bullet_rewrites.map(r => r.rewrite)) +
        lines("Interview prep", m.interview_prep);
    }));
let examState = { cards: [], quiz: [], index: 0, score: 0, answered: 0 };
function renderExam() {
  const out = $("exam-out");
  out.replaceChildren();
  const card = examState.cards[examState.index];
  if (card) {
    const box = el("div", "flashcard", card.front);
    box.title = "Click to flip";
    box.setAttribute("role", "button");
    box.setAttribute("aria-label", "Flashcard, click to flip");
    let flipped = false;
    box.addEventListener("click", () => {
      flipped = !flipped;
      box.textContent = flipped ? card.back : card.front;
    });
    out.appendChild(box);
    const nav = el("div", "row");
    [["Prev", -1], ["Know it", 1], ["Next", 1]].forEach(([label, d]) => {
      const b = el("button", "btn ghost small", label);
      b.type = "button";
      b.addEventListener("click", () => {
        if (label.startsWith("Know")) {
          const key = "knov_srs";
          let srs = {};
          try { srs = JSON.parse(localStorage.getItem(key) || "{}"); } catch (e) {}
          const id = card.back.toLowerCase();
          const prev = srs[id] || { interval: 1, ease: 2.5 };
          prev.interval = Math.round(prev.interval * prev.ease);
          prev.due = Date.now() + prev.interval * 86400000;
          srs[id] = prev;
          localStorage.setItem(key, JSON.stringify(srs));
        }
        examState.index = Math.max(0, Math.min(
          examState.cards.length - 1, examState.index + d));
        renderExam();
      });
      nav.appendChild(b);
    });
    nav.appendChild(el("span", "helper",
      "Card " + (examState.index + 1) + "/" + examState.cards.length));
    out.appendChild(nav);
  }
  examState.quiz.forEach((qz, qi) => {
    const block = el("div");
    block.appendChild(el("p", "", (qi + 1) + ". " + qz.question));
    qz.options.forEach(opt => {
      const b = el("button", "chip", opt);
      b.type = "button";
      b.addEventListener("click", () => {
        examState.answered += 1;
        if (opt === qz.answer) examState.score += 1;
        b.textContent = opt + (opt === qz.answer ? " (correct)" : " (incorrect)");
        b.disabled = true;
        const score = $("exam-score");
        if (score) score.textContent = "Quiz score: " +
          examState.score + "/" + examState.answered +
          " answered of " + examState.quiz.length;
      });
      block.appendChild(b);
    });
    out.appendChild(block);
  });
  const score = el("p", "helper", "Quiz score: 0/0");
  score.id = "exam-score";
  out.appendChild(score);
}
$("exam-btn").addEventListener("click", () =>
  toolPost("/api/exam", { text: $("exam-text").value }, "exam-out",
    data => {
      examState = { cards: data.exam.flashcards, quiz: data.exam.quiz,
                    index: 0, score: 0, answered: 0 };
      renderExam();
    }));
$("poster-btn").addEventListener("click", () =>
  toolPost("/api/poster", { topic: $("poster-topic").value },
    "poster-out", (data, out) => {
      const p = data.poster;
      out.replaceChildren();
      out.appendChild(el("div", "", p.headline));
      out.appendChild(el("div", "", p.subheadline));
      p.bullets.forEach(b => out.appendChild(el("div", "", "• " + b)));
      out.appendChild(el("div", "helper", p.pipeline.join(" → ")));
      if (p.image && p.image.url) {
        const img = document.createElement("img");
        img.src = p.image.url;
        img.alt = "VisionMind-1B poster image for " + p.headline;
        img.style.maxWidth = "100%";
        out.appendChild(img);
        const dl = el("a", "dl", "Download poster image");
        dl.href = p.image.url;
        dl.download = "visionmind-poster.png";
        out.appendChild(dl);
      } else {
        out.appendChild(el("div", "helper",
          "Image not generated (" + (p.image_error || "unavailable") +
          ") — copy is ready above."));
      }
    }));
$("team-btn").addEventListener("click", () => {
  const task = $("team-task").value.trim();
  if (!task) { $("team-out").textContent = "Enter a task first."; return; }
  teamMode = true; compareMode = false; syncTeamCompareChips();
  askTeamOrCompare(task).finally(() => {
    teamMode = false; syncTeamCompareChips(); });
});
$("compare-btn").addEventListener("click", () => {
  const question = $("compare-q").value.trim();
  if (!question) { $("compare-out").textContent = "Enter a question first."; return; }
  compareMode = true; teamMode = false; syncTeamCompareChips();
  askTeamOrCompare(question).finally(() => {
    compareMode = false; syncTeamCompareChips(); });
});
$("timeline-btn").addEventListener("click", async () => {
  const out = $("timeline-out");
  out.textContent = "Loading…";
  try {
    const data = await apiFetch("/api/timeline");
    out.textContent = data.events.length
      ? data.events.map(e => (e.created_at || "").slice(0, 10) +
          " · " + e.kind + " · " + e.title).join("\n")
      : (data.note || "No events yet.");
  } catch (e) { out.textContent = "Error: " + e.message; }
});

/* ---------- v15.2: 100+ backend tools ----------
   Composer-first prompt routing, + capability menu, mode pill,
   category icon rail, command-palette search and grouped rows.
   Catalog/results are rendered with textContent only. */
const backendToolsState = {
  loaded: false, loading: false, tools: [], categories: {},
  category: "All", query: "", selected: null, files: [],
  lastResult: null, lastDownloadUrl: null
};
const TOOL_CATEGORY_ICONS = {
  "All": "grid",
  "PDF & Documents": "book",
  "Image": "image",
  "Text": "edit",
  "Data": "database",
  "Code & Developer": "code",
  "Web": "globe",
  "Productivity & Finance": "chart"
};
function toolsStatus(text, isError) {
  const node = $("tools-status");
  if (!node) return;
  node.textContent = text || "";
  node.className = "tools-status" + (isError ? " err" : "");
}
function toolById(id) {
  return backendToolsState.tools.find(t => t.id === id) || null;
}
function renderToolsRail() {
  const rail = $("tools-rail");
  if (!rail) return;
  rail.replaceChildren();
  const entries = [["All", backendToolsState.tools.length]]
    .concat(Object.entries(backendToolsState.categories));
  entries.forEach(([name, count]) => {
    const btn = el("button", name === backendToolsState.category ? "active" : "");
    btn.type = "button";
    btn.setAttribute("aria-pressed",
      String(name === backendToolsState.category));
    btn.appendChild(iconEl(TOOL_CATEGORY_ICONS[name] || "tool"));
    btn.appendChild(el("span", "", name));
    btn.appendChild(el("small", "", String(count)));
    btn.addEventListener("click", () => {
      backendToolsState.category = name;
      renderToolsRail();
      renderToolsCatalog();
    });
    rail.appendChild(btn);
  });
}
function filteredBackendTools() {
  const query = backendToolsState.query.trim().toLowerCase();
  return backendToolsState.tools.filter(tool => {
    if (backendToolsState.category !== "All" &&
        tool.category !== backendToolsState.category) return false;
    if (!query) return true;
    const haystack = [tool.name, tool.category, tool.description,
      tool.id, (tool.keywords || []).join(" "),
      tool.params_hint || ""].join(" ").toLowerCase();
    return query.split(/\s+/).every(word => haystack.includes(word));
  });
}
function renderToolsCatalog() {
  const catalog = $("tools-catalog");
  if (!catalog) return;
  catalog.replaceChildren();
  const tools = filteredBackendTools();
  if (!tools.length) {
    catalog.appendChild(el("div", "tools-empty",
      backendToolsState.loaded
        ? "No tools match that search. Try PDF, image, CSV, QR or EMI."
        : "Loading backend tools…"));
    return;
  }
  const groups = new Map();
  tools.forEach(tool => {
    if (!groups.has(tool.category)) groups.set(tool.category, []);
    groups.get(tool.category).push(tool);
  });
  groups.forEach((items, category) => {
    const group = el("section", "tools-group");
    group.appendChild(el("h3", "", category + " · " + items.length));
    const rows = el("div", "tools-rows");
    items.forEach(tool => {
      const row = el("button", "tool-row" +
        (backendToolsState.selected &&
         backendToolsState.selected.id === tool.id ? " active" : ""));
      row.type = "button";
      row.setAttribute("aria-label", "Select " + tool.name);
      const ico = el("span", "tool-ico");
      ico.appendChild(iconEl(tool.icon || TOOL_CATEGORY_ICONS[category] || "tool"));
      row.appendChild(ico);
      const main = el("span", "tool-row-main");
      main.appendChild(el("strong", "", tool.name));
      main.appendChild(el("small", "", tool.description));
      row.appendChild(main);
      row.appendChild(el("span", "tool-row-meta",
        tool.available === false
          ? "Needs " + (tool.dependency || "dependency")
          : (tool.requires && tool.requires.length
              ? "Needs " + tool.requires.join(" + ")
              : "Ready")));
      const chev = el("span", "chev");
      chev.appendChild(iconEl("chev"));
      row.appendChild(chev);
      row.addEventListener("click", () => selectBackendTool(tool, true));
      rows.appendChild(row);
    });
    group.appendChild(rows);
    catalog.appendChild(group);
  });
}
function selectBackendTool(tool, focusWorkspace) {
  backendToolsState.selected = tool || null;
  $("tools-mode-label").textContent = tool ? tool.name : "Auto tool";
  $("tools-selected-name").textContent = tool ? tool.name : "Auto tool";
  $("tools-selected-desc").textContent = tool
    ? tool.description + (tool.available === false
        ? " This server is missing the " + (tool.dependency || "required") +
          " dependency, so it will report that honestly instead of faking a result."
        : "")
    : "Write a prompt above, or select a tool from the list. " +
      "Files and text stay in memory for this request only.";
  $("tools-params-hint").textContent = tool && tool.params_hint
    ? "Hint: " + tool.params_hint : "";
  $("tools-run-btn").textContent = tool
    ? "Run " + tool.name : "Run selected tool";
  renderToolsCatalog();
  if (focusWorkspace && window.innerWidth <= 1080) {
    $("tools-workspace").scrollIntoView({
      behavior: reducedMotion() ? "auto" : "sm" + "ooth", block: "start" });
  }
}
function renderToolsCapMenu() {
  const menu = $("tools-cap-menu");
  if (!menu) return;
  menu.replaceChildren();
  function item(icon, title, sub, action) {
    const btn = el("button", "tools-cap-item");
    btn.type = "button";
    btn.setAttribute("role", "menuitem");
    btn.appendChild(iconEl(icon));
    const main = el("span", "");
    main.appendChild(el("strong", "", title));
    main.appendChild(el("small", "", sub));
    btn.appendChild(main);
    btn.addEventListener("click", () => {
      closeToolsCapMenu();
      action();
    });
    menu.appendChild(btn);
  }
  item("upload", "Add files", "PDFs, images, CSV, DOCX, ZIP and more",
    () => $("tools-file-input").click());
  item("edit", "Paste text or data", "Use the text fields in the workspace",
    () => $("tools-text").focus());
  item("search", "Search all tools", "Command-palette search across the catalog",
    () => $("tools-search").focus());
  item("sparkle", "Auto tool", "Let the prompt choose the backend tool",
    () => { selectBackendTool(null, false); $("tools-prompt").focus(); });
  menu.appendChild(el("div", "tools-cap-label", "Categories"));
  Object.keys(backendToolsState.categories).forEach(category => {
    item(TOOL_CATEGORY_ICONS[category] || "tool", category,
      backendToolsState.categories[category] + " backend tools",
      () => {
        backendToolsState.category = category;
        renderToolsRail();
        renderToolsCatalog();
        $("tools-search").focus();
      });
  });
}
function closeToolsCapMenu() {
  const menu = $("tools-cap-menu"), btn = $("tools-plus-btn");
  if (menu) menu.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}
async function loadBackendTools() {
  if (backendToolsState.loaded || backendToolsState.loading) return;
  backendToolsState.loading = true;
  try {
    const data = await apiFetch("/api/tools");
    backendToolsState.tools = Array.isArray(data.tools) ? data.tools : [];
    backendToolsState.categories = data.categories || {};
    backendToolsState.loaded = true;
    const count = data.count || backendToolsState.tools.length;
    $("tools-count-line").textContent =
      count + " real backend tools. Describe what you want in your own " +
      "words — Knov selects the right tool — or browse below.";
    toolsStatus("");
    renderToolsRail();
    renderToolsCatalog();
    renderToolsCapMenu();
  } catch (e) {
    toolsStatus("Could not load the tool catalog: " +
      (e.message || "request failed"), true);
    const catalog = $("tools-catalog");
    if (catalog) {
      catalog.replaceChildren(el("div", "tools-empty",
        "Tool catalog unavailable right now. Please reload and try again."));
    }
  } finally {
    backendToolsState.loading = false;
  }
}
function renderAttachedToolFiles() {
  const box = $("tools-attached");
  if (!box) return;
  box.replaceChildren();
  backendToolsState.files.forEach((file, index) => {
    const chip = el("span", "tools-file-chip");
    chip.appendChild(iconEl("paperclip"));
    chip.appendChild(el("span", "",
      file.name + " · " + Math.max(1, Math.round(file.size / 1024)) + " KB"));
    const remove = el("button", "");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove " + file.name);
    remove.appendChild(iconEl("x"));
    remove.addEventListener("click", () => {
      backendToolsState.files.splice(index, 1);
      renderAttachedToolFiles();
    });
    chip.appendChild(remove);
    box.appendChild(chip);
  });
}
function addToolFiles(fileList) {
  const incoming = Array.from(fileList || []);
  if (!incoming.length) return;
  const combined = backendToolsState.files.concat(incoming);
  if (combined.length > 10) {
    toolsStatus("Choose at most 10 files.", true);
    return;
  }
  const tooBig = combined.find(f => f.size > 10 * 1024 * 1024);
  if (tooBig) {
    toolsStatus(tooBig.name + " is larger than 10 MB.", true);
    return;
  }
  const total = combined.reduce((sum, f) => sum + f.size, 0);
  if (total > 20 * 1024 * 1024) {
    toolsStatus("Files total more than 20 MB. Remove some files first.", true);
    return;
  }
  backendToolsState.files = combined;
  toolsStatus("");
  renderAttachedToolFiles();
}
function fileToToolPayload(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read " + file.name));
    reader.onload = () => {
      const value = String(reader.result || "");
      resolve({
        filename: file.name,
        mime: file.type || "application/octet-stream",
        content_base64: value.includes(",") ? value.split(",", 2)[1] : value
      });
    };
    reader.readAsDataURL(file);
  });
}
function parseToolParams(extra) {
  const raw = $("tools-params").value.trim();
  let params = {};
  if (raw) {
    try { params = JSON.parse(raw); }
    catch (e) { throw new Error("Options must be valid JSON, for example {\"pages\":\"1-3\"}."); }
    if (!params || typeof params !== "object" || Array.isArray(params))
      throw new Error("Options JSON must be an object.");
  }
  return Object.assign({}, extra || {}, params);
}
function base64Download(file) {
  const binary = atob(file.content_base64 || "");
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const blob = new Blob([bytes],
    { type: file.mime || "application/octet-stream" });
  if (backendToolsState.lastDownloadUrl)
    URL.revokeObjectURL(backendToolsState.lastDownloadUrl);
  backendToolsState.lastDownloadUrl = URL.createObjectURL(blob);
  return backendToolsState.lastDownloadUrl;
}
function renderToolResult(result, route) {
  const box = $("tools-result");
  if (!box) return;
  backendToolsState.lastResult = result;
  box.replaceChildren();
  box.hidden = false;
  const tool = result.tool || {};
  const head = el("div", "tools-result-head");
  head.appendChild(el("h3", "", tool.name || "Tool result"));
  const actions = el("div", "tools-quiet-actions");
  const copy = el("button", "");
  copy.type = "button";
  setIconLabel(copy, "copy", "Copy");
  copy.addEventListener("click", async () => {
    const ok = await copyText(result.text ||
      JSON.stringify(result.data || {}, null, 2));
    toast(ok ? "Result copied." : "Copy failed.", ok);
  });
  actions.appendChild(copy);
  const clear = el("button", "");
  clear.type = "button";
  setIconLabel(clear, "x", "Clear");
  clear.addEventListener("click", () => { box.hidden = true; });
  actions.appendChild(clear);
  head.appendChild(actions);
  box.appendChild(head);
  const meta = [];
  if (route && route.reason) meta.push(route.reason);
  if (result.method) meta.push(result.method);
  if (result.warnings && result.warnings.length)
    meta.push("Warnings: " + result.warnings.join("; "));
  if (meta.length) box.appendChild(el("p", "tools-result-meta", meta.join(" · ")));
  if (result.text) box.appendChild(el("p", "tools-result-text", result.text));
  if (result.data !== null && result.data !== undefined) {
    const code = el("div", "tools-code");
    const codeHead = el("div", "tools-code-head");
    codeHead.appendChild(el("span", "", "Structured result"));
    const copyData = el("button", "");
    copyData.type = "button";
    setIconLabel(copyData, "copy", "Copy");
    copyData.addEventListener("click", async () => {
      const ok = await copyText(JSON.stringify(result.data, null, 2));
      toast(ok ? "Data copied." : "Copy failed.", ok);
    });
    const wrap = el("button", "");
    wrap.type = "button";
    wrap.textContent = "Wrap";
    wrap.setAttribute("aria-pressed", "false");
    wrap.addEventListener("click", () => {
      code.classList.toggle("wrap");
      wrap.setAttribute("aria-pressed",
        String(code.classList.contains("wrap")));
    });
    codeHead.appendChild(copyData);
    codeHead.appendChild(wrap);
    code.appendChild(codeHead);
    code.appendChild(el("pre", "", JSON.stringify(result.data, null, 2)));
    box.appendChild(code);
  }
  if (result.file && result.file.content_base64) {
    const link = el("a", "tools-download");
    link.href = base64Download(result.file);
    link.download = result.file.filename || "knov-tool-output";
    link.appendChild(iconEl("download"));
    link.appendChild(document.createTextNode(
      "Download " + link.download + " (" +
      Math.max(1, Math.round((result.file.size || 0) / 1024)) + " KB)"));
    box.appendChild(link);
  }
  box.scrollIntoView({
    behavior: reducedMotion() ? "auto" : "sm" + "ooth", block: "start" });
}
async function runBackendTool(usePromptRouting) {
  const prompt = $("tools-prompt").value.trim();
  let selected = backendToolsState.selected;
  let route = null;
  const buttons = [$("tools-run-btn"), $("tools-route-run-btn")];
  buttons.forEach(b => { if (b) b.disabled = true; });
  toolsStatus("Working…");
  try {
    await loadBackendTools();
    if (usePromptRouting || !selected) {
      if (!prompt) throw new Error(
        "Describe what you want to do, or select a tool below.");
      const routed = await apiFetch("/api/tools/route", {
        method: "POST",
        body: JSON.stringify({
          prompt: prompt,
          filenames: backendToolsState.files.map(f => f.name)
        })
      });
      route = routed.route || routed.tool;
      if (!route) throw new Error(
        "I could not match that prompt to a backend tool. " +
        "Try “merge PDF”, “resize image”, “convert CSV to JSON” or search below.");
      selected = toolById(route.tool_id) || {
        id: route.tool_id, name: route.tool_name || route.tool_id };
      selectBackendTool(toolById(route.tool_id), false);
      toolsStatus("Selected " + selected.name + " from your prompt.");
    }
    const files = [];
    for (const file of backendToolsState.files)
      files.push(await fileToToolPayload(file));
    let text = $("tools-text").value;
    if (!text && prompt.includes(":"))
      text = prompt.split(":", 2)[1].trim();
    const payload = {
      tool_id: selected.id,
      prompt: prompt,
      text: text,
      secondary_text: $("tools-secondary").value,
      files: files,
      params: parseToolParams(route ? route.params : {})
    };
    const data = await apiFetch("/api/tools/run", {
      method: "POST", body: JSON.stringify(payload) });
    toolsStatus("");
    renderToolResult(data.result || data, route);
  } catch (e) {
    toolsStatus(e.message || "Tool failed.", true);
    toast(e.message || "Tool failed.", false);
  } finally {
    buttons.forEach(b => { if (b) b.disabled = false; });
  }
}
$("tools-plus-btn").addEventListener("click", event => {
  event.stopPropagation();
  const menu = $("tools-cap-menu");
  const open = menu.hidden;
  if (open) renderToolsCapMenu();
  menu.hidden = !open;
  $("tools-plus-btn").setAttribute("aria-expanded", String(open));
});
$("tools-cap-menu").addEventListener("click", event => event.stopPropagation());
document.addEventListener("click", closeToolsCapMenu);
$("tools-mode-pill").addEventListener("click", () => {
  loadBackendTools();
  $("tools-search").focus();
});
$("tools-drop-btn").addEventListener("click", () =>
  $("tools-file-input").click());
$("tools-file-input").addEventListener("change", event => {
  addToolFiles(event.target.files);
  event.target.value = "";
});
$("tools-search").addEventListener("input", event => {
  backendToolsState.query = event.target.value;
  renderToolsCatalog();
});
$("tools-route-run-btn").addEventListener("click", () =>
  runBackendTool(true));
$("tools-run-btn").addEventListener("click", () =>
  runBackendTool(false));
$("tools-prompt").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    runBackendTool(true);
  }
});
document.addEventListener("keydown", event => {
  if ((event.metaKey || event.ctrlKey) && !event.altKey &&
      event.key.toLowerCase() === "k") {
    event.preventDefault();
    showView("tools", { noFocus: true });
    loadBackendTools();
    $("tools-search").focus();
    $("tools-search").select();
  }
  if (event.key === "Escape") closeToolsCapMenu();
});
const toolsComposer = $("tools-composer");
if (toolsComposer) {
  toolsComposer.addEventListener("dragover", event => event.preventDefault());
  toolsComposer.addEventListener("drop", event => {
    event.preventDefault();
    addToolFiles(event.dataTransfer && event.dataTransfer.files);
  });
}

/* privacy + reply language settings */
(function initV7Settings() {
  const priv = $("privacy-mode");
  if (priv) {
    const instantBtn = $("instant-btn");
    if (instantBtn) {
      const syncInstant = () => instantBtn.setAttribute(
        "aria-pressed",
        String(localStorage.getItem("knov_speed") === "instant"));
      syncInstant();
      instantBtn.addEventListener("click", () => {
        const on = localStorage.getItem("knov_speed") === "instant";
        localStorage.setItem("knov_speed", on ? "auto" : "instant");
        syncInstant();
      });
    }
    priv.checked = localStorage.getItem("knov_privacy") === "1";
    priv.addEventListener("change", () => {
      localStorage.setItem("knov_privacy", priv.checked ? "1" : "0");
      uploadStatus(priv.checked
        ? "Offline Privacy Mode on — nothing saved to DB/memory."
        : "Privacy Mode off — normal saving restored.", true);
    });
  }
  const rl = $("reply-language");
  const rlQuick = $("reply-language-quick");
  let savedLang = localStorage.getItem("knov_reply_language");
  if (!savedLang) {
    savedLang = "auto";
    try { localStorage.setItem("knov_reply_language", "auto"); } catch (e) {}
  }
  [rl, rlQuick].forEach(sel => {
    if (!sel) return;
    sel.value = savedLang;
    if (sel.value !== savedLang) sel.value = "auto";
    sel.addEventListener("change", () => {
      localStorage.setItem("knov_reply_language", sel.value);
      [rl, rlQuick].forEach(other => {
        if (other && other !== sel) other.value = sel.value;
      });
      uploadStatus(sel.value === "auto"
        ? "Reply language: Auto — replies in your prompt language, English by default."
        : "Reply language set — replies, voice and suggestions follow it.", true);
    });
  });
  /* voice input via browser SpeechRecognition when available */
  const mic = $("mic-btn");
  const voiceChip = $("chip-voice");
  if (voiceChip && mic) voiceChip.addEventListener("click", () => { showView("chat"); mic.click(); });
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (mic && !SR) {
    mic.disabled = true;
    mic.title = "Voice input not supported in this browser";
  } else if (mic) {
    mic.addEventListener("click", () => {
      const rec = new SR();
      const rlVal = localStorage.getItem("knov_reply_language");
      rec.lang = TTS_LOCALES[rlVal] ||
        (lang === "de" ? "de-DE" : "en-US");
      rec.interimResults = false;
      mic.title = "Listening…";
      rec.onresult = e => {
        q.value = (q.value + " " +
          e.results[0][0].transcript).trim();
        autoGrow(); updateSend(); q.focus();
      };
      rec.onend = () => { mic.title = "Voice input"; };
      rec.onerror = () => { mic.title = "Voice input failed"; };
      rec.start();
    });
  }
})();


/* ---------- v12 studios: wired to existing agents/APIs ---------- */
function studioAsk(agent, text) {
  text = (text || "").trim();
  if (!text) { toast("Write something first.", false); return; }
  if (agent) { selectedAgent = agent; autoSwitch = false; applyAgentMode(); }
  showView("chat");
  ask(text);
}
$("studio-research-btn").addEventListener("click", () => {
  const mode = $("studio-research-mode").value;
  const label = mode === "deep" ? "Deep research: " :
    mode === "academic" ? "Academic research with scholarly sources and citation format: " :
    "Research: ";
  studioAsk("researchmind-1b", label + $("studio-research-q").value);
});
$("studio-image-btn").addEventListener("click", () => {
  const style = $("studio-image-style").value;
  studioAsk("visionmind-1b", "Generate an image of " +
    $("studio-image-q").value.trim() + (style ? ", " + style + " style" : ""));
});
$("studio-code-btn").addEventListener("click", () => {
  const langName = $("studio-code-lang").value;
  studioAsk("codemind-1b", (langName ? "In " + langName + ": " : "") +
    $("studio-code-q").value);
});
$("studio-design-btn").addEventListener("click", () =>
  toolPost("/api/poster", { topic: $("studio-design-q").value },
    "studio-design-out", (data, out) => {
      const p = data.poster;
      out.replaceChildren();
      out.appendChild(el("div", "", p.headline));
      out.appendChild(el("div", "", p.subheadline));
      p.bullets.forEach(b => out.appendChild(el("div", "", "• " + b)));
      if (p.image && p.image.url) {
        const img = document.createElement("img");
        img.src = p.image.url; img.alt = "Poster image for " + p.headline;
        img.style.maxWidth = "100%"; out.appendChild(img);
        const dl = el("a", "dl", "Download poster image");
        dl.href = p.image.url; dl.download = "visionmind-poster.png";
        out.appendChild(dl);
      } else out.appendChild(el("div", "helper",
        "Image not generated (" + (p.image_error || "unavailable") + ") — copy is ready above."));
    }));
document.querySelectorAll("[data-agent-pick]").forEach(btn =>
  btn.addEventListener("click", () => {
    selectedAgent = btn.dataset.agentPick; autoSwitch = false;
    applyAgentMode(); showView("chat"); q.focus();
    toast(btn.textContent.replace("Use ", "") + " selected.");
  }));


/* ---------- real audio, custom assistants, doc tools, sources ---------- */
function activeAssistantPrefix() {
  try {
    const a = JSON.parse(localStorage.getItem("knov_active_assistant") || "null");
    if (a && a.instructions) return "[Custom assistant: " + (a.name || "Assistant") +
      ". Follow these instructions: " + a.instructions + "]\n\n";
  } catch (e) {}
  return "";
}
function renderCustomOut() {
  const out = $("custom-out"); if (!out) return;
  try {
    const a = JSON.parse(localStorage.getItem("knov_active_assistant") || "null");
    out.textContent = a ? "Active: " + a.name + " — " + a.instructions : "No custom assistant active.";
  } catch (e) { out.textContent = "No custom assistant active."; }
}
$("custom-save-btn").addEventListener("click", () => {
  const name = $("custom-name").value.trim() || "My Assistant";
  const instructions = $("custom-instructions").value.trim();
  if (!instructions) { toast("Write assistant instructions first.", false); return; }
  const item = { name: name.slice(0, 60), instructions: instructions.slice(0, 1000) };
  let all = [];
  try { all = JSON.parse(localStorage.getItem("knov_custom_assistants") || "[]"); } catch (e) {}
  all = all.filter(x => x.name !== item.name); all.push(item);
  localStorage.setItem("knov_custom_assistants", JSON.stringify(all.slice(-20)));
  localStorage.setItem("knov_active_assistant", JSON.stringify(item));
  renderCustomOut(); toast(item.name + " active for chat.");
});
$("custom-off-btn").addEventListener("click", () => {
  localStorage.removeItem("knov_active_assistant"); renderCustomOut();
});
renderCustomOut();
let audioRecorder = null, audioChunks = [], audioStream = null;
$("audio-record-btn").addEventListener("click", async () => {
  const out = $("audio-out"), btn = $("audio-record-btn");
  if (audioRecorder && audioRecorder.state === "recording") { audioRecorder.stop(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    out.textContent = "Recording is not supported in this browser."; return;
  }
  try {
    audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = []; audioRecorder = new MediaRecorder(audioStream);
    audioRecorder.ondataavailable = e => { if (e.data.size) audioChunks.push(e.data); };
    audioRecorder.onstop = () => {
      const blob = new Blob(audioChunks, { type: audioRecorder.mimeType || "audio/webm" });
      const url = URL.createObjectURL(blob), player = $("audio-player");
      player.src = url; player.hidden = false;
      out.replaceChildren(el("div", "", "Recorded " + Math.round(blob.size / 1024) + " KB locally."));
      const dl = el("a", "dl", "Download recording"); dl.href = url;
      dl.download = "knov-recording.webm"; out.appendChild(dl);
      if (audioStream) audioStream.getTracks().forEach(t => t.stop());
      btn.textContent = "Record";
    };
    audioRecorder.start(); btn.textContent = "Stop recording"; out.textContent = "Recording…";
  } catch (e) { out.textContent = "Microphone permission was not granted."; }
});
$("audio-dictate-btn").addEventListener("click", () => {
  const SR2 = window.SpeechRecognition || window.webkitSpeechRecognition;
  const out = $("audio-out");
  if (!SR2) { out.textContent = "Live dictation is not supported in this browser."; return; }
  const rec = new SR2();
  rec.lang = TTS_LOCALES[localStorage.getItem("knov_reply_language")] || "en-US";
  rec.interimResults = true; rec.continuous = false;
  out.textContent = "Listening… speak now.";
  rec.onresult = e => {
    let text = "";
    for (const r of e.results) text += r[0].transcript;
    $("audio-text").value = text.trim();
  };
  rec.onerror = () => { out.textContent = "Dictation failed or microphone was blocked."; };
  rec.onend = () => { out.textContent = "Dictation finished. Edit the text or send it from chat."; };
  rec.start();
});
$("audio-speak-btn").addEventListener("click", () => {
  const text = $("audio-text").value.trim();
  if (!text) { toast("Type or dictate text first.", false); return; }
  if (!("speechSynthesis" in window)) { $("audio-out").textContent = "Read-aloud is not supported here."; return; }
  speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text.slice(0, 2000));
  utter.lang = TTS_LOCALES[localStorage.getItem("knov_reply_language")] || "en-US";
  speechSynthesis.speak(utter);
});
$("audio-stop-btn").addEventListener("click", () => {
  if ("speechSynthesis" in window) speechSynthesis.cancel();
});
function prettyTool(data, out) { out.textContent = JSON.stringify(data, null, 2); }
$("doc-compare-btn").addEventListener("click", () =>
  toolPost("/api/doc-compare", { text_a: $("compare-a").value, text_b: $("compare-b").value },
    "doc-compare-out", (data, out) => {
      const c = data.compare;
      out.textContent = "Similarity: " + c.similarity_pct + "%" +
        lines("Added lines", c.added_lines) + lines("Removed lines", c.removed_lines) +
        lines("Changed numbers/dates", c.changed_values) + "\nMethod: " + c.method;
    }));
$("fields-btn").addEventListener("click", () =>
  toolPost("/api/extract-fields", { text: $("fields-text").value }, "fields-out",
    (data, out) => prettyTool(data.fields, out)));
$("table-btn").addEventListener("click", () =>
  toolPost("/api/table-analyze", { text: $("table-text").value }, "table-out",
    (data, out) => prettyTool(data.table, out)));
$("studio-sources-btn").addEventListener("click", () =>
  toolPost("/api/research-sources", { question: $("studio-research-q").value },
    "studio-sources-out", (data, out) => {
      out.replaceChildren();
      if (!data.sources || !data.sources.length) {
        out.textContent = "No sources found right now — nothing invented."; return;
      }
      data.sources.forEach(src => {
        const row = el("div");
        const a = el("a", "", "[" + src.number + "] " + src.title);
        a.href = src.url; a.target = "_blank"; a.rel = "noopener noreferrer";
        row.appendChild(a);
        if (src.snippet) row.appendChild(el("div", "helper", src.snippet));
        out.appendChild(row);
      });
    }));

/* ---------- v6 init: relocate legacy sections into views ---------- */
$("docs-slot").appendChild($("section-documents"));
$("cv-slot").appendChild($("section-cv"));
$("kb-slot").appendChild($("section-knowledge"));
$("answers-slot").appendChild($("section-answers"));
$("ai-slot").appendChild($("section-ai"));
renderProfile();
renderKnowledge();
renderDocumentsView();
renderProjects();
renderRecent();
updateStatsUI();
syncModelRadios();
syncImagesState();
window.__knovInitialHash = location.hash || "";
const initialHashView = (location.hash || "").replace("#", "");
showView("chat"); /* v15: open straight into chat */
initAuth();
(function initHashView() {
  if (VIEW_IDS.includes(initialHashView) && initialHashView !== "home")
    showView(initialHashView, { noFocus: true });
})();
window.__dmReady = true;

</script>
</body>
</html>
"""


# v15.2: Image Studio snippet (separate module; see rag/image_ui.py).
from .image_ui import IMAGE_UI_SNIPPET as _IMAGE_UI_SNIPPET

# Insert before the LAST </body>: an earlier one occurs inside a
# JS string for the sandboxed code preview and must stay intact.
INDEX_HTML = (_IMAGE_UI_SNIPPET + "</body>").join(
    INDEX_HTML.rsplit("</body>", 1))

# v15.4: clean ChatGPT-look (features hidden behind More / + menu)
# + server task actions in chat + all-language OCR (rag/task_ui.py).
from .task_ui import TASK_UI_SNIPPET as _TASK_UI_SNIPPET

INDEX_HTML = (_TASK_UI_SNIPPET + "</body>").join(
    INDEX_HTML.rsplit("</body>", 1))

# Knov Voice: full-screen conversational voice mode (rag/voice_ui.py).
from .voice_ui import VOICE_UI_SNIPPET as _VOICE_UI_SNIPPET

INDEX_HTML = (_VOICE_UI_SNIPPET + "</body>").join(
    INDEX_HTML.rsplit("</body>", 1))

# Knov Advanced dashboard (rag/advanced_ui.py).
from .advanced_ui import ADVANCED_UI_SNIPPET as _ADVANCED_UI_SNIPPET

INDEX_HTML = (_ADVANCED_UI_SNIPPET + "</body>").join(
    INDEX_HTML.rsplit("</body>", 1))
