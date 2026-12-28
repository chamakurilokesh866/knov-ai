"""Image Studio UI snippet (v15.3), injected into INDEX_HTML.

ChatGPT-style image generation patterns (layout/interaction only;
WiseNtry branding, copy and backend preserved): Images hub with
Templates / My images tabs, preset style template cards, floating
bottom composer with style/size/count controls, generating
progress skeletons, gallery with per-image actions, full-screen
viewer (zoom fit/50-300%, prev/next, download/share), edit
toolbar (describe edits via the generation provider; remove
background / erase / resize aspect / rotate / flip via the real
Pillow backend in rag/image_edit.py, limits labelled honestly),
local history, SVG icons only (no emojis), mobile bottom-nav.

Kept as a separate module so the 100-tools work in ui.py/web.py
is not overwritten; ui.py appends IMAGE_UI_SNIPPET before
</body>. All user/provider text is rendered via textContent;
this module's own static SVG icons are built with DOMParser +
importNode (never innerHTML), matching rag/ui.py iconEl.
Provider honesty: generated results show provider/model from the
API; retrieved fallback pictures are labelled retrieved with
credit and never presented as generated.
"""

IMAGE_UI_SNIPPET = r"""
<style>
.imgstudio{max-width:880px;margin:0 auto}
.imgstudio-status{display:flex;align-items:center;gap:8px;font-size:12.5px;
  color:var(--muted);margin:2px 0 14px}
.imgstudio-status .dot{width:8px;height:8px;border-radius:50%;
  background:#34d399;flex:none}
.imgstudio-status.off .dot{background:var(--amber,#ffb400)}
.imgstudio-box{border:1px solid var(--line);border-radius:22px;
  background:rgba(255,255,255,.04);padding:14px}
body.light .imgstudio-box{background:rgba(0,0,0,.03)}
.imgstudio-box textarea{width:100%;min-height:74px;resize:vertical;
  background:transparent;border:0;outline:0;color:inherit;
  font:inherit;font-size:16px;line-height:1.5}
.imgstudio-label{font-size:12px;font-weight:650;letter-spacing:.04em;
  text-transform:uppercase;color:var(--muted);margin:14px 0 8px}
.imgstudio-chips{display:flex;flex-wrap:wrap;gap:8px}
.imgstudio-chip{display:inline-flex;align-items:center;gap:6px;
  min-height:38px;padding:7px 13px;border-radius:999px;cursor:pointer;
  border:1px solid var(--line);background:transparent;color:inherit;
  font:inherit;font-size:13.5px}
.imgstudio-chip[aria-pressed="true"]{background:var(--blue,#8b5cf6);
  border-color:transparent;color:#fff}
.imgstudio-seg{display:inline-flex;flex-wrap:wrap;gap:4px;padding:4px;
  border:1px solid var(--line);border-radius:14px}
.imgstudio-seg button{display:inline-flex;align-items:center;gap:7px;
  min-height:40px;padding:7px 12px;border:0;border-radius:10px;
  background:transparent;color:inherit;font:inherit;font-size:13.5px;
  cursor:pointer}
.imgstudio-seg button[aria-pressed="true"]{
  background:rgba(139,92,246,.28)}
body.light .imgstudio-seg button[aria-pressed="true"]{
  background:rgba(124,58,237,.16)}
.imgstudio-aspect{border:1.6px solid currentColor;border-radius:3px;
  flex:none;opacity:.85}
.imgstudio-row{display:flex;flex-wrap:wrap;gap:16px;align-items:end}
.imgstudio-seed{display:flex;align-items:center;gap:8px}
.imgstudio-seed input{width:110px;min-height:42px;border-radius:12px;
  border:1px solid var(--line);background:transparent;color:inherit;
  padding:8px 10px;font:inherit}
.imgstudio-actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.imgstudio-generate{display:inline-flex;align-items:center;gap:8px;
  min-height:46px;padding:10px 20px;border:0;border-radius:999px;
  background:var(--blue,#8b5cf6);color:#fff;font:inherit;
  font-weight:650;cursor:pointer}
.imgstudio-generate:disabled{opacity:.55;cursor:wait}
.imgstudio-ghost{display:inline-flex;align-items:center;gap:8px;
  min-height:46px;padding:10px 16px;border-radius:999px;cursor:pointer;
  border:1px solid var(--line);background:transparent;color:inherit;
  font:inherit}
.imgstudio-progress{margin-top:18px;font-size:13.5px;color:var(--muted)}
.imgstudio-gallery{display:grid;gap:14px;margin-top:16px;
  grid-template-columns:repeat(auto-fill,minmax(min(260px,100%),1fr))}
.imgstudio-card{border:1px solid var(--line);border-radius:18px;
  overflow:hidden;background:rgba(255,255,255,.03)}
.imgstudio-card img{width:100%;display:block;object-fit:cover;
  background:rgba(0,0,0,.25)}
.imgstudio-skeleton{aspect-ratio:1;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:10px;color:var(--muted);
  font-size:13px;background:linear-gradient(110deg,
  rgba(139,92,246,.08) 30%,rgba(139,92,246,.30) 50%,
  rgba(56,189,248,.10) 70%);background-size:220% 100%;
  animation:imgstudio-shimmer 1.6s linear infinite}
@keyframes imgstudio-shimmer{to{background-position:-220% 0}}
@media(prefers-reduced-motion:reduce){
  .imgstudio-skeleton{animation:none}}
.imgstudio-meta{padding:11px 13px 13px}
.imgstudio-badge{display:inline-block;font-size:10.5px;font-weight:750;
  letter-spacing:.05em;text-transform:uppercase;padding:3px 8px;
  border-radius:999px;background:rgba(139,92,246,.25)}
.imgstudio-badge.retrieved{background:rgba(255,180,0,.22)}
.imgstudio-prompt{font-size:13px;line-height:1.45;margin:8px 0 2px;
  word-break:break-word}
.imgstudio-credit{font-size:11.5px;color:var(--muted);line-height:1.45}
.imgstudio-tools{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.imgstudio-tool{display:inline-flex;align-items:center;gap:6px;
  min-height:38px;padding:7px 11px;border-radius:999px;cursor:pointer;
  border:1px solid var(--line);background:transparent;color:inherit;
  font:inherit;font-size:12.5px;text-decoration:none}
.imgstudio-tool svg,.imgstudio-chip svg,.imgstudio-generate svg,
.imgstudio-ghost svg,.imgstudio-pill svg{width:16px;height:16px;flex:none}
.imgstudio-editrow{display:none;gap:8px;margin-top:10px}
.imgstudio-editrow.open{display:flex}
.imgstudio-editrow input{flex:1;min-height:42px;border-radius:12px;
  border:1px solid var(--line);background:transparent;color:inherit;
  padding:8px 10px;font:inherit;min-width:0}
.imgstudio-history{margin-top:26px}
.imgstudio-history-grid{display:grid;gap:10px;
  grid-template-columns:repeat(auto-fill,minmax(min(140px,100%),1fr))}
.imgstudio-hist{border:1px solid var(--line);border-radius:14px;
  overflow:hidden;background:transparent;color:inherit;cursor:pointer;
  padding:0;text-align:left;font:inherit}
.imgstudio-hist img{width:100%;height:96px;object-fit:cover;display:block;
  background:rgba(0,0,0,.25)}
.imgstudio-hist span{display:block;padding:7px 9px;font-size:11.5px;
  line-height:1.4;color:var(--muted);word-break:break-word}
.imgstudio-pill{display:inline-flex;align-items:center;gap:6px;
  min-height:38px;padding:7px 13px;border-radius:999px;cursor:pointer;
  border:1px solid var(--line);background:transparent;color:inherit;
  font:inherit;font-size:13.5px;white-space:nowrap}
.mobile-nav button svg{width:21px;height:21px}
.menu-item .mi-icon svg{width:18px;height:18px}
.imgstudio-pill[aria-pressed="true"]{background:var(--blue,#8b5cf6);
  color:#fff;border-color:transparent}
.imghub-head{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.imghub-head h2{margin:0;font-size:26px;letter-spacing:-.02em}
.imghub-tabs{display:inline-flex;gap:4px;padding:4px;margin:14px 0 4px;
  border:1px solid var(--line);border-radius:999px}
.imghub-tabs button{min-height:42px;padding:8px 18px;border:0;
  border-radius:999px;background:transparent;color:inherit;
  font:inherit;font-weight:600;cursor:pointer}
.imghub-tabs button[aria-selected="true"]{
  background:rgba(139,92,246,.30)}
body.light .imghub-tabs button[aria-selected="true"]{
  background:rgba(124,58,237,.16)}
.imgtpl-grid{display:grid;gap:14px;margin-top:16px;
  grid-template-columns:repeat(auto-fill,minmax(min(240px,100%),1fr))}
.imgtpl{border:1px solid var(--line);border-radius:18px;overflow:hidden;
  background:rgba(255,255,255,.03);color:inherit;cursor:pointer;
  padding:0;text-align:left;font:inherit}
.imgtpl:hover{border-color:rgba(139,92,246,.65)}
.imgtpl-art{height:118px;display:flex;align-items:center;
  justify-content:center;color:rgba(255,255,255,.92)}
.imgtpl-art svg{width:44px;height:44px}
.imgtpl-art.t1{background:linear-gradient(135deg,#312e81,#7c3aed,#db2777)}
.imgtpl-art.t2{background:linear-gradient(135deg,#0f766e,#22c55e,#a3e635)}
.imgtpl-art.t3{background:linear-gradient(135deg,#7c2d12,#ea580c,#f59e0b)}
.imgtpl-art.t4{background:linear-gradient(135deg,#0c4a6e,#0284c7,#38bdf8)}
.imgtpl-art.t5{background:linear-gradient(135deg,#500724,#be185d,#fb7185)}
.imgtpl-art.t6{background:linear-gradient(135deg,#1e293b,#475569,#94a3b8)}
.imgtpl-art.t7{background:linear-gradient(135deg,#3b0764,#9333ea,#38bdf8)}
.imgtpl-art.t8{background:linear-gradient(135deg,#713f12,#ca8a04,#fde68a)}
.imgtpl-meta{padding:12px 14px 14px}
.imgtpl-meta strong{display:block;font-size:15px}
.imgtpl-meta span{display:block;font-size:12.5px;color:var(--muted);
  line-height:1.45;margin-top:4px}
.imgtpl-tags{display:flex;gap:6px;flex-wrap:wrap;margin-top:9px}
.imgtpl-tags i{font-style:normal;font-size:11px;padding:3px 8px;
  border:1px solid var(--line);border-radius:999px;color:var(--muted)}
.imgstudio-composer{position:sticky;bottom:14px;z-index:20;
  margin-top:22px;box-shadow:0 18px 50px rgba(0,0,0,.38);
  backdrop-filter:blur(16px);background:rgba(24,24,32,.92)}
body.light .imgstudio-composer{background:rgba(255,255,255,.94)}
.imgstudio-composer{padding:12px}
.imgstudio-composer textarea{min-height:44px}
.imgstudio-composer .imgstudio-actions{margin-top:10px}
.imgstudio-options[hidden]{display:none}
.imgviewer{position:fixed;inset:0;z-index:200;display:flex;
  flex-direction:column;background:#08080c;color:#f5f5f7}
.imgviewer[hidden]{display:none}
.imgviewer-bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;
  padding:calc(10px + env(safe-area-inset-top)) 14px 10px}
.imgviewer-bar .spacer{flex:1}
.imgviewer-btn{display:inline-flex;align-items:center;gap:6px;
  min-height:42px;padding:8px 13px;border-radius:999px;cursor:pointer;
  border:1px solid rgba(255,255,255,.22);background:rgba(255,255,255,.06);
  color:inherit;font:inherit;font-size:13px;text-decoration:none}
.imgviewer-btn[aria-pressed="true"]{background:#7c3aed;border-color:transparent}
.imgviewer-btn:disabled{opacity:.45;cursor:default}
.imgviewer-btn svg{width:17px;height:17px;flex:none}
.imgviewer-count{font-size:13px;color:rgba(255,255,255,.72)}
.imgviewer-stage{flex:1;overflow:auto;display:flex;align-items:center;
  justify-content:center;padding:8px 14px;min-height:0;cursor:grab}
.imgviewer-stage:active{cursor:grabbing}
.imgviewer-wrap{position:relative;flex:none;line-height:0}
.imgviewer-wrap img{display:block;max-width:calc(100vw - 28px);
  max-height:calc(100dvh - 230px);object-fit:contain;border-radius:10px;
  background:repeating-conic-gradient(#2a2a33 0 25%,#1c1c22 0 50%) 0 0/22px 22px}
.imgviewer-wrap.zoomed img{max-width:none;max-height:none}
.imgviewer-erase{position:absolute;inset:0;touch-action:none;
  cursor:crosshair}
.imgviewer-erase[hidden]{display:none}
.imgviewer-region{position:absolute;border:2px dashed #f59e0b;
  background:rgba(245,158,11,.22);border-radius:4px}
.imgviewer-caption{padding:4px 16px;font-size:13px;
  color:rgba(255,255,255,.78);text-align:center;word-break:break-word}
.imgedit{border-top:1px solid rgba(255,255,255,.14);
  padding:12px 14px calc(12px + env(safe-area-inset-bottom));
  max-height:44dvh;overflow:auto}
.imgedit[hidden]{display:none}
.imgedit-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;
  margin-top:10px}
.imgedit-row:first-child{margin-top:0}
.imgedit-label{font-size:11.5px;font-weight:700;letter-spacing:.05em;
  text-transform:uppercase;color:rgba(255,255,255,.62);min-width:92px}
.imgedit input[type="text"]{flex:1;min-width:180px;min-height:44px;
  border-radius:12px;border:1px solid rgba(255,255,255,.24);
  background:rgba(255,255,255,.06);color:inherit;padding:9px 12px;
  font:inherit}
.imgedit select{flex:0 1 190px;min-height:44px;border-radius:12px;
  border:1px solid rgba(255,255,255,.24);
  background:#1c1c22;color:inherit;padding:8px;font:inherit}
.imgedit-note{font-size:12px;line-height:1.5;
  color:rgba(255,255,255,.66);margin:8px 0 0}
.imgedit-status{font-size:13px;margin:10px 0 0;color:#c4b5fd}
@media(max-width:640px){
  .imgtpl-grid{grid-template-columns:1fr 1fr;gap:10px}
  .imgtpl-art{height:86px}
  .imgstudio-composer{bottom:8px}
  .imgstudio-composer .imgstudio-actions{display:grid;
    grid-template-columns:1fr 1fr}
  .imgstudio-composer .imgstudio-actions>*{justify-content:center;
    min-width:0}
  #imgstudio-options-btn{grid-column:1/-1}
  #imgstudio-upload{grid-column:1/-1}
  .imgviewer-wrap img{max-height:calc(100dvh - 300px)}
  .imgedit{max-height:52dvh}
  .imgedit-label{min-width:100%}
  .imghub-tabs{width:100%}
  .imghub-tabs button{flex:1}
}
@media(max-width:640px){
  .imgstudio-gallery{grid-template-columns:1fr}
  .imgstudio-row{gap:12px}
  .imgstudio-generate,.imgstudio-ghost{flex:1;justify-content:center}
  .imgstudio-pill span{display:none}
  .imgstudio-pill{padding:7px 10px}
}
</style>
<script>
(function () {
  "use strict";
  var ICONS = {
    image: '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m21 15-4.5-4.5L6 21"/>',
    sparkle: '<path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/>',
    download: '<path d="M12 3v12m0 0 4-4m-4 4-4-4"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
    edit: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    variation: '<path d="M20 12a8 8 0 1 1-2.3-5.6L20 8"/><path d="M20 3v5h-5"/>',
    share: '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><path d="m8.6 13.5 6.8 4M15.4 6.5l-6.8 4"/>',
    copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    dice: '<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8.5" cy="8.5" r="1.3"/><circle cx="15.5" cy="15.5" r="1.3"/><circle cx="15.5" cy="8.5" r="1.3"/><circle cx="8.5" cy="15.5" r="1.3"/>',
    trash: '<path d="M4 7h16M9 7V4h6v3m-8 0 1 13h8l1-13"/>',
    check: '<path d="m4 12.5 5 5L20 6.5"/>',
    close: '<path d="M6 6l12 12M18 6L6 18"/>',
    prev: '<path d="m14.5 5.5-6 6.5 6 6.5"/>',
    next: '<path d="m9.5 5.5 6 6.5-6 6.5"/>',
    zoomIn: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3M11 8v6M8 11h6"/>',
    zoomOut: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3M8 11h6"/>',
    fit: '<path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/>',
    upload: '<path d="M12 16V4m0 0 4 4m-4-4L8 8"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
    eraser: '<path d="m7 21-4.3-4.3a2.4 2.4 0 0 1 0-3.4L12 4l8 8-7 7H7z"/><path d="M7 21h14M11 8l6 6"/>',
    scissors: '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M8.5 7.8 20 19M8.5 16.2 20 5"/>',
    resize: '<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>',
    rotate: '<path d="M21 12a9 9 0 1 1-2.6-6.4L21 8"/><path d="M21 3v5h-5"/>',
    flip: '<path d="M12 3v18"/><path d="m8 7-5 5 5 5V7zM16 7l5 5-5 5V7z"/>',
    template: '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M3 9h18M9 21V9"/>',
    camera: '<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="14" r="3.5"/>',
    palette: '<circle cx="12" cy="12" r="9"/><circle cx="8.5" cy="10" r="1.2"/><circle cx="12" cy="7.5" r="1.2"/><circle cx="15.5" cy="10" r="1.2"/><path d="M12 21c4 0 3-3.5 6-3.5"/>'
  };
  function icon(name) {
    // Static own-icon paths only, parsed as XML and imported as
    // DOM nodes (XSS boundary, as in rag/ui.py iconEl).
    // User/provider text uses textContent.
    var svg = document.createElementNS(
      "http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.8");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    var doc = new DOMParser().parseFromString(
      '<svg xmlns="http://www.w3.org/2000/svg">' +
      (ICONS[name] || "") + "</svg>", "image/svg+xml");
    Array.prototype.forEach.call(
      doc.documentElement.childNodes, function (node) {
        svg.appendChild(document.importNode(node, true));
      });
    return svg;
  }
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }
  function toolButton(iconName, label, title) {
    var btn = el("button", "imgstudio-tool");
    btn.type = "button";
    btn.title = title || label;
    btn.setAttribute("aria-label", title || label);
    btn.appendChild(icon(iconName));
    btn.appendChild(el("span", "", label));
    return btn;
  }

  var STYLES = [
    ["natural", "Natural"], ["photorealistic", "Photorealistic"],
    ["cinematic", "Cinematic"], ["illustration", "Illustration"],
    ["anime", "Anime"], ["poster", "Poster"], ["logo", "Logo"],
    ["social", "Social post"], ["watercolour", "Watercolour"],
    ["3d", "3D render"]
  ];
  var SIZES = [
    ["square", "Square", "1:1", 16, 16],
    ["portrait", "Portrait", "3:4", 13, 17],
    ["landscape", "Landscape", "4:3", 17, 13],
    ["wide", "Wide", "16:9", 19, 11],
    ["story", "Story", "9:16", 11, 19]
  ];
  var SURPRISES = [
    "A monsoon evening in Hyderabad, Charminar lights reflecting on wet streets",
    "A small robot learning to make chai in a Berlin kitchen",
    "Terraced rice fields at sunrise with mist, travel poster",
    "A library inside a giant banyan tree, warm reading lamps",
    "Astronaut planting a marigold garden on the Moon"
  ];
  var TEMPLATES = [
    { name: "Product photo", icon: "camera", art: "t4",
      desc: "Clean studio product shot for a shop or listing",
      style: "photorealistic", size: "square",
      prompt: "Studio product photo of [your product] on a clean " +
        "pastel background, soft shadow, premium lighting" },
    { name: "Festival poster", icon: "sparkle", art: "t3",
      desc: "Bold poster with space for a headline",
      style: "poster", size: "portrait",
      prompt: "Festival celebration poster, diyas and marigolds, " +
        "rich colour, clear empty space at the top for a headline" },
    { name: "Logo mark", icon: "template", art: "t1",
      desc: "Simple memorable symbol, flat vector style",
      style: "logo", size: "square",
      prompt: "Minimal flat vector logo mark for [your brand], " +
        "one strong symbol, two colours, plain background" },
    { name: "Social post", icon: "share", art: "t5",
      desc: "Scroll-stopping square for feeds",
      style: "social", size: "square",
      prompt: "Eye-catching social media post image about " +
        "[your topic], bold subject, uncluttered background" },
    { name: "Story / reel cover", icon: "image", art: "t7",
      desc: "Vertical 9:16 cover with title space",
      style: "social", size: "story",
      prompt: "Vertical story cover about [your topic], subject in " +
        "the lower half, calm empty space above for title text" },
    { name: "Cinematic scene", icon: "camera", art: "t6",
      desc: "Film still with dramatic light",
      style: "cinematic", size: "wide",
      prompt: "Cinematic film still of [your scene], anamorphic " +
        "lens, moody light, shallow depth of field" },
    { name: "Anime portrait", icon: "palette", art: "t5",
      desc: "Character portrait in anime style",
      style: "anime", size: "portrait",
      prompt: "Anime portrait of [your character], expressive " +
        "eyes, detailed hair, soft cel shading" },
    { name: "Watercolour", icon: "palette", art: "t2",
      desc: "Gentle painted illustration",
      style: "watercolour", size: "landscape",
      prompt: "Watercolour painting of [your scene], visible " +
        "paper texture, gentle washes of colour" },
    { name: "3D icon", icon: "template", art: "t4",
      desc: "Glossy app-style 3D object",
      style: "3d", size: "square",
      prompt: "Glossy 3D render icon of [your object], soft " +
        "studio light, floating on a plain background" },
    { name: "Travel scene", icon: "image", art: "t2",
      desc: "Postcard landscape, golden hour",
      style: "photorealistic", size: "landscape",
      prompt: "Golden-hour travel photo of [your place], " +
        "dramatic sky, rich detail, postcard composition" },
    { name: "Book cover", icon: "template", art: "t8",
      desc: "Portrait cover art, no text baked in",
      style: "illustration", size: "portrait",
      prompt: "Book cover illustration for a story about " +
        "[your story], striking central image, no text" },
    { name: "Birthday greeting", icon: "sparkle", art: "t1",
      desc: "Warm greeting-card artwork",
      style: "illustration", size: "portrait",
      prompt: "Warm birthday greeting card illustration with " +
        "balloons and flowers, space in the middle for a message" }
  ];
  var state = { style: "natural", size: "square", count: 1,
    busy: false, tab: "templates", images: [], viewerIndex: 0,
    zoom: "fit", eraseMode: false, eraseRegions: [] };
  var HISTORY_KEY = "wisentry-image-history-v1";

  function loadHistory() {
    try {
      var raw = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch (e) { return []; }
  }
  function saveHistory(items) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 24)));
    } catch (e) {
      try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(
          items.slice(0, 8).map(function (it) {
            var copy = Object.assign({}, it); delete copy.url; return copy;
          })));
      } catch (e2) { /* history is best-effort */ }
    }
  }

  function build() {
    var view = document.getElementById("view-image");
    if (!view || document.getElementById("imgstudio")) return;
    var inner = view.querySelector(".view-inner") || view;
    var oldGrid = inner.querySelector(".studio-grid");
    if (oldGrid) oldGrid.style.display = "none";
    var oldTitle = inner.querySelector(".view-title");
    if (oldTitle) oldTitle.style.display = "none";
    var oldSub = inner.querySelector(".view-sub");
    if (oldSub) oldSub.style.display = "none";

    var root = el("div", "imgstudio");
    root.id = "imgstudio";

    var head = el("div", "imghub-head");
    head.appendChild(el("h2", "", "Images"));
    root.appendChild(head);
    var status = el("p", "imgstudio-status");
    status.id = "imgstudio-status";
    status.appendChild(el("span", "dot"));
    status.appendChild(el("span", "",
      "VisionMind image engine — checking provider…"));
    root.appendChild(status);

    var tabs = el("div", "imghub-tabs");
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", "Images hub");
    var tabButtons = {};
    [["templates", "Templates"], ["mine", "My images"]]
      .forEach(function (pair) {
        var tab = el("button", "", pair[1]);
        tab.type = "button";
        tab.id = "imghub-tab-" + pair[0];
        tab.setAttribute("role", "tab");
        tab.setAttribute("aria-selected",
          String(pair[0] === state.tab));
        tab.addEventListener("click", function () {
          setTab(pair[0]);
        });
        tabButtons[pair[0]] = tab;
        tabs.appendChild(tab);
      });
    root.appendChild(tabs);

    var templatesPanel = el("div");
    templatesPanel.id = "imghub-templates";
    templatesPanel.setAttribute("role", "tabpanel");
    templatesPanel.appendChild(el("p", "imgstudio-credit",
      "Pick a template to fill the composer, then make it yours. " +
      "Templates only set prompt, style and size — generation " +
      "still runs on the labelled provider below."));
    var tplGrid = el("div", "imgtpl-grid");
    TEMPLATES.forEach(function (tpl) {
      var card = el("button", "imgtpl");
      card.type = "button";
      card.dataset.template = tpl.name;
      card.setAttribute("aria-label",
        "Use template: " + tpl.name);
      var art = el("span", "imgtpl-art " + tpl.art);
      art.setAttribute("aria-hidden", "true");
      art.appendChild(icon(tpl.icon));
      card.appendChild(art);
      var meta = el("span", "imgtpl-meta");
      meta.appendChild(el("strong", "", tpl.name));
      meta.appendChild(el("span", "", tpl.desc));
      var tags = el("span", "imgtpl-tags");
      tags.appendChild(el("i", "", tpl.style));
      var sizeLabel = tpl.size;
      SIZES.forEach(function (s) {
        if (s[0] === tpl.size) sizeLabel = s[1] + " " + s[2];
      });
      tags.appendChild(el("i", "", sizeLabel));
      meta.appendChild(tags);
      card.appendChild(meta);
      card.addEventListener("click", function () {
        applyTemplate(tpl);
      });
      tplGrid.appendChild(card);
    });
    templatesPanel.appendChild(tplGrid);
    root.appendChild(templatesPanel);

    var minePanel = el("div");
    minePanel.id = "imghub-mine";
    minePanel.setAttribute("role", "tabpanel");
    minePanel.hidden = true;
    root.appendChild(minePanel);

    function setTab(name) {
      state.tab = name;
      Object.keys(tabButtons).forEach(function (key) {
        tabButtons[key].setAttribute("aria-selected",
          String(key === name));
      });
      templatesPanel.hidden = name !== "templates";
      minePanel.hidden = name !== "mine";
    }
    function applyTemplate(tpl) {
      prompt.value = tpl.prompt;
      state.style = tpl.style;
      state.size = tpl.size;
      syncStyleSize();
      prompt.focus();
      box.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "end" });
      var start = prompt.value.indexOf("[");
      var end = prompt.value.indexOf("]");
      if (start >= 0 && end > start) {
        prompt.setSelectionRange(start, end + 1);
      }
    }
    function updateOptionsSummary() {
      var btn = document.getElementById("imgstudio-options-btn");
      if (!btn) return;
      var sizeLabel = state.size;
      SIZES.forEach(function (s) {
        if (s[0] === state.size) sizeLabel = s[1] + " " + s[2];
      });
      var styleLabel = state.style;
      STYLES.forEach(function (s) {
        if (s[0] === state.style) styleLabel = s[1];
      });
      btn.querySelector("span:last-child").textContent =
        "Options · " + styleLabel + " · " + sizeLabel + " · " +
        state.count + (state.count === 1 ? " image" : " images");
    }
    function syncStyleSize() {
      styleRow.querySelectorAll(".imgstudio-chip")
        .forEach(function (c) {
          c.setAttribute("aria-pressed",
            String(c.dataset.style === state.style));
        });
      sizeSeg.querySelectorAll("button").forEach(function (b) {
        b.setAttribute("aria-pressed",
          String(b.dataset.size === state.size));
      });
      updateOptionsSummary();
    }

    var box = el("div", "imgstudio-box imgstudio-composer");
    box.id = "imgstudio-composer";
    var prompt = el("textarea");
    prompt.id = "imgstudio-prompt";
    prompt.maxLength = 1000;
    prompt.placeholder = "Describe the image you want…";
    prompt.setAttribute("aria-label", "Image prompt");
    box.appendChild(prompt);

    var optionsBox = el("div", "imgstudio-options");
    optionsBox.id = "imgstudio-options";
    optionsBox.hidden = true;
    optionsBox.appendChild(el("p", "imgstudio-label", "Style"));
    var styleRow = el("div", "imgstudio-chips");
    styleRow.setAttribute("role", "group");
    styleRow.setAttribute("aria-label", "Image style");
    STYLES.forEach(function (pair) {
      var chip = el("button", "imgstudio-chip", pair[1]);
      chip.type = "button";
      chip.dataset.style = pair[0];
      chip.setAttribute("aria-pressed",
        String(pair[0] === state.style));
      chip.addEventListener("click", function () {
        state.style = pair[0];
        syncStyleSize();
      });
      styleRow.appendChild(chip);
    });
    optionsBox.appendChild(styleRow);

    var row = el("div", "imgstudio-row");
    var sizeWrap = el("div");
    sizeWrap.appendChild(el("p", "imgstudio-label", "Size"));
    var sizeSeg = el("div", "imgstudio-seg");
    sizeSeg.setAttribute("role", "group");
    sizeSeg.setAttribute("aria-label", "Image size");
    SIZES.forEach(function (size) {
      var btn = el("button");
      btn.type = "button";
      btn.dataset.size = size[0];
      btn.setAttribute("aria-pressed", String(size[0] === state.size));
      btn.title = size[1] + " " + size[2];
      var shape = el("span", "imgstudio-aspect");
      shape.style.width = size[3] + "px";
      shape.style.height = size[4] + "px";
      btn.appendChild(shape);
      btn.appendChild(el("span", "", size[1] + " " + size[2]));
      btn.addEventListener("click", function () {
        state.size = size[0];
        syncStyleSize();
      });
      sizeSeg.appendChild(btn);
    });
    sizeWrap.appendChild(sizeSeg);
    row.appendChild(sizeWrap);

    var countWrap = el("div");
    countWrap.appendChild(el("p", "imgstudio-label", "Images"));
    var countSeg = el("div", "imgstudio-seg");
    countSeg.setAttribute("role", "group");
    countSeg.setAttribute("aria-label", "Number of images");
    [1, 2, 3, 4].forEach(function (n) {
      var btn = el("button", "", String(n));
      btn.type = "button";
      btn.dataset.count = String(n);
      btn.setAttribute("aria-pressed", String(n === state.count));
      btn.addEventListener("click", function () {
        state.count = n;
        countSeg.querySelectorAll("button").forEach(function (b) {
          b.setAttribute("aria-pressed",
            String(Number(b.dataset.count) === state.count));
        });
        updateOptionsSummary();
      });
      countSeg.appendChild(btn);
    });
    countWrap.appendChild(countSeg);
    row.appendChild(countWrap);

    var seedWrap = el("div");
    seedWrap.appendChild(el("p", "imgstudio-label", "Seed (optional)"));
    var seedRow = el("div", "imgstudio-seed");
    var seed = el("input");
    seed.id = "imgstudio-seed";
    seed.type = "number";
    seed.min = "0";
    seed.placeholder = "Random";
    seed.setAttribute("aria-label", "Seed, optional");
    var dice = toolButton("dice", "", "Random seed");
    dice.addEventListener("click", function () {
      seed.value = String(Math.floor(Math.random() * 1000000000));
    });
    seedRow.appendChild(seed);
    seedRow.appendChild(dice);
    seedWrap.appendChild(seedRow);
    row.appendChild(seedWrap);
    optionsBox.appendChild(row);
    box.appendChild(optionsBox);

    var actions = el("div", "imgstudio-actions");
    var generate = el("button", "imgstudio-generate");
    generate.type = "button";
    generate.id = "imgstudio-generate";
    generate.appendChild(icon("sparkle"));
    generate.appendChild(el("span", "", "Generate"));
    var surprise = el("button", "imgstudio-ghost");
    surprise.type = "button";
    surprise.appendChild(icon("dice"));
    surprise.appendChild(el("span", "", "Surprise me"));
    surprise.addEventListener("click", function () {
      prompt.value = SURPRISES[
        Math.floor(Math.random() * SURPRISES.length)];
      prompt.focus();
    });
    var upload = el("button", "imgstudio-ghost");
    upload.type = "button";
    upload.id = "imgstudio-upload";
    upload.appendChild(icon("upload"));
    upload.appendChild(el("span", "", "Upload to edit"));
    var uploadInput = el("input");
    uploadInput.type = "file";
    uploadInput.accept = "image/png,image/jpeg,image/webp";
    uploadInput.hidden = true;
    uploadInput.setAttribute("aria-label", "Upload an image to edit");
    upload.addEventListener("click", function () {
      uploadInput.click();
    });
    uploadInput.addEventListener("change", function () {
      var file = uploadInput.files && uploadInput.files[0];
      uploadInput.value = "";
      if (!file) return;
      if (file.size > 10 * 1024 * 1024) {
        progress.textContent = "Image is too large (max 10 MB).";
        setTab("mine");
        return;
      }
      var reader = new FileReader();
      reader.onload = function () {
        var image = { url: String(reader.result || ""),
          prompt: file.name, generated: false, uploaded: true,
          provider: "Your upload" };
        state.images = [image].concat(state.images);
        renderGallery();
        setTab("mine");
        progress.textContent =
          "Uploaded image added to My images. Open it to edit.";
        openViewer(0);
      };
      reader.onerror = function () {
        progress.textContent = "Could not read that image file.";
        setTab("mine");
      };
      reader.readAsDataURL(file);
    });
    var optionsBtn = el("button", "imgstudio-ghost");
    optionsBtn.type = "button";
    optionsBtn.id = "imgstudio-options-btn";
    optionsBtn.setAttribute("aria-expanded", "false");
    optionsBtn.appendChild(icon("template"));
    optionsBtn.appendChild(el("span", "", "Options"));
    optionsBtn.addEventListener("click", function () {
      optionsBox.hidden = !optionsBox.hidden;
      optionsBtn.setAttribute("aria-expanded",
        String(!optionsBox.hidden));
    });
    actions.appendChild(optionsBtn);
    actions.appendChild(generate);
    actions.appendChild(surprise);
    actions.appendChild(upload);
    actions.appendChild(uploadInput);
    box.appendChild(actions);

    var progress = el("p", "imgstudio-progress");
    progress.id = "imgstudio-progress";
    progress.setAttribute("aria-live", "polite");
    minePanel.appendChild(progress);

    var gallery = el("div", "imgstudio-gallery");
    gallery.id = "imgstudio-gallery";
    gallery.setAttribute("aria-label", "My images");
    minePanel.appendChild(gallery);

    var historyWrap = el("div", "imgstudio-history");
    var histHead = el("div", "imgstudio-row");
    histHead.appendChild(el("p", "imgstudio-label", "History"));
    var clear = toolButton("trash", "Clear", "Clear image history");
    clear.addEventListener("click", function () {
      saveHistory([]);
      renderHistory();
    });
    histHead.appendChild(clear);
    historyWrap.appendChild(histHead);
    var historyGrid = el("div", "imgstudio-history-grid");
    historyGrid.id = "imgstudio-history-grid";
    historyWrap.appendChild(historyGrid);
    minePanel.appendChild(historyWrap);
    root.appendChild(box);

    inner.appendChild(root);
    updateOptionsSummary();

    generate.addEventListener("click", function () {
      runGeneration({ mode: "create" });
    });
    prompt.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
        runGeneration({ mode: "create" });
      }
    });

    function renderHistory() {
      historyGrid.replaceChildren();
      var items = loadHistory();
      if (!items.length) {
        historyGrid.appendChild(el("p", "imgstudio-credit",
          "No images yet — your generations will appear here."));
        return;
      }
      items.forEach(function (item) {
        var card = el("button", "imgstudio-hist");
        card.type = "button";
        card.title = item.url
          ? "Open in viewer" : "Reuse this prompt and settings";
        if (item.url) {
          var img = el("img");
          img.src = item.url;
          img.alt = item.prompt || "Previous image";
          img.loading = "lazy";
          card.appendChild(img);
        }
        card.appendChild(el("span", "",
          (item.edited ? "Edited · "
            : item.generated ? "Generated · " : "Retrieved · ") +
          (item.prompt || "")));
        card.addEventListener("click", function () {
          if (item.url) {
            state.images = items.filter(function (it) {
              return it.url;
            }).map(function (it) {
              return { url: it.url, prompt: it.prompt,
                generated: it.generated, edited: it.edited,
                provider: it.provider, model: it.model };
            });
            var at = state.images.findIndex(function (it) {
              return it.url === item.url &&
                it.prompt === item.prompt;
            });
            renderGallery();
            openViewer(at >= 0 ? at : 0);
            return;
          }
          prompt.value = item.prompt || "";
          if (item.style) {
            state.style = item.style;
            styleRow.querySelectorAll(".imgstudio-chip")
              .forEach(function (c) {
                c.setAttribute("aria-pressed",
                  String(c.dataset.style === state.style));
              });
          }
          if (item.size) {
            state.size = item.size;
            sizeSeg.querySelectorAll("button").forEach(function (b) {
              b.setAttribute("aria-pressed",
                String(b.dataset.size === state.size));
            });
          }
          prompt.focus();
          prompt.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "center" });
        });
        historyGrid.appendChild(card);
      });
    }
    renderHistory();

    function skeletonCards(count) {
      gallery.replaceChildren();
      for (var i = 0; i < count; i += 1) {
        var card = el("div", "imgstudio-card");
        var skel = el("div", "imgstudio-skeleton");
        skel.appendChild(icon("image"));
        skel.appendChild(el("span", "", "Generating…"));
        card.appendChild(skel);
        gallery.appendChild(card);
      }
    }

    function copyImageText(text, btn) {
      function done() {
        var label = btn.querySelector("span:last-child");
        if (label) {
          var old = label.textContent;
          label.textContent = "Copied";
          setTimeout(function () { label.textContent = old; }, 1600);
        }
      }
      /* Reuse the app-wide clipboard helper (secure-context +
         fallback) defined in ui.py; never call the clipboard
         API directly here. */
      if (typeof copyText === "function") {
        copyText(text).then(done, done);
      } else {
        done();
      }
    }

    function renderGallery() {
      gallery.replaceChildren();
      if (!state.images.length) {
        gallery.appendChild(el("p", "imgstudio-credit",
          "No images yet — generate one below, pick a template, " +
          "or upload an image to edit."));
        return;
      }
      state.images.forEach(function (image, index) {
        gallery.appendChild(resultCard(image,
          { prompt: image.prompt || "" }, index));
      });
    }

    function resultCard(image, request, index) {
      var card = el("figure", "imgstudio-card");
      card.style.margin = "0";
      var url = image.url || image.image || image.thumbnail || "";
      var openBtn = el("button");
      openBtn.type = "button";
      openBtn.style.cssText = "display:block;width:100%;padding:0;" +
        "border:0;background:none;cursor:zoom-in";
      openBtn.setAttribute("aria-label", "Open image in viewer");
      var img = el("img");
      img.src = url;
      img.alt = image.title || image.prompt || request.prompt;
      img.loading = "lazy";
      openBtn.appendChild(img);
      openBtn.addEventListener("click", function () {
        openViewer(typeof index === "number" ? index : 0);
      });
      card.appendChild(openBtn);
      var meta = el("figcaption", "imgstudio-meta");
      var generated = image.generated !== false && !image.retrieved &&
        !image.edited && !image.uploaded;
      var badge = el("span",
        "imgstudio-badge" + (generated || image.edited ? "" : " retrieved"),
        image.edited
          ? "Edited · Pillow backend"
          : image.uploaded ? "Your upload"
          : generated
            ? "Generated · " + (image.provider || "VisionMind") +
              (image.model ? " · " + image.model : "")
            : "Retrieved · not AI-generated");
      meta.appendChild(badge);
      meta.appendChild(el("p", "imgstudio-prompt",
        image.prompt || image.title || request.prompt));
      var credit = image.credit || image.attribution ||
        image.source || image.license || "";
      if (!generated && credit) {
        meta.appendChild(el("p", "imgstudio-credit", String(credit)));
      }
      if (generated && (image.style || image.size_id)) {
        meta.appendChild(el("p", "imgstudio-credit",
          [image.style, image.aspect || image.size_id,
           image.seed != null ? "seed " + image.seed : ""]
            .filter(Boolean).join(" · ")));
      }
      var tools = el("div", "imgstudio-tools");
      var download = el("a", "imgstudio-tool");
      download.href = url;
      download.download = "knov-image.png";
      download.title = "Download image";
      download.setAttribute("aria-label", "Download image");
      download.appendChild(icon("download"));
      download.appendChild(el("span", "", "Download"));
      tools.appendChild(download);

      var editBtn = toolButton("edit", "Edit",
        "Open viewer edit toolbar");
      editBtn.addEventListener("click", function () {
        openViewer(typeof index === "number" ? index : 0, true);
      });
      tools.appendChild(editBtn);

      var variation = toolButton("variation", "Variation",
        "Generate a variation of this image");
      variation.addEventListener("click", function () {
        runGeneration({
          mode: "variation",
          prompt: image.prompt || request.prompt,
          seed: Math.floor(Math.random() * 1000000000)
        });
      });
      tools.appendChild(variation);

      var share = toolButton("share", "Share", "Share image");
      share.addEventListener("click", function () {
        var text = image.prompt || request.prompt;
        if (navigator.share) {
          navigator.share({ title: "WiseNtry AI image", text: text,
            url: url.indexOf("http") === 0 ? url : location.href })
            .catch(function () { /* user cancelled */ });
        } else {
          copyImageText(url.indexOf("http") === 0 ? url : text, share);
        }
      });
      tools.appendChild(share);

      var copy = toolButton("copy", "Copy prompt", "Copy prompt");
      copy.addEventListener("click", function () {
        copyImageText(image.prompt || request.prompt, copy);
      });
      tools.appendChild(copy);

      meta.appendChild(tools);
      card.appendChild(meta);
      return card;
    }

    function runGeneration(overrides) {
      if (state.busy) return;
      var text = (overrides.prompt || prompt.value || "").trim();
      if (!text) {
        progress.textContent = "Describe the image first.";
        prompt.focus();
        return;
      }
      prompt.value = text;
      var request = {
        prompt: text,
        style: state.style,
        size: state.size,
        count: state.count,
        mode: overrides.mode || "create",
        edit_instruction: overrides.editInstruction || ""
      };
      var seedValue = overrides.seed != null ? overrides.seed
        : (seed.value === "" ? null : Number(seed.value));
      if (seedValue != null && !isNaN(seedValue)) {
        request.seed = seedValue;
      }
      state.busy = true;
      generate.disabled = true;
      setTab("mine");
      skeletonCards(request.count);
      var started = Date.now();
      var stages = ["Queued…", "Generating…", "Refining details…",
        "Almost there…"];
      var tick = function () {
        var secs = Math.round((Date.now() - started) / 1000);
        var stage = stages[Math.min(stages.length - 1,
          Math.floor(secs / 8))];
        progress.textContent = stage + " " + secs + "s · " +
          request.count + (request.count === 1 ? " image" : " images") +
          " · " + request.style + " · " + request.size;
      };
      tick();
      var timer = setInterval(tick, 1000);
      fetch("/api/image-generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request)
      }).then(function (res) {
        return res.json().then(function (data) {
          return { ok: res.ok, data: data };
        });
      }).then(function (result) {
        clearInterval(timer);
        state.busy = false;
        generate.disabled = false;
        var data = result.data || {};
        if (!result.ok) {
          renderGallery();
          progress.textContent = data.error ||
            "Image generation failed. Please try again.";
          return;
        }
        var images = data.images || [];
        if (!images.length) {
          renderGallery();
          progress.textContent = data.message ||
            "No image came back. Please try again.";
          return;
        }
        state.images = images.map(function (image) {
          return Object.assign({}, image, {
            prompt: image.prompt || image.title || request.prompt,
            generated: data.generated === true &&
              image.generated !== false && !image.retrieved,
            provider: image.provider || data.provider || "",
            model: image.model || data.model || ""
          });
        }).concat(state.images);
        renderGallery();
        var secs = Math.round((Date.now() - started) / 1000);
        progress.textContent = data.generated
          ? "Done in " + secs + "s · generated by " +
            (data.provider || "VisionMind") +
            (data.model ? " (" + data.model + ")" : "") +
            (data.errors && data.errors.length
              ? " · " + data.errors.length + " of " +
                data.requested_count + " failed"
              : "")
          : (data.message ||
             "Retrieved pictures — existing photos, not AI-generated.");
        var history = loadHistory();
        images.slice().reverse().forEach(function (image) {
          var url = image.url || "";
          history.unshift({
            prompt: image.prompt || image.title || request.prompt,
            style: request.style, size: request.size,
            generated: data.generated === true,
            provider: image.provider || data.provider || "",
            model: image.model || data.model || "",
            ts: Date.now(),
            url: url.length < 400000 ? url : ""
          });
        });
        saveHistory(history);
        renderHistory();
      }).catch(function () {
        clearInterval(timer);
        state.busy = false;
        generate.disabled = false;
        renderGallery();
        progress.textContent =
          "Network error while generating. Please try again.";
      });
    }

    /* ---- Full-screen viewer + edit toolbar (v15.3) ---- */
    var viewer = el("div", "imgviewer");
    viewer.id = "imgviewer";
    viewer.hidden = true;
    viewer.setAttribute("role", "dialog");
    viewer.setAttribute("aria-modal", "true");
    viewer.setAttribute("aria-label", "Image viewer");
    var vbar = el("div", "imgviewer-bar");
    function vBtn(iconName, label, title) {
      var btn = el("button", "imgviewer-btn");
      btn.type = "button";
      btn.title = title || label;
      btn.setAttribute("aria-label", title || label);
      btn.appendChild(icon(iconName));
      if (label) btn.appendChild(el("span", "", label));
      return btn;
    }
    var vClose = vBtn("close", "", "Close viewer (Esc)");
    var vCount = el("span", "imgviewer-count", "");
    vCount.id = "imgviewer-count";
    var vPrev = vBtn("prev", "", "Previous image");
    var vNext = vBtn("next", "", "Next image");
    var vZoomOut = vBtn("zoomOut", "", "Zoom out");
    var vZoomLabel = el("span", "imgviewer-count", "Fit");
    vZoomLabel.id = "imgviewer-zoom";
    var vZoomIn = vBtn("zoomIn", "", "Zoom in");
    var vFit = vBtn("fit", "Fit", "Zoom to fit");
    var vSpacer = el("span", "spacer");
    var vEditToggle = vBtn("edit", "Edit", "Toggle edit toolbar");
    vEditToggle.id = "imgviewer-edit-toggle";
    vEditToggle.setAttribute("aria-pressed", "false");
    var vDownload = el("a", "imgviewer-btn");
    vDownload.id = "imgviewer-download";
    vDownload.download = "knov-image.png";
    vDownload.title = "Download image";
    vDownload.setAttribute("aria-label", "Download image");
    vDownload.appendChild(icon("download"));
    vDownload.appendChild(el("span", "", "Download"));
    var vShare = vBtn("share", "Share", "Share image");
    [vClose, vCount, vPrev, vNext, vZoomOut, vZoomLabel, vZoomIn,
     vFit, vSpacer, vEditToggle, vDownload, vShare]
      .forEach(function (node) { vbar.appendChild(node); });
    viewer.appendChild(vbar);

    var vStage = el("div", "imgviewer-stage");
    vStage.id = "imgviewer-stage";
    var vWrap = el("div", "imgviewer-wrap");
    var vImg = el("img");
    vImg.id = "imgviewer-img";
    vImg.alt = "Image being viewed";
    var vEraseLayer = el("div", "imgviewer-erase");
    vEraseLayer.id = "imgviewer-erase-layer";
    vEraseLayer.hidden = true;
    vWrap.appendChild(vImg);
    vWrap.appendChild(vEraseLayer);
    vStage.appendChild(vWrap);
    viewer.appendChild(vStage);
    var vCaption = el("p", "imgviewer-caption", "");
    vCaption.id = "imgviewer-caption";
    viewer.appendChild(vCaption);

    var editPanel = el("div", "imgedit");
    editPanel.id = "imgedit-panel";
    editPanel.hidden = true;

    var describeRow = el("div", "imgedit-row");
    describeRow.appendChild(el("span", "imgedit-label",
      "Describe edit"));
    var describeInput = el("input");
    describeInput.type = "text";
    describeInput.id = "imgedit-describe";
    describeInput.placeholder = "Change… e.g. make it night, add rain";
    describeInput.setAttribute("aria-label", "Describe the edit");
    var describeGo = vBtn("sparkle", "Apply",
      "Apply described edit with the image provider");
    describeRow.appendChild(describeInput);
    describeRow.appendChild(describeGo);
    editPanel.appendChild(describeRow);
    editPanel.appendChild(el("p", "imgedit-note",
      "Describe-edit regenerates from the prompt with the labelled " +
      "image provider — the original pixels are not sent, so the " +
      "result is a new image, not an exact pixel edit. The tools " +
      "below edit the actual pixels on the WiseNtry server (Pillow)."));

    var bgRow = el("div", "imgedit-row");
    bgRow.appendChild(el("span", "imgedit-label", "Background"));
    var bgBtn = vBtn("scissors", "Remove background",
      "Remove a plain or solid background");
    bgBtn.id = "imgedit-remove-bg";
    bgRow.appendChild(bgBtn);
    bgRow.appendChild(el("span", "imgedit-note",
      "Plain/solid backgrounds only — not AI segmentation."));
    editPanel.appendChild(bgRow);

    var eraseRow = el("div", "imgedit-row");
    eraseRow.appendChild(el("span", "imgedit-label", "Erase"));
    var eraseToggle = vBtn("eraser", "Draw regions",
      "Draw rectangles over areas to erase");
    eraseToggle.id = "imgedit-erase-toggle";
    eraseToggle.setAttribute("aria-pressed", "false");
    var eraseFill = el("select");
    eraseFill.id = "imgedit-erase-fill";
    eraseFill.setAttribute("aria-label", "Erase fill");
    [["blur", "Blur fill"], ["transparent", "Transparent"],
     ["white", "White"], ["black", "Black"],
     ["average", "Average colour"]].forEach(function (pair) {
      var opt = el("option", "", pair[1]);
      opt.value = pair[0];
      eraseFill.appendChild(opt);
    });
    var eraseCount = el("span", "imgviewer-count", "0 regions");
    eraseCount.id = "imgedit-erase-count";
    var eraseClear = vBtn("trash", "Clear", "Clear erase regions");
    var eraseGo = vBtn("check", "Apply erase", "Apply erase");
    eraseGo.id = "imgedit-erase-apply";
    [eraseToggle, eraseFill, eraseCount, eraseClear, eraseGo]
      .forEach(function (node) { eraseRow.appendChild(node); });
    editPanel.appendChild(eraseRow);
    editPanel.appendChild(el("p", "imgedit-note",
      "Erase fills the drawn rectangles; it does not generatively " +
      "inpaint hidden detail."));

    var aspectRow = el("div", "imgedit-row");
    aspectRow.appendChild(el("span", "imgedit-label",
      "Resize aspect"));
    var selectedAspect = "1:1";
    var aspectButtons = {};
    ["1:1", "3:4", "4:3", "16:9", "9:16", "3:2", "2:3"]
      .forEach(function (aspect) {
        var btn = vBtn("resize", aspect,
          "Centre-crop to " + aspect);
        btn.dataset.aspect = aspect;
        btn.setAttribute("aria-pressed",
          String(aspect === selectedAspect));
        btn.addEventListener("click", function () {
          selectedAspect = aspect;
          Object.keys(aspectButtons).forEach(function (key) {
            aspectButtons[key].setAttribute("aria-pressed",
              String(key === aspect));
          });
        });
        aspectButtons[aspect] = btn;
        aspectRow.appendChild(btn);
      });
    var aspectGo = vBtn("check", "Apply resize",
      "Apply aspect resize");
    aspectGo.id = "imgedit-aspect-apply";
    aspectRow.appendChild(aspectGo);
    editPanel.appendChild(aspectRow);

    var geomRow = el("div", "imgedit-row");
    geomRow.appendChild(el("span", "imgedit-label", "Transform"));
    var rotateBtn = vBtn("rotate", "Rotate 90°", "Rotate 90 degrees");
    var flipBtn = vBtn("flip", "Flip", "Flip horizontally");
    geomRow.appendChild(rotateBtn);
    geomRow.appendChild(flipBtn);
    editPanel.appendChild(geomRow);

    var editStatus = el("p", "imgedit-status", "");
    editStatus.id = "imgedit-status";
    editStatus.setAttribute("aria-live", "polite");
    editPanel.appendChild(editStatus);
    viewer.appendChild(editPanel);
    document.body.appendChild(viewer);

    function currentImage() {
      return state.images[state.viewerIndex] || null;
    }
    function applyZoom() {
      var zoom = state.zoom;
      vZoomLabel.textContent = zoom === "fit" ? "Fit" : zoom + "%";
      if (zoom === "fit" || !vImg.naturalWidth) {
        vWrap.classList.remove("zoomed");
        vImg.style.width = "";
        vImg.style.height = "";
      } else {
        vWrap.classList.add("zoomed");
        vImg.style.width =
          Math.round(vImg.naturalWidth * zoom / 100) + "px";
        vImg.style.height = "auto";
      }
    }
    function showViewerImage() {
      var image = currentImage();
      if (!image) return;
      var url = image.url || image.image || image.thumbnail || "";
      vImg.src = url;
      vImg.alt = image.prompt || "Image being viewed";
      vDownload.href = url;
      vCount.textContent = (state.viewerIndex + 1) + " / " +
        state.images.length;
      vPrev.disabled = state.viewerIndex <= 0;
      vNext.disabled =
        state.viewerIndex >= state.images.length - 1;
      var kind = image.edited ? "Edited · Pillow backend"
        : image.uploaded ? "Your upload"
        : image.generated
          ? "Generated · " + (image.provider || "VisionMind") +
            (image.model ? " · " + image.model : "")
          : "Retrieved · not AI-generated";
      vCaption.textContent = kind +
        (image.prompt ? " — " + image.prompt : "");
      state.eraseRegions = [];
      renderEraseRegions();
      if (vImg.complete) applyZoom();
      else vImg.onload = applyZoom;
    }
    function openViewer(index, showEdit) {
      if (!state.images.length) return;
      state.viewerIndex = Math.max(0,
        Math.min(state.images.length - 1, index || 0));
      state.zoom = "fit";
      viewer.hidden = false;
      document.body.style.overflow = "hidden";
      editPanel.hidden = !showEdit;
      vEditToggle.setAttribute("aria-pressed",
        String(!!showEdit));
      editStatus.textContent = "";
      showViewerImage();
      vClose.focus();
    }
    function closeViewer() {
      viewer.hidden = true;
      document.body.style.overflow = "";
      setEraseMode(false);
    }
    vClose.addEventListener("click", closeViewer);
    vPrev.addEventListener("click", function () {
      if (state.viewerIndex > 0) {
        state.viewerIndex -= 1; showViewerImage();
      }
    });
    vNext.addEventListener("click", function () {
      if (state.viewerIndex < state.images.length - 1) {
        state.viewerIndex += 1; showViewerImage();
      }
    });
    var ZOOM_STEPS = [50, 75, 100, 125, 150, 200, 250, 300];
    function stepZoom(dir) {
      var current = state.zoom === "fit" ? 100 : state.zoom;
      var next = dir > 0
        ? ZOOM_STEPS.find(function (z) { return z > current; })
        : ZOOM_STEPS.slice().reverse()
            .find(function (z) { return z < current; });
      state.zoom = next || (dir > 0 ? 300 : 50);
      applyZoom();
    }
    vZoomIn.addEventListener("click", function () { stepZoom(1); });
    vZoomOut.addEventListener("click", function () { stepZoom(-1); });
    vFit.addEventListener("click", function () {
      state.zoom = "fit"; applyZoom();
    });
    vEditToggle.addEventListener("click", function () {
      editPanel.hidden = !editPanel.hidden;
      vEditToggle.setAttribute("aria-pressed",
        String(!editPanel.hidden));
      if (!editPanel.hidden) describeInput.focus();
    });
    vShare.addEventListener("click", function () {
      var image = currentImage();
      if (!image) return;
      var url = image.url || "";
      if (navigator.share) {
        navigator.share({ title: "WiseNtry AI image",
          text: image.prompt || "",
          url: url.indexOf("http") === 0 ? url : location.href })
          .catch(function () { /* user cancelled */ });
      } else {
        copyImageText(url.indexOf("http") === 0 ? url
          : (image.prompt || ""), vShare);
      }
    });
    document.addEventListener("keydown", function (event) {
      if (viewer.hidden) return;
      if (event.key === "Escape") closeViewer();
      else if (event.key === "ArrowLeft") vPrev.click();
      else if (event.key === "ArrowRight") vNext.click();
      else if (event.key === "+" || event.key === "=") stepZoom(1);
      else if (event.key === "-") stepZoom(-1);
      else if (event.key === "0") {
        state.zoom = "fit"; applyZoom();
      }
    });
    /* Drag to pan when zoomed (not while drawing erase regions). */
    var pan = null;
    vStage.addEventListener("pointerdown", function (event) {
      if (state.eraseMode) return;
      pan = { x: event.clientX, y: event.clientY,
        left: vStage.scrollLeft, top: vStage.scrollTop };
    });
    vStage.addEventListener("pointermove", function (event) {
      if (!pan) return;
      vStage.scrollLeft = pan.left - (event.clientX - pan.x);
      vStage.scrollTop = pan.top - (event.clientY - pan.y);
    });
    ["pointerup", "pointercancel"].forEach(function (name) {
      vStage.addEventListener(name, function () { pan = null; });
    });

    function setEraseMode(on) {
      state.eraseMode = on;
      vEraseLayer.hidden = !on;
      eraseToggle.setAttribute("aria-pressed", String(on));
    }
    function renderEraseRegions() {
      vEraseLayer.replaceChildren();
      state.eraseRegions.forEach(function (region) {
        var boxEl = el("div", "imgviewer-region");
        boxEl.style.left = (region.x * 100) + "%";
        boxEl.style.top = (region.y * 100) + "%";
        boxEl.style.width = (region.w * 100) + "%";
        boxEl.style.height = (region.h * 100) + "%";
        vEraseLayer.appendChild(boxEl);
      });
      eraseCount.textContent = state.eraseRegions.length +
        (state.eraseRegions.length === 1 ? " region" : " regions");
    }
    eraseToggle.addEventListener("click", function () {
      setEraseMode(!state.eraseMode);
      if (state.eraseMode) {
        editStatus.textContent =
          "Drag on the image to mark areas to erase.";
      }
    });
    eraseClear.addEventListener("click", function () {
      state.eraseRegions = [];
      renderEraseRegions();
    });
    var drawing = null;
    function layerPoint(event) {
      var rect = vEraseLayer.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(1,
          (event.clientX - rect.left) / rect.width)),
        y: Math.max(0, Math.min(1,
          (event.clientY - rect.top) / rect.height))
      };
    }
    vEraseLayer.addEventListener("pointerdown", function (event) {
      event.preventDefault();
      vEraseLayer.setPointerCapture(event.pointerId);
      drawing = layerPoint(event);
    });
    vEraseLayer.addEventListener("pointermove", function (event) {
      if (!drawing) return;
      var point = layerPoint(event);
      var preview = {
        x: Math.min(drawing.x, point.x),
        y: Math.min(drawing.y, point.y),
        w: Math.abs(point.x - drawing.x),
        h: Math.abs(point.y - drawing.y)
      };
      renderEraseRegions();
      var boxEl = el("div", "imgviewer-region");
      boxEl.style.left = (preview.x * 100) + "%";
      boxEl.style.top = (preview.y * 100) + "%";
      boxEl.style.width = (preview.w * 100) + "%";
      boxEl.style.height = (preview.h * 100) + "%";
      vEraseLayer.appendChild(boxEl);
      drawing.preview = preview;
    });
    vEraseLayer.addEventListener("pointerup", function () {
      if (drawing && drawing.preview &&
          drawing.preview.w > 0.01 && drawing.preview.h > 0.01) {
        state.eraseRegions.push(drawing.preview);
      }
      drawing = null;
      renderEraseRegions();
    });

    function imageDataUrl(image) {
      var url = image.url || "";
      if (url.indexOf("data:") === 0) return Promise.resolve(url);
      return fetch(url).then(function (res) {
        if (!res.ok) throw new Error("fetch failed");
        return res.blob();
      }).then(function (blob) {
        return new Promise(function (resolve, reject) {
          var reader = new FileReader();
          reader.onload = function () {
            resolve(String(reader.result || ""));
          };
          reader.onerror = reject;
          reader.readAsDataURL(blob);
        });
      });
    }
    var editBusy = false;
    function runPixelEdit(operation, extra, label) {
      var image = currentImage();
      if (!image || editBusy) return;
      editBusy = true;
      editStatus.textContent = label + "…";
      imageDataUrl(image).then(function (dataUrl) {
        var payload = Object.assign(
          { operation: operation, image: dataUrl }, extra || {});
        return fetch("/api/image-edit", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
      }).then(function (res) {
        return res.json().then(function (data) {
          return { ok: res.ok, data: data };
        });
      }).then(function (result) {
        editBusy = false;
        var data = result.data || {};
        if (!result.ok || !data.image) {
          editStatus.textContent = data.error ||
            "Edit failed. Please try again.";
          return;
        }
        var edited = {
          url: data.image.url,
          prompt: (image.prompt || "Image") + " · " + operation,
          generated: false, edited: true,
          provider: "Pillow backend"
        };
        state.images.splice(state.viewerIndex, 0, edited);
        renderGallery();
        showViewerImage();
        editStatus.textContent = data.method + ". " + data.note +
          " (" + data.image.width + " x " + data.image.height + ")";
        var history = loadHistory();
        history.unshift({
          prompt: edited.prompt, generated: false, edited: true,
          provider: "Pillow backend", ts: Date.now(),
          url: edited.url.length < 400000 ? edited.url : ""
        });
        saveHistory(history);
        renderHistory();
      }).catch(function () {
        editBusy = false;
        editStatus.textContent =
          "Could not load this image for pixel editing (it may be " +
          "a retrieved photo blocked by its host). Download it, " +
          "then use Upload to edit.";
      });
    }
    bgBtn.addEventListener("click", function () {
      runPixelEdit("remove_background", {}, "Removing background");
    });
    eraseGo.addEventListener("click", function () {
      if (!state.eraseRegions.length) {
        editStatus.textContent =
          "Draw at least one erase region first.";
        setEraseMode(true);
        return;
      }
      runPixelEdit("erase",
        { regions: state.eraseRegions, fill: eraseFill.value },
        "Erasing");
    });
    aspectGo.addEventListener("click", function () {
      runPixelEdit("resize_aspect", { aspect: selectedAspect },
        "Resizing to " + selectedAspect);
    });
    rotateBtn.addEventListener("click", function () {
      runPixelEdit("rotate", { angle: 90 }, "Rotating");
    });
    flipBtn.addEventListener("click", function () {
      runPixelEdit("flip", { direction: "horizontal" }, "Flipping");
    });
    describeGo.addEventListener("click", function () {
      var image = currentImage();
      var instruction = describeInput.value.trim();
      if (!image || !instruction) {
        editStatus.textContent = "Describe the change first.";
        describeInput.focus();
        return;
      }
      closeViewer();
      runGeneration({
        mode: "edit",
        prompt: image.prompt || prompt.value,
        editInstruction: instruction
      });
    });
    renderGallery();


    fetch("/api/health").then(function (res) { return res.json(); })
      .then(function (health) {
        var features = (health && health.features) || {};
        var label = status.querySelector("span:last-child");
        if (features.image_generation) {
          status.classList.remove("off");
          label.textContent = "VisionMind image engine · " +
            (features.image_generation_provider || "configured") +
            (features.image_generation_working_model ||
             features.image_generation_model
              ? " · " + (features.image_generation_working_model ||
                          features.image_generation_model)
              : "") + " · third-party provider, labelled on results";
        } else {
          status.classList.add("off");
          label.textContent = "Image generation is not configured on " +
            "this server yet — results will be retrieved pictures, " +
            "labelled as retrieved, never as generated.";
        }
      }).catch(function () {
        status.querySelector("span:last-child").textContent =
          "VisionMind image engine — provider status unavailable.";
      });
  }

  function openStudio(prefill) {
    if (typeof showView === "function") showView("image");
    var prompt = document.getElementById("imgstudio-prompt");
    if (prompt) {
      if (prefill) prompt.value = prefill;
      setTimeout(function () { prompt.focus(); }, 60);
    }
  }

  function composerPill() {
    var row = document.querySelector(".composer-row");
    if (!row || document.getElementById("imgstudio-pill")) return;
    var pill = el("button", "imgstudio-pill");
    pill.type = "button";
    pill.id = "imgstudio-pill";
    pill.title = "Create image — style, size and count controls";
    pill.setAttribute("aria-label", "Create image");
    pill.setAttribute("aria-pressed", "false");
    pill.appendChild(icon("image"));
    pill.appendChild(el("span", "", "Create image"));
    pill.addEventListener("click", function () {
      var q = document.getElementById("q");
      openStudio(q ? q.value.trim() : "");
    });
    var attach = document.getElementById("attach-btn");
    if (attach && attach.parentNode === row) {
      row.insertBefore(pill, attach.nextSibling);
    } else {
      row.insertBefore(pill, row.firstChild);
    }
    var menu = document.getElementById("attach-menu");
    if (menu && !document.getElementById("imgstudio-menu-item")) {
      var item = el("button", "menu-item");
      item.type = "button";
      item.id = "imgstudio-menu-item";
      item.setAttribute("role", "menuitem");
      item.title = "Create an image with style, size and count controls";
      var miIcon = el("span", "mi-icon");
      miIcon.setAttribute("aria-hidden", "true");
      miIcon.appendChild(icon("image"));
      var texts = el("span");
      texts.appendChild(el("span", "mi-title", "Create image"));
      texts.appendChild(el("span", "mi-sub",
        "VisionMind · style, size, variations"));
      item.appendChild(miIcon);
      item.appendChild(texts);
      item.addEventListener("click", function () {
        menu.hidden = true;
        var q = document.getElementById("q");
        openStudio(q ? q.value.trim() : "");
      });
      menu.insertBefore(item, menu.querySelector(".menu-foot"));
    }
  }

  function mobileNav() {
    var nav = document.querySelector(".mobile-nav");
    if (!nav || nav.querySelector('[data-view="image"]')) return;
    var btn = el("button");
    btn.type = "button";
    btn.dataset.view = "image";
    btn.setAttribute("aria-label", "Images");
    btn.appendChild(icon("image"));
    btn.appendChild(el("span", "", "Images"));
    btn.addEventListener("click", function () { openStudio(""); });
    var tools = nav.querySelector('[data-view="tools"]');
    if (tools) nav.insertBefore(btn, tools);
    else nav.appendChild(btn);
  }

  function init() {
    build();
    composerPill();
    mobileNav();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
</script>
"""
