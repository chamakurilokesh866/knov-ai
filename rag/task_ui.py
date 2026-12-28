"""Clean chat UI + server task actions snippet (v15.4).

ChatGPT-look, features hidden: the default screen is just the
sidebar (New chat, Images, Library, More), grouped chats, a
centred greeting and the pill composer.  Everything else — 166
tools, studios, templates, projects, settings, training — lives
behind the sidebar "More" toggle and the composer "+" menu, and
the server chooses the task from the prompt.

Task flow in chat: assistant message carries action buttons
(Add files / Start / Cancel) from the server task state; files
are sent to /api/task/files, confirmation to /api/task/confirm,
and the result returns in chat with a download button.  OCR uses
Tesseract.js with language data for the WiseNtry languages
Tesseract actually trains (see rag/taskflow.py honesty split)
(eng+deu+hin+tel+tam+kan+mal+mar+ben+guj+pan+ori+urd+asm+san);
extracted text goes to the server for cleaning/PDF.

SVG icons only, no emojis.  All text via textContent.
"""

TASK_UI_SNIPPET = r"""
<style>
/* v15.4 clean ChatGPT-look: features hidden behind More / + */
.sidebar .dash-nav [data-view="home"],
.sidebar .dash-nav [data-view="documents"],
.sidebar .dash-nav [data-view="templates"],
.sidebar .dash-nav [data-view="projects"],
.sidebar .dash-nav [data-view="tools"],
.sidebar .dash-nav [data-view="settings"],
.sidebar .dash-nav[aria-label="Studios"],
#section-documents,#section-cv,#section-knowledge,
#section-answers,#section-ai,.usage-card,.footnote,
#view-all-history{display:none!important}
body.wisentry-more .sidebar .dash-nav [data-view="home"],
body.wisentry-more .sidebar .dash-nav [data-view="documents"],
body.wisentry-more .sidebar .dash-nav [data-view="templates"],
body.wisentry-more .sidebar .dash-nav [data-view="projects"],
body.wisentry-more .sidebar .dash-nav [data-view="tools"],
body.wisentry-more .sidebar .dash-nav [data-view="settings"]{display:flex!important}
body.wisentry-more .sidebar .dash-nav[aria-label="Studios"]{display:block!important}
body.wisentry-more #section-documents,body.wisentry-more #section-cv,
body.wisentry-more #section-knowledge,body.wisentry-more #section-answers,
body.wisentry-more #section-ai,body.wisentry-more .usage-card{display:block!important}
body.wisentry-more .footnote{display:block!important}
body.wisentry-more #view-all-history{display:flex!important}
#wisentry-more-btn{width:100%;text-align:left}
.empty .cards,.empty .chips-label{display:none!important}
.empty .chips .chip:nth-child(n+5){display:none!important}
.profile{gap:8px}.profile-main{min-width:0;flex:1}
.profile-main strong,.profile-main small{display:block;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
.empty>p{display:none!important}
.empty{margin-top:18vh}
#right-panel-toggle{display:none!important}
.top-agent-sub{display:none!important}
.task-actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.task-actions button{display:inline-flex;align-items:center;gap:7px;
  min-height:42px;padding:9px 16px;border-radius:999px;font:inherit;
  font-size:14px;font-weight:600;cursor:pointer;
  border:1px solid var(--line);background:transparent;color:var(--ink)}
.task-actions button:hover{background:rgba(255,255,255,.07)}
body.light .task-actions button:hover{background:rgba(0,0,0,.05)}
.task-actions button.primary{background:var(--ink);color:var(--bg);
  border-color:transparent}
.task-actions button:disabled{opacity:.55;cursor:wait}
.task-files-note{font-size:12.5px;color:var(--muted);margin-top:8px}
/* Task messages stay clean like ChatGPT: no trust panel, meta
   badges or generic follow-up chips — just the message, the
   download and the task actions. */
.msg.task-msg .trust-panel,.msg.task-msg .meta,
.msg.task-msg .followups,.msg.task-msg .feedback-reasons{display:none!important}
.msg.task-msg .answer-actions{opacity:1!important}
@media(max-width:860px){
  .empty{margin-top:10vh}
  .mobile-nav [data-view="home"],.mobile-nav [data-view="documents"],
  .mobile-nav [data-view="tools"],.mobile-nav [data-view="settings"]{
    display:none!important}
}
</style>
<script>
(function () {
  "use strict";
  var OCR_LANGS = "eng+deu+hin+tel+tam+kan+mal+mar+ben+guj+pan+ori+urd+asm+san+nep+snd";
  var pendingTask = null;

  function byId(id) { return document.getElementById(id); }
  function mk(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function svgIcon(name) {
    if (typeof iconEl === "function") return iconEl(name);
    return mk("span");
  }

  /* ---- sidebar: New chat / Images / Library / More ---- */
  function cleanSidebar() {
    var navs = document.querySelectorAll(".sidebar .dash-nav");
    if (!navs.length || byId("wisentry-more-btn")) return;
    var more = mk("button", "nav-btn");
    more.type = "button";
    more.id = "wisentry-more-btn";
    more.setAttribute("aria-expanded", "false");
    more.title = "Tools, studios, templates, projects and settings";
    var ico = mk("span", "nav-ico");
    ico.setAttribute("aria-hidden", "true");
    ico.appendChild(svgIcon("chev"));
    more.appendChild(ico);
    more.appendChild(document.createTextNode("More"));
    more.addEventListener("click", function () {
      var open = document.body.classList.toggle("wisentry-more");
      more.setAttribute("aria-expanded", String(open));
      more.lastChild.textContent = open ? "Less" : "More";
    });
    navs[0].appendChild(more);
    /* Images entry (ChatGPT pattern), opens Image Studio. */
    if (!navs[0].querySelector('[data-view="image"]')) {
      var img = mk("button", "nav-btn");
      img.type = "button";
      img.dataset.view = "image";
      img.setAttribute("aria-label", "Images");
      var iico = mk("span", "nav-ico");
      iico.setAttribute("aria-hidden", "true");
      iico.appendChild(svgIcon("image"));
      img.appendChild(iico);
      img.appendChild(document.createTextNode("Images"));
      img.addEventListener("click", function () {
        if (typeof showView === "function") showView("image");
      });
      var lib = navs[0].querySelector('[data-view="knowledge"]');
      if (lib) navs[0].insertBefore(img, lib);
      else navs[0].appendChild(img);
    }
  }

  /* ---- composer + menu: hidden capabilities ---- */
  function menuItem(menu, icon, title, sub, onClick) {
    var item = mk("button", "menu-item");
    item.type = "button";
    item.setAttribute("role", "menuitem");
    var mi = mk("span", "mi-icon");
    mi.setAttribute("aria-hidden", "true");
    mi.appendChild(svgIcon(icon));
    var texts = mk("span");
    texts.appendChild(mk("span", "mi-title", title));
    texts.appendChild(mk("span", "mi-sub", sub));
    item.appendChild(mi);
    item.appendChild(texts);
    item.addEventListener("click", function () {
      menu.hidden = true;
      onClick();
    });
    var foot = menu.querySelector(".menu-foot");
    if (foot) menu.insertBefore(item, foot);
    else menu.appendChild(item);
    return item;
  }
  function fillPrompt(text) {
    var q = byId("q");
    if (!q) return;
    if (typeof showView === "function") showView("chat");
    q.value = text;
    q.dispatchEvent(new Event("input", { bubbles: true }));
    q.focus();
  }
  function cleanAttachMenu() {
    var menu = byId("attach-menu");
    if (!menu || byId("wisentry-menu-tools")) return;
    var tools = menuItem(menu, "tool", "Tools",
      "166 backend tools: PDF, image, data, code, finance",
      function () { if (typeof showView === "function") showView("tools"); });
    tools.id = "wisentry-menu-tools";
    menuItem(menu, "book", "Make PDF from images",
      "Send images, confirm, get the PDF in chat",
      function () { fillPrompt("I need a PDF with my images"); });
    menuItem(menu, "search", "OCR any language",
      "Telugu, Hindi, German, English and more",
      function () { fillPrompt("OCR this image"); });
    menuItem(menu, "compass", "Deep research",
      "Evidence, comparisons, cited sources",
      function () { if (typeof showView === "function") showView("research"); });
    menuItem(menu, "code", "Code studio",
      "Write, debug and explain code",
      function () { if (typeof showView === "function") showView("code"); });
    var foot = menu.querySelector(".menu-foot");
    if (foot) foot.textContent =
      "Or just tell WiseNtry what you want — the server picks the " +
      "tool, asks for files, confirms, then does it. Drag & drop " +
      "works anywhere.";
  }

  /* ---- OCR: Tesseract-trained WiseNtry languages ---- */
  function installOcr() {
    if (typeof ocrImage !== "function" || ocrImage.__wisentryAllLangs) return;
    var allLangs = async function (image, label) {
      if (typeof uploadStatus === "function")
        uploadStatus("Loading OCR engine (Telugu, Hindi, " +
          "Tamil, Kannada, Malayalam, Bengali, Gujarati, " +
          "Punjabi, Odia, Urdu, Nepali, Sindhi, German, " +
          "English + same-script fallbacks)… first use " +
          "downloads it.");
      await loadScript(
        "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js");
      var worker = await Tesseract.createWorker(OCR_LANGS, 1, {
        logger: function (m) {
          if (m.status === "recognizing text") {
            if (typeof setProgress === "function")
              setProgress(Math.round(m.progress * 100));
            if (typeof uploadStatus === "function")
              uploadStatus("OCR " + label + "… " +
                Math.round(m.progress * 100) + "%");
          }
        }
      });
      try {
        var result = await worker.recognize(image);
        return (result.data.text || "").trim();
      } finally {
        await worker.terminate();
        if (typeof setProgress === "function") setProgress(null);
      }
    };
    allLangs.__wisentryAllLangs = true;
    ocrImage = allLangs;
  }

  /* ---- task actions in chat ---- */
  function postJson(path, payload) {
    return fetch(path, {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json",
                 "X-WiseNtry-Request": "1" },
      body: JSON.stringify(payload)
    }).then(function (res) {
      return res.json().then(function (data) {
        if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
        return data;
      });
    });
  }
  function renderAssistant(data) {
    var shell = botShell();
    chatInner.appendChild(shell.box);
    finalizeBot(shell, data, "", null);
    if (typeof scrollChat === "function") scrollChat();
  }
  function taskButton(label, icon, primary, onClick) {
    var b = mk("button", primary ? "primary" : "");
    b.type = "button";
    b.appendChild(svgIcon(icon));
    b.appendChild(mk("span", "", label));
    b.addEventListener("click", function () { onClick(b); });
    return b;
  }
  function renderTaskActions(shell, data) {
    if (!data || !data.task) return;
    if (shell.box) shell.box.classList.add("task-msg");
    var task = data.task;
    if (task.state === "awaiting_files" ||
        task.state === "awaiting_confirmation") {
      pendingTask = task;
    } else if (pendingTask && pendingTask.id === task.id) {
      pendingTask = null;
    }
    if (!task.actions || !task.actions.length) return;
    var col = shell.col || shell.box;
    var row = mk("div", "task-actions");
    row.setAttribute("aria-label", "Task actions");
    task.actions.forEach(function (action) {
      if (action === "add_files") {
        row.appendChild(taskButton("Add files", "paperclip", false,
          function () { pickTaskFiles(task); }));
      } else if (action === "start") {
        row.appendChild(taskButton("Start", "check", true,
          function (btn) {
            btn.disabled = true;
            postJson("/api/task/confirm", {
              session_id: sessionId, task_id: task.id, confirm: true
            }).then(renderAssistant).catch(function (e) {
              btn.disabled = false;
              toast(e.message || "Could not start.", false);
            });
          }));
      } else if (action === "cancel") {
        row.appendChild(taskButton("Cancel", "x", false,
          function (btn) {
            btn.disabled = true;
            postJson("/api/task/confirm", {
              session_id: sessionId, task_id: task.id, confirm: false
            }).then(renderAssistant).catch(function (e) {
              btn.disabled = false;
              toast(e.message || "Could not cancel.", false);
            });
          }));
      }
    });
    col.appendChild(row);
    if (task.files && task.files.length) {
      col.appendChild(mk("p", "task-files-note",
        task.files.map(function (f) { return f.filename; }).join(", ")));
    }
  }
  function installFinalizeHook() {
    if (typeof finalizeBot !== "function" || finalizeBot.__wisentryTask) return;
    var orig = finalizeBot;
    var wrapped = function (shell, data, question, sourceOverride) {
      orig(shell, data, question, sourceOverride);
      try { renderTaskActions(shell, data); } catch (e) {}
    };
    wrapped.__wisentryTask = true;
    finalizeBot = wrapped;
  }

  /* ---- sending files to the pending task ---- */
  var taskFileInput = null;
  function pickTaskFiles(task) {
    pendingTask = task;
    if (!taskFileInput) {
      taskFileInput = mk("input");
      taskFileInput.type = "file";
      taskFileInput.multiple = true;
      taskFileInput.hidden = true;
      taskFileInput.accept =
        ".pdf,.docx,.txt,.md,.csv,.json,.jsonl,.xlsx,.zip," +
        "image/*";
      document.body.appendChild(taskFileInput);
      taskFileInput.addEventListener("change", function () {
        var files = Array.prototype.slice.call(taskFileInput.files);
        taskFileInput.value = "";
        if (files.length && pendingTask)
          sendTaskFiles(pendingTask, files);
      });
    }
    taskFileInput.click();
  }
  async function sendTaskFiles(task, files) {
    try {
      var payload = { session_id: sessionId, task_id: task.id,
                      files: [] };
      for (var i = 0; i < files.length; i++) {
        var file = files[i];
        if (file.size > 10 * 1024 * 1024) {
          toast(file.name + " is too large (max 10 MB).", false);
          continue;
        }
        if (task.tool_id === "ocr_extract" &&
            /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i.test(file.name)) {
          var text = await ocrImage(file, file.name);
          if (!text) throw new Error(
            "OCR found no text in " + file.name +
            ". Try a clearer image.");
          payload.ocr_text = (payload.ocr_text || "") + "\n\n" + text;
        } else {
          payload.files.push({
            filename: file.name,
            content_base64: await fileToBase64(file)
          });
        }
      }
      var data = await postJson("/api/task/files", payload);
      renderAssistant(data);
    } catch (e) {
      toast(e.message || "Could not send the files.", false);
    }
  }
  function installHandleFileHook() {
    if (typeof handleFile !== "function" || handleFile.__wisentryTask) return;
    var orig = handleFile;
    var wrapped = async function (file) {
      if (pendingTask && pendingTask.state === "awaiting_files") {
        return sendTaskFiles(pendingTask, [file]);
      }
      return orig(file);
    };
    wrapped.__wisentryTask = true;
    handleFile = wrapped;
    var input = byId("file");
    if (input) input.multiple = true;
  }

  function init() {
    cleanSidebar();
    cleanAttachMenu();
    installOcr();
    installFinalizeHook();
    installHandleFileHook();
    var q = byId("q");
    if (q) q.placeholder = "Ask anything";
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
</script>
"""
