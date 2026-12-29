// Every exported page in a headless browser (#950 N3-6), run by `tests/main.rs`' `every_page_runs_in_a_browser` on a
// copy of the index: each page the index links to is loaded in turn into a frame and checked once it has loaded
// (KaTeX typesets on its deferred script's load, before the frame's): notes.js ran (the theme, and the symbols'
// popovers where the page has symbols), and every equation typeset. What it finds goes into <pre id="smoke">, a
// line a check: "ok <page>: <what>" or "FAIL <page>: <what>". `smoke.js` drives one page's quiz, popover and search.
window.addEventListener("load", function () {
  var out = [], pages = [];
  document.querySelectorAll("a[href]").forEach(function (a) {
    var file = a.getAttribute("href").split(/[?#]/)[0];
    if (/^[a-z_]+\.html$/.test(file) && file !== "index.html" && pages.indexOf(file) < 0) pages.push(file);
  });
  function finish() {
    var pre = document.createElement("pre");
    pre.id = "smoke";
    pre.textContent = out.join("\n");
    document.body.appendChild(pre);
  }
  var frame = document.createElement("iframe");
  frame.style.width = "1000px"; frame.style.height = "800px";
  document.body.appendChild(frame);
  var at = 0;
  function next() {
    if (at >= pages.length) { out.push("pages " + pages.length); finish(); return; }
    frame.src = pages[at] + "?theme=dark";
  }
  frame.addEventListener("load", function () {
    var name = pages[at];
    function ok(cond, what) { out.push((cond ? "ok " : "FAIL ") + name + ": " + what); }
    try {
      var doc = frame.contentDocument;
      ok(doc.documentElement.getAttribute("data-theme") === "dark", "notes.js ran (the theme from ?theme=dark)");
      var tex = doc.querySelectorAll("[data-tex]"), bare = [];
      tex.forEach(function (e) { if (!e.querySelector(".katex")) bare.push(e.dataset.tex); });
      ok(bare.length === 0 && doc.querySelectorAll(".katex-error").length === 0,
         "every equation typeset (" + tex.length + ")" + (bare.length ? ", not: " + bare.slice(0, 3).join(" | ") : ""));
      var symbol = doc.querySelector("abbr.sym");
      ok(!symbol || (symbol.tabIndex === 0 && !symbol.hasAttribute("title")), "the symbols' popovers set up");
    } catch (e) {
      ok(false, "threw: " + e);
    }
    at++;
    next();
  });
  next();
});
