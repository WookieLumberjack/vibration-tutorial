// The notes' theme (#915): ?theme=<name> (the app passes its own), else the one chosen last, else the system's
// light or dark (notes.css). Carried on to the next page by its links. Served over HTTP (by the running app), the
// page is marked "served", which shows the links back into the app (a goal's Try it and Practice it).
// The sections of `index` (search-index.js) holding every word of `query`, best first: each a page's file, its
// title, the section's id and heading, and a snippet of its text, the words in <mark>, as HTML.
// A word typed as a Greek letter's name finds the letter (zeta: ζ; omega_n: ωn), and any dash any other
// (Craig-Bampton: Craig–Bampton) (N-10). A word found whole counts more than one found starting a longer word (mode
// in model), and that much more than one inside a word (ass in mass) (#950 N3-3): each still finds its section.
var GREEK = {alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", zeta: "ζ", eta: "η", theta: "θ",
             kappa: "κ", lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π", rho: "ρ", sigma: "σ", tau: "τ",
             phi: "φ", chi: "χ", psi: "ψ", omega: "ω"};
function notesSearch(index, query, limit) {
  function fold(text) {
    return text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[\u2010-\u2015\u2212]/g, "-")
      .replace(/ϕ/g, "φ").replace(/ϵ/g, "ε").toLowerCase();
  }
  function escape(text) { return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function greek(word) {
    var m = /^([a-z]+)(?:_(.*))?$/.exec(word);
    return m && GREEK.hasOwnProperty(m[1]) ? GREEK[m[1]] + (m[2] || "") : word;
  }
  function letter(c) { return c !== undefined && /[a-z0-9\u0370-\u03ff]/.test(c); }
  // how `w` sits at `at` in `hay`: 1 a whole word, 0.5 a longer word's start, 0.1 inside a word
  function kind(hay, at, w) {
    return letter(hay[at - 1]) ? 0.1 : letter(hay[at + w.length]) ? 0.5 : 1;
  }
  function best(hay, w) {
    var b = 0;
    for (var at = hay.indexOf(w); at >= 0 && b < 1; at = hay.indexOf(w, at + 1)) b = Math.max(b, kind(hay, at, w));
    return b;
  }
  var words = fold(query).split(/\s+/).filter(function (w) { return w.length > 0; }).map(greek);
  if (!words.length) return [];
  var found = [], phrase = words.join(" ");
  index.forEach(function (page) {
    var title = fold(page[1]);
    page[2].forEach(function (section) {
      var heading = fold(section[1]), text = fold(section[2]), score = 0;
      for (var i = 0; i < words.length; i++) {
        var w = words[i], inHeading = best(heading, w), inTitle = best(title, w), n = 0, seen = 0, at = -1;
        while (seen < 5 && (at = text.indexOf(w, at + 1)) >= 0) { n += kind(text, at, w); seen++; }
        if (!inHeading && !inTitle && !n) return;
        score += 10 * inHeading + 3 * inTitle + n;
      }
      if (words.length > 1) score += (heading.indexOf(phrase) >= 0 ? 20 : 0) + (text.indexOf(phrase) >= 0 ? 8 : 0);
      var raw = section[2], first = text.indexOf(words[0]), from = Math.max(0, first - 60);
      var to = first < 0 ? 140 : first + 100, snippet = raw.slice(first < 0 ? 0 : from, to);
      var folded = fold(snippet), marks = [], marked = "";
      // each word marked where the folded snippet has it (folding keeps a letter a letter, so the places agree)
      if (folded.length === snippet.length) words.forEach(function (w) {
        for (var at = folded.indexOf(w); at >= 0; at = folded.indexOf(w, at + 1))
          for (var j = at; j < at + w.length; j++) marks[j] = true;
      });
      for (var j = 0; j <= snippet.length; j++) {
        if (marks[j] && !marks[j - 1]) marked += "<mark>";
        if (!marks[j] && marks[j - 1]) marked += "</mark>";
        if (j < snippet.length) marked += escape(snippet[j]);
      }
      found.push({file: page[0], title: page[1], id: section[0], heading: section[1], score: score,
                  snippet: (from > 0 && first >= 0 ? "… " : "") + marked + (to < raw.length ? " …" : "")});
    });
  });
  found.sort(function (a, b) { return b.score - a.score; });
  return found.slice(0, limit || 30);
}

if (typeof document !== "undefined") (function () {
  var key = "vib-theme", theme = null;
  if (/^https?:$/.test(location.protocol)) document.documentElement.classList.add("served");

  document.documentElement.classList.add("js");
  try { theme = new URLSearchParams(location.search).get("theme"); } catch (e) {}
  try { if (theme) localStorage.setItem(key, theme); else theme = localStorage.getItem(key); } catch (e) {}
  if (theme) {
    theme = theme.toLowerCase();
    document.documentElement.setAttribute("data-theme", theme);
  }
  // A derivation shows open and can be folded (#915, #950 B8); one folded, and a question's answer (N-14), is
  // opened when a link lands inside it and while the page prints, so a printed page says it.
  function reveal() {
    var target = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1))), opened = false;
    for (var e = target; e; e = e.parentElement) if (e.tagName === "DETAILS" && !e.open) e.open = opened = true;
    if (opened) target.scrollIntoView();
  }
  window.addEventListener("hashchange", reveal);
  var closed = [];
  window.addEventListener("beforeprint", function () {
    var folded = document.querySelectorAll("details.derivation, details.quiz-answer");
    closed = [].filter.call(folded, function (d) { return !d.open; });
    closed.forEach(function (d) { d.open = true; });
  });
  window.addEventListener("afterprint", function () { closed.forEach(function (d) { d.open = false; }); });

  // Check yourself (#915): a choice says whether it's right (and if not, why), a number whether it's within its
  // tolerance; a right answer opens the working. Each says so in words, read out by a screen reader (N-9), not by
  // its color and mark alone.
  document.addEventListener("click", function (e) {
    var b = e.target.closest ? e.target.closest(".quiz-choice") : null;
    if (!b || b.disabled) return;
    var quiz = b.closest(".quiz"), right = b.hasAttribute("data-right"), why = b.parentElement.querySelector(".quiz-why");
    b.classList.add(right ? "right" : "wrong");
    b.setAttribute("aria-label", b.textContent + (right ? ": right" : ": not this one"));
    if (why) why.hidden = false;
    var said = quiz.querySelector(".quiz-said");
    if (said) said.textContent = right ? "Right." : "Not this one" + (why ? ": " + why.textContent : ".");
    if (right) {
      quiz.querySelectorAll(".quiz-choice").forEach(function (c) { c.disabled = true; });
      quiz.querySelector(".quiz-answer").open = true;
    }
  });
  // A goal's Try it and Practice it, served (N-8): asked with fetch, so the page stays put and says what happened
  // beside the link: the app took it, or nothing answered (the app isn't running), or the app didn't know it.
  document.addEventListener("click", function (e) {
    var a = e.target.closest ? e.target.closest("a.app-link") : null;
    if (!a || !document.documentElement.classList.contains("served") || !window.fetch) return;
    e.preventDefault();
    var actions = a.closest(".app-actions") || a.parentElement, said = actions.querySelector(".app-said");
    if (!said) {
      said = document.createElement("span");
      said.className = "app-said"; said.setAttribute("role", "status");
      actions.appendChild(said);
    }
    said.textContent = "Opening in the app…";
    fetch(a.href, {cache: "no-store"}).then(function (r) {
      said.textContent = r.status === 204 ? "Opened in the app."
        : "The app didn't know this one: open the notes again from the app (F1).";
    }, function () {
      said.textContent = "The app isn't answering: start it, then try again.";
    });
  });
  document.addEventListener("submit", function (e) {
    var form = e.target;
    if (!form.classList || !form.classList.contains("quiz-number")) return;
    e.preventDefault();
    var text = form.querySelector("input").value.trim().replace(/\u2212/g, "-").replace(/,/g, ".").replace(/\s/g, "")
      .replace(/[x×*]10\^/, "e");
    var value = text === "" ? NaN : Number(text), answer = Number(form.dataset.answer);
    var verdict = form.querySelector(".quiz-verdict"), quiz = form.closest(".quiz");
    if (!isFinite(value)) { verdict.className = "quiz-verdict"; verdict.textContent = "Type a number."; return; }
    var right = Math.abs(value - answer) <= Number(form.dataset.tolerance) * Math.abs(answer);
    verdict.className = "quiz-verdict " + (right ? "right" : "wrong");
    verdict.textContent = right ? "Right." : "Not quite: try again, or open the answer.";
    if (right) quiz.querySelector(".quiz-answer").open = true;
  });
  document.addEventListener("DOMContentLoaded", function () {
    symbols();
    reveal();
    // The course list: folded on a narrow screen, scrolled to this page on a wide one.
    var course = document.querySelector(".course"), here = document.querySelector('.course [aria-current="page"]');
    if (course && window.matchMedia("(max-width: 1000px)").matches) course.querySelector("details").removeAttribute("open");
    else if (course && here) course.scrollTop = here.offsetTop - course.clientHeight / 3;
    search();
    if (!theme) return;
    document.querySelectorAll("a[href]").forEach(carryTheme);
  });

  function carryTheme(a) {
    if (!theme) return;
    var href = a.getAttribute("href"), at = href.indexOf("#");
    if (!/^[a-z_]+\.html(#|$)/.test(href)) return;
    var page = at < 0 ? href : href.slice(0, at), anchor = at < 0 ? "" : href.slice(at);
    a.setAttribute("href", page + "?theme=" + encodeURIComponent(theme) + anchor);
  }

  // The search box: search-index.js loaded the first time it's used, the results listed as each word is typed,
  // Enter going to the first and Escape clearing it.
  function search() {
    var form = document.querySelector(".search");
    if (!form) return;
    var input = form.querySelector("input"), count = form.querySelector(".search-count"),
        list = form.querySelector(".search-results"), loading = false, timer = null;
    form.hidden = false;
    function load(then) {
      if (window.NOTES_SEARCH) return then();
      if (loading) return;
      loading = true;
      var s = document.createElement("script");
      s.src = "search-index.js";
      s.onload = then;
      s.onerror = function () { count.textContent = "The search's index is missing."; };
      document.head.appendChild(s);
    }
    function show() {
      var query = input.value.trim();
      list.innerHTML = "";
      if (!query) { count.textContent = ""; return; }
      var found = notesSearch(window.NOTES_SEARCH, query, 30);
      count.textContent = found.length ? (found.length === 30 ? "The first 30 sections" : found.length + (found.length === 1 ? " section" : " sections")) : "Nothing found";
      found.forEach(function (f) {
        var li = document.createElement("li"), a = document.createElement("a"), p = document.createElement("p");
        a.setAttribute("href", f.file + (f.id ? "#" + f.id : ""));
        a.innerHTML = (f.heading ? f.heading.replace(/&/g, "&amp;").replace(/</g, "&lt;") + ' <span class="where">· ' : '<span class="where">') + f.title.replace(/&/g, "&amp;").replace(/</g, "&lt;") + "</span>";
        carryTheme(a);
        p.innerHTML = f.snippet;
        li.appendChild(a); li.appendChild(p); list.appendChild(li);
      });
    }
    input.addEventListener("focus", function () { load(function () {}); });
    input.addEventListener("input", function () {
      clearTimeout(timer);
      timer = setTimeout(function () { load(show); }, 120);
    });
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var first = list.querySelector("a");
      if (first) location.href = first.href;
    });
    input.addEventListener("keydown", function (e) {
      if (e.key === "Escape") { input.value = ""; show(); }
    });
  }

  // A symbol's popover (#915): its meaning and units from the page's notation rows, and a link to the glossary.
  // Shown while the pointer is over the symbol or the popover, by a click (a touch), or while the symbol has the
  // keyboard's focus; Escape or a click away closes it. Without the script, its title says it. Tab reaches a
  // symbol's first use in each section (#950 N3-2: each use was a stop, 3,420 over the notes), the rest by pointer.
  function symbols() {
    var data = document.getElementById("symbols");
    if (!data) return;
    var rows = JSON.parse(data.textContent), tip = null, at = null, timer = null;
    function hide() { if (tip) { tip.remove(); tip = null; } if (at) at.removeAttribute("aria-describedby"); at = null; }
    function show(abbr) {
      if (at === abbr) return;
      hide();
      var row = rows[abbr.dataset.sym];
      if (!row) return;
      tip = document.createElement("div");
      tip.className = "sym-tip"; tip.id = "sym-tip"; tip.setAttribute("role", "tooltip");
      var units = row[2] && row[2] !== "–" ? ' <span class="units">(' + row[2] + ")</span>" : "";
      var glossary = "glossary.html" + (theme ? "?theme=" + encodeURIComponent(theme) : "") + "#sym-" + abbr.dataset.sym;
      tip.innerHTML = row[0] + ": " + row[1] + units + '<br><a href="' + glossary + '">In the glossary</a>';
      document.body.appendChild(tip);
      var r = abbr.getBoundingClientRect(), w = tip.offsetWidth, room = document.documentElement.clientWidth;
      tip.style.left = (window.scrollX + Math.max(8, Math.min(r.left, room - w - 8))) + "px";
      tip.style.top = (window.scrollY + r.bottom + 6) + "px";
      tip.addEventListener("mouseenter", function () { clearTimeout(timer); });
      tip.addEventListener("mouseleave", later);
      at = abbr;
      abbr.setAttribute("aria-describedby", "sym-tip");
    }
    function later() { clearTimeout(timer); timer = setTimeout(hide, 250); }
    var seen = {};
    document.querySelectorAll("h2, abbr.sym").forEach(function (abbr) {
      if (abbr.tagName === "H2") { seen = {}; return; } // a new section
      abbr.removeAttribute("title"); // the popover says it
      if (!seen[abbr.dataset.sym]) abbr.tabIndex = 0;
      seen[abbr.dataset.sym] = true;
      abbr.addEventListener("focus", function () { clearTimeout(timer); show(abbr); });
      abbr.addEventListener("blur", function (e) { if (!(tip && tip.contains(e.relatedTarget))) later(); });
      abbr.addEventListener("mouseenter", function () { clearTimeout(timer); show(abbr); });
      abbr.addEventListener("mouseleave", later);
      abbr.addEventListener("click", function (e) { e.stopPropagation(); if (at === abbr) hide(); else show(abbr); });
    });
    document.addEventListener("click", function (e) { if (tip && !tip.contains(e.target)) hide(); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") hide(); });
  }
})();
