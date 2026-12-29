// The exported notes driven in a headless browser (#950 B4, T-6): loaded into a copy of a page by `tests/main.rs`'
// `the_notes_run_in_a_browser`, which reads what this writes into <pre id="smoke"> from the browser's DOM. Each
// line "ok <what>" or "FAIL <what>".
window.addEventListener("load", function () {
  var out = [];
  function ok(cond, what) { out.push((cond ? "ok " : "FAIL ") + what); }
  function finish() {
    var pre = document.createElement("pre");
    pre.id = "smoke";
    pre.textContent = out.join("\n");
    document.body.appendChild(pre);
  }
  try {
    ok(document.documentElement.getAttribute("data-theme") === "dark", "the theme from ?theme=dark");
    ok(document.querySelectorAll(".eq .katex").length > 3, "display equations typeset by KaTeX");
    ok(document.querySelectorAll(".m .katex").length > 10, "inline maths typeset by KaTeX");
    ok(document.querySelectorAll(".katex-error").length === 0, "no equation KaTeX refused");

    var choices = document.querySelector(".quiz-choices"), quiz = choices.closest(".quiz");
    var wrong = choices.querySelector(".quiz-choice:not([data-right])");
    var right = choices.querySelector(".quiz-choice[data-right]");
    var said = quiz.querySelector(".quiz-said");
    wrong.click();
    ok(wrong.classList.contains("wrong") && /^Not this one/.test(said.textContent), "a wrong choice says so in words");
    ok(!quiz.querySelector(".quiz-answer").open, "and leaves the answer folded");
    right.click();
    ok(right.classList.contains("right") && said.textContent === "Right.", "the right choice says so");
    ok(quiz.querySelector(".quiz-answer").open && wrong.disabled, "and opens the answer, the choices done");

    var form = document.querySelector(".quiz-number");
    if (form) {
      form.querySelector("input").value = form.dataset.answer;
      form.dispatchEvent(new Event("submit", {cancelable: true, bubbles: true}));
      ok(form.querySelector(".quiz-verdict").textContent === "Right.", "a number within its tolerance is right");
    }

    var folded = document.querySelectorAll("details.quiz-answer:not([open]), details.derivation:not([open])").length;
    window.dispatchEvent(new Event("beforeprint"));
    ok(folded > 0 && document.querySelectorAll("details.quiz-answer:not([open])").length === 0, "printing opens the answers");
    window.dispatchEvent(new Event("afterprint"));
    ok(document.querySelectorAll("details.quiz-answer:not([open]), details.derivation:not([open])").length === folded,
       "and folds them again after");

    var symbol = document.querySelector("abbr.sym");
    symbol.focus();
    var tip = document.querySelector(".sym-tip");
    ok(symbol.tabIndex === 0 && tip && /glossary\.html/.test(tip.innerHTML), "a symbol's popover on keyboard focus");
    var seen = {}, section = 0, firsts = 0, uses = 0, right = true;
    document.querySelectorAll("h2, abbr.sym").forEach(function (e) {
      if (e.tagName === "H2") { section++; return; }
      var key = section + " " + e.dataset.sym, first = !seen[key];
      seen[key] = true;
      uses++;
      if (first) firsts++;
      if ((e.tabIndex === 0) !== first) right = false;
    });
    ok(right && firsts < uses, "Tab reaches a symbol's first use in each section only (" + firsts + " of " + uses + ")");

    var input = document.querySelector(".search input"), list = document.querySelector(".search-results");
    input.value = "transmissibility";
    input.dispatchEvent(new Event("input"));
    setTimeout(function () {
      var first = list.querySelector("a");
      var href = first ? first.getAttribute("href") : "";
      ok(/^isolation_page\.html\?theme=dark#/.test(href), "search finds a page's section, the theme carried (" + href + ")");
      ok(list.querySelector("mark") !== null, "and marks the word");
      input.value = "zeta";
      input.dispatchEvent(new Event("input"));
      setTimeout(function () {
        ok(list.children.length > 0, "search finds a Greek letter by its name");
        finish();
      }, 1000);
    }, 2000);
  } catch (e) {
    ok(false, "threw: " + e);
    finish();
  }
});
