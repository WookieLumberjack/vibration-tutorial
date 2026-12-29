// An exported page in a narrow headless window (#950 N3-1), run by `tests/main.rs`'
// `the_notation_tables_fit_a_narrow_window`, which reads what this writes into <pre id="smoke">: each line
// "ok <what>" or "FAIL <what>".
window.addEventListener("load", function () {
  // after KaTeX, which typesets on the deferred script's load
  setTimeout(function () {
    var out = [];
    function ok(cond, what) { out.push((cond ? "ok " : "FAIL ") + what); }
    var tables = Array.prototype.filter.call(document.querySelectorAll("table"), function (t) {
      var c = t.querySelector("caption");
      return c && /^Each symbol on this page/.test(c.textContent);
    });
    ok(tables.length > 0, "a notation table, with its symbols typeset (" + document.querySelectorAll("table .m .katex").length + ")");
    tables.forEach(function (t, i) {
      var over = t.getBoundingClientRect().right - t.parentElement.getBoundingClientRect().right;
      ok(over <= 1, "notation table " + (i + 1) + " fits its column (" + Math.round(over) + " px over)");
    });
    var wide = document.documentElement.scrollWidth - window.innerWidth;
    ok(wide <= 0, "the page doesn't scroll sideways (" + wide + " px)");
    var pre = document.createElement("pre");
    pre.id = "smoke";
    pre.textContent = out.join("\n");
    document.body.appendChild(pre);
  }, 1500);
});
