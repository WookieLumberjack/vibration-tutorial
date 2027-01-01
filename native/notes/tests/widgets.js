// The widgets' loader on a page served over HTTP (widgets.rs): vib-widgets' WebAssembly loads, its version is
// the workspace's, and a figure whose widget doesn't exist keeps its static SVG.
const out = document.getElementById("smoke");
const say = (line) => { out.textContent += line + "\n"; };
let tries = 0;
(function wait() {
  const version = document.documentElement.dataset.widgets;
  if (!version && tries++ < 100) return setTimeout(wait, 50);
  say(version ? `ok loaded ${version}` : "FAIL the WebAssembly never loaded");
  const kept = document.querySelector('svg[data-widget="no-such-widget"] text');
  say(kept && kept.textContent === "static" ? "ok fallback kept" : "FAIL the fallback went");
  say("done");
})();
