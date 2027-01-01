// The Single oscillator's response map, live on its notes page (widgets.rs): the static figure is replaced,
// the readout says what vib-widgets' tests check, and moving ζ moves it.
const out = document.getElementById("smoke") || document.body.appendChild(Object.assign(document.createElement("pre"), { id: "smoke" }));
const say = (line) => { out.textContent += line + "\n"; };
let tries = 0;
(function wait() {
  const root = document.querySelector(".widget");
  if (!root && tries++ < 100) return setTimeout(wait, 50);
  if (!root) { say("FAIL the widget never mounted"); say("done"); return; }
  say(document.querySelector("svg[data-widget]") ? "FAIL the static figure stayed too" : "ok the static figure replaced");
  const readout = root.querySelector(".widget-readout").textContent;
  say(readout.includes("band 0.419 ωₙ, against 2ζ = 0.400") ? "ok readout at 0.2" : `FAIL readout: ${readout}`);
  const input = root.querySelector("input[type=range]");
  say(input.getAttribute("aria-label") === "Damping ratio ζ" ? "ok the slider is named" : "FAIL the slider has no name");
  input.value = 8; // the stops' 0.05 (widgets/js/response-map.js' ZETAS)
  input.dispatchEvent(new Event("input"));
  const moved = root.querySelector(".widget-readout").textContent;
  say(moved.includes("band 0.100 ωₙ, against 2ζ = 0.100") ? "ok readout at 0.05" : `FAIL after moving: ${moved}`);
  say(root.closest("figure") && root.closest("figure").querySelector("figcaption") ? "ok caption kept" : "FAIL no caption");
  say("done");
})();
