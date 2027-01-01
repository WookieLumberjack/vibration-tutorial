// The Single oscillator's response over the s-plane (#950 B8): vib-widgets' ResponseMap works out every number
// (the shading's levels, the slice, the poles, the half-power band and circle, the readout); this only lays them
// out in pixels and paints them in the notes' theme colors. Mounted by widgets.js in place of the static figure.

const W = 560, H = 330;
const MAP = { x0: 52, x1: 332, y0: 16, y1: 296 };
const S0 = -1.5, S1 = 0.5, WMAX = 1.6; // σ/ωₙ across, ω/ωₙ up
const FRF = { x0: 352, x1: 540 };
const A0 = 0.1, A1 = 100; // |H|k across the response panel, log
const GRID = 160, BANDS = 14, SLICE = 241;

const sx = (s) => MAP.x0 + ((s - S0) / (S1 - S0)) * (MAP.x1 - MAP.x0);
const wy = (w) => MAP.y0 + ((WMAX - w) / (2 * WMAX)) * (MAP.y1 - MAP.y0);
const ax = (a) => FRF.x0 + (Math.log10(Math.min(Math.max(a, A0), A1) / A0) / Math.log10(A1 / A0)) * (FRF.x1 - FRF.x0);
const minus = (v) => String(v).replace("-", "−");
// the slider's stops, each a round ζ: 1, 1.2, 1.5, 2, 2.5 … 9 a decade, 0.01 to 1.5
const STEPS = [1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9];
const ZETAS = [0.01, 0.1].flatMap((d) => STEPS.map((m) => +(m * d).toPrecision(2))).concat([1, 1.2, 1.5]);

const NS = "http://www.w3.org/2000/svg";
function el(name, attrs, text) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

// a theme color as [r, g, b]: any CSS color, read back from a probe the browser resolves
function rgb(probe, variable) {
  probe.style.color = `var(${variable})`;
  const m = getComputedStyle(probe).color.match(/\d+(\.\d+)?/g) || ["0", "0", "0"];
  return m.slice(0, 3).map(Number);
}

export function mount(fallback, rust) {
  const root = document.createElement("div");
  root.className = "widget";
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img" });
  const canvas = Object.assign(document.createElement("canvas"), { width: GRID, height: GRID });
  const map = el("image", { x: MAP.x0, y: MAP.y0, width: MAP.x1 - MAP.x0, height: MAP.y1 - MAP.y0,
    preserveAspectRatio: "none" });
  const layer = el("g", {});
  svg.append(map, layer);

  const muted = "var(--muted)", faint = "var(--faint)", text = "var(--page-text)", slice = "var(--mass-1)";
  const label = (x, y, s, attrs = {}) => svg.append(el("text", { x, y, fill: muted, "font-size": 12, ...attrs }, s));
  for (const w of [-1, 0, 1]) label(MAP.x0 - 6, wy(w) + 4, minus(w), { "text-anchor": "end" });
  for (const s of [-1, 0]) label(sx(s), MAP.y1 + 15, minus(s), { "text-anchor": "middle" });
  for (const a of [0.1, 1, 10, 100]) {
    svg.append(el("line", { x1: ax(a), x2: ax(a), y1: MAP.y0, y2: MAP.y1, stroke: faint }));
    label(ax(a), MAP.y1 + 15, String(a), { "text-anchor": "middle" });
  }
  label((MAP.x0 + MAP.x1) / 2, H - 4, "decay, σ/ωₙ", { "text-anchor": "middle", fill: text, "font-size": 13 });
  label((FRF.x0 + FRF.x1) / 2, H - 4, "|H|k along s = iΩ", { "text-anchor": "middle", fill: text, "font-size": 13 });
  const mid = (MAP.y0 + MAP.y1) / 2;
  label(14, mid, "frequency, ω/ωₙ", { "text-anchor": "middle", fill: text, "font-size": 13, transform: `rotate(-90 14 ${mid})` });
  svg.append(el("line", { x1: MAP.x0, x2: MAP.x1, y1: wy(0), y2: wy(0), stroke: faint }));
  svg.append(el("rect", { x: MAP.x0, y: MAP.y0, width: MAP.x1 - MAP.x0, height: MAP.y1 - MAP.y0, fill: "none", stroke: faint }));
  svg.append(el("line", { x1: sx(0), x2: sx(0), y1: MAP.y0, y2: MAP.y1, stroke: slice, "stroke-width": 2.5 }));
  svg.append(el("text", { x: sx(0) + 5, y: MAP.y0 + 13, fill: slice, "font-size": 12 }, "s = iΩ"));

  const input = Object.assign(document.createElement("input"), { type: "range", min: 0, max: ZETAS.length - 1, step: 1 });
  input.value = ZETAS.indexOf(0.2);
  input.setAttribute("aria-label", "Damping ratio ζ");
  const shown = document.createElement("output");
  const control = document.createElement("label");
  control.className = "widget-control";
  control.append("Damping ratio ζ ", input, " ", shown);
  const readout = document.createElement("p");
  readout.className = "widget-readout";
  readout.setAttribute("aria-live", "polite");
  const probe = document.createElement("span");
  probe.hidden = true;

  function draw() {
    const m = new rust.ResponseMap(ZETAS[+input.value]);
    try {
      shown.textContent = m.zeta_text();
      // the shading: each band a step from the background toward the first mass color, darkest at the poles
      const bg = rgb(probe, "--page-background"), ink = rgb(probe, "--mass-0");
      const levels = m.levels(S0, S1, WMAX, GRID, GRID, BANDS);
      const img = canvas.getContext("2d").createImageData(GRID, GRID);
      levels.forEach((level, i) => {
        const a = 0.06 + 0.9 * Math.pow(level / (BANDS - 1), 1.5);
        for (let c = 0; c < 3; c++) img.data[4 * i + c] = Math.round(bg[c] + a * (ink[c] - bg[c]));
        img.data[4 * i + 3] = 255;
      });
      canvas.getContext("2d").putImageData(img, 0, 0);
      map.setAttribute("href", canvas.toDataURL());
      layer.replaceChildren();
      const gains = m.slice(WMAX, SLICE);
      const d = [...gains].map((g, j) => `${j ? "L" : "M"}${ax(g).toFixed(1)},${wy(-WMAX + (j / (SLICE - 1)) * 2 * WMAX).toFixed(1)}`);
      layer.append(el("path", { d: d.join(""), fill: "none", stroke: slice, "stroke-width": 2 }));
      const p = m.poles();
      const r = m.circle_radius();
      if (r > 0) {
        const cx = sx(p[0]), cy = wy(p[1]);
        layer.append(el("ellipse", { cx, cy, rx: (r / (S1 - S0)) * (MAP.x1 - MAP.x0), ry: (r / (2 * WMAX)) * (MAP.y1 - MAP.y0),
          fill: "none", stroke: text, "stroke-dasharray": "4 3", "stroke-width": 1.2 }));
        layer.append(el("line", { x1: cx, x2: sx(0), y1: cy, y2: cy, stroke: text, "stroke-width": 1.2 }));
        for (const w of m.half_power()) {
          layer.append(el("line", { x1: sx(0), x2: FRF.x1, y1: wy(w), y2: wy(w), stroke: muted, "stroke-dasharray": "3 3" }));
        }
      }
      for (let i = 0; i < 4; i += 2) {
        const x = sx(p[i]), y = wy(p[i + 1]);
        if (x < MAP.x0 - 2) continue; // a fast overdamped pole, off the map
        layer.append(el("path", { d: `M${x - 6},${y - 6}L${x + 6},${y + 6}M${x - 6},${y + 6}L${x + 6},${y - 6}`,
          stroke: text, "stroke-width": 2.5 }));
      }
      readout.textContent = m.readout();
      svg.setAttribute("aria-label", `The response over the s-plane at ζ = ${shown.textContent}. ${readout.textContent}`);
    } finally {
      m.free();
    }
  }
  input.addEventListener("input", draw);
  const controls = document.createElement("div");
  controls.className = "widget-controls";
  controls.append(control);
  root.append(svg, controls, readout, probe);
  fallback.replaceWith(root);
  draw();
  new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
}
