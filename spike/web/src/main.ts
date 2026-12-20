// The Single oscillator page in TypeScript (#689 item 13): the DOM for the controls and the notes, a 2D canvas
// for the body and its free-body diagram, uPlot for the time histories, and the model in Rust, compiled to
// WebAssembly (spike-wasm over spike-core, the same model the egui page runs).

import "./main.css";
import uPlot from "uplot";
import katex from "katex";
import init, { Live } from "../pkg/spike_wasm.js";
import wasmUrl from "../pkg/spike_wasm_bg.wasm";

const WINDOW_S = 10; // the time histories' span
const SHOWN_M = 0.08; // the body's view spans ±8 cm
const HISTORY = 240; // frames the timings keep
const LEGEND_PX = 30; // uPlot puts its legend under the plot, inside the plot's element

interface Params { mass: number; stiffness: number; damping: number }
interface DriveSet { on: boolean; amplitude: number; freq_hz: number }
interface Trial { name: string; about: string; params: Params; drive: DriveSet; pluck_m: number }

const TRIALS: Trial[] = [
  {
    name: "Pluck it",
    about: "Pulled 5 cm and let go: it rings at its natural frequency and dies away as ζ says.",
    params: { mass: 1, stiffness: 400, damping: 2 }, drive: { on: false, amplitude: 1, freq_hz: 3 }, pluck_m: 0.05,
  },
  {
    name: "Drive it near resonance",
    about: "A 2 N force at 3.2 Hz, just over fₙ: watch the swing build, and the work the drive does.",
    params: { mass: 1, stiffness: 400, damping: 2 }, drive: { on: true, amplitude: 2, freq_hz: 3.2 }, pluck_m: 0,
  },
  {
    name: "Light damping",
    about: "c = 0.5 N·s/m: a long ring. Change k while it rings and the books keep each jump.",
    params: { mass: 1, stiffness: 400, damping: 0.5 }, drive: { on: false, amplitude: 1, freq_hz: 3 }, pluck_m: 0.04,
  },
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** The samples of the last `WINDOW_S` seconds, a growing array a column, the old ones dropped now and then. */
class Series {
  cols: number[][] = [[], [], [], [], [], []]; // t, x (mm), f (N), stored, books, dissipated (mJ)

  add(rows: Float64Array) {
    for (let i = 0; i < rows.length; i += 6) for (let c = 0; c < 6; c++) this.cols[c].push(rows[i + c]);
    const t = this.cols[0];
    const end = t.length ? t[t.length - 1] : 0;
    let drop = 0;
    while (drop < t.length && t[drop] < end - WINDOW_S) drop++;
    if (drop > 2048) for (const c of this.cols) c.splice(0, drop); // in batches: a splice a frame costs more
  }

  clear() {
    for (const c of this.cols) c.length = 0;
  }
}

/** The rows `first`.. of `cols` as at most the min and the max of each of `ys` a pixel column, as the egui page
 * decimates: what the eye sees of a dense record. uPlot shares one x among a plot's series, so a column keeps
 * the samples where any of them is at its min or max. The columns are fixed in time (`WINDOW_S / px` wide,
 * from t = 0), so as the plot scrolls each keeps the same samples and the trace doesn't shimmer. */
function minMax(cols: number[][], first: number, ys: number[], px: number): number[][] {
  const t = cols[0];
  const pick: number[] = [];
  if (t.length - first <= 2 * px) {
    for (let i = first; i < t.length; i++) pick.push(i);
  } else {
    const width = WINDOW_S / px;
    let k = first;
    while (k < t.length) {
      const column = Math.floor(t[k] / width);
      let end = k;
      while (end < t.length && Math.floor(t[end] / width) === column) end++;
      const keep = new Set<number>();
      for (const c of ys) {
        const y = cols[c];
        let [lo, hi] = [k, k];
        for (let i = k; i < end; i++) {
          if (y[i] < y[lo]) lo = i;
          if (y[i] > y[hi]) hi = i;
        }
        keep.add(lo).add(hi);
      }
      pick.push(...[...keep].sort((a, b) => a - b));
      k = end;
    }
  }
  return [0, ...ys].map((c) => pick.map((i) => cols[c][i]));
}

/** A uPlot plugin drawing the system's changes as vertical lines. */
function changes(get: () => number[]): uPlot.Plugin {
  return {
    hooks: {
      draw: (u: uPlot) => {
        const ctx = u.ctx;
        ctx.save();
        ctx.strokeStyle = css("--hand");
        ctx.lineWidth = 1;
        for (const t of get()) {
          const x = u.valToPos(t, "x", true);
          if (x < u.bbox.left || x > u.bbox.left + u.bbox.width) continue;
          ctx.beginPath();
          ctx.moveTo(x, u.bbox.top);
          ctx.lineTo(x, u.bbox.top + u.bbox.height);
          ctx.stroke();
        }
        ctx.restore();
      },
    },
  };
}

function plot(el: HTMLElement, yLabel: string, series: [string, string][], plugins: uPlot.Plugin[], xLabel = "") {
  const axis = { stroke: css("--muted"), grid: { stroke: css("--line"), width: 1 }, ticks: { stroke: css("--line") } };
  const opts: uPlot.Options = {
    width: el.clientWidth,
    height: el.clientHeight - LEGEND_PX,
    pxAlign: 0,
    cursor: { show: false },
    legend: { show: true, live: false },
    scales: { x: { time: false } },
    axes: [{ ...axis, label: xLabel }, { ...axis, label: yLabel }],
    series: [{}, ...series.map(([label, color]) => ({ label, stroke: css(color), width: 1.5, points: { show: false } }))],
    plugins,
  };
  const u = new uPlot(opts, [[], ...series.map(() => [])] as uPlot.AlignedData, el);
  new ResizeObserver(() => u.setSize({ width: el.clientWidth, height: el.clientHeight - LEGEND_PX })).observe(el);
  return u;
}

/** The notes: the exported HTML's body inline, its equations typeset by KaTeX, its links kept in the pane. */
async function loadNotes(page: string) {
  const pane = $("notes");
  const html = await (await fetch(`notes/${page}`)).text();
  const doc = new DOMParser().parseFromString(html, "text/html");
  pane.replaceChildren(...Array.from(doc.body.childNodes).map((n) => document.importNode(n, true)));
  for (const el of pane.querySelectorAll<HTMLElement>(".eq[data-tex]")) {
    katex.render(el.dataset.tex ?? "", el, { displayMode: true, throwOnError: false });
  }
  for (const a of pane.querySelectorAll<HTMLAnchorElement>("a[href]")) {
    const href = a.getAttribute("href") ?? "";
    if (/^[a-z_]+\.html(#.*)?$/.test(href)) {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        const [file, anchor] = href.split("#");
        loadNotes(file).then(() => (anchor ? document.getElementById(anchor)?.scrollIntoView() : pane.scrollTo(0, 0)));
      });
    }
  }
}

async function main() {
  await init({ module_or_path: wasmUrl });
  const live = new Live(1, 400, 2);
  const data = new Series();
  let running = false;
  let edits: number[] = [];
  const query = new URLSearchParams(location.search);
  const bench = query.has("bench") ? { seconds: Number(query.get("bench")), started: -1, stiffened: 0 } : null;

  const inputs = {
    mass: $<HTMLInputElement>("mass"), stiffness: $<HTMLInputElement>("stiffness"),
    damping: $<HTMLInputElement>("damping"), on: $<HTMLInputElement>("drive-on"),
    amplitude: $<HTMLInputElement>("amplitude"), frequency: $<HTMLInputElement>("frequency"),
  };
  const runButton = $<HTMLButtonElement>("run");
  const setRunning = (on: boolean) => {
    running = on;
    runButton.textContent = on ? "Pause" : "Start";
  };
  const show = (p: Params, d: DriveSet) => {
    inputs.mass.valueAsNumber = p.mass;
    inputs.stiffness.valueAsNumber = p.stiffness;
    inputs.damping.valueAsNumber = p.damping;
    inputs.on.checked = d.on;
    inputs.amplitude.valueAsNumber = d.amplitude;
    inputs.frequency.valueAsNumber = d.freq_hz;
  };
  const readParams = () => {
    const [m, k, c] = [inputs.mass, inputs.stiffness, inputs.damping].map((i) => i.valueAsNumber);
    if ([m, k, c].every(Number.isFinite) && m > 0 && k > 0 && c >= 0) live.set_params(m, k, c);
    $("natural").innerHTML =
      `<i>f</i><sub>n</sub> = ${live.natural_hz.toFixed(3)} Hz &nbsp; <i>ζ</i> = ${live.zeta.toFixed(4)}`;
  };
  const readDrive = () => {
    const [a, f] = [inputs.amplitude.valueAsNumber, inputs.frequency.valueAsNumber];
    if (Number.isFinite(a) && Number.isFinite(f) && f > 0) live.set_drive(inputs.on.checked, a, f);
  };
  for (const i of [inputs.mass, inputs.stiffness, inputs.damping]) i.addEventListener("input", readParams);
  for (const i of [inputs.on, inputs.amplitude, inputs.frequency]) i.addEventListener("input", readDrive);
  runButton.addEventListener("click", () => setRunning(!running));
  $("reset").addEventListener("click", () => {
    live.reset();
    data.clear();
    setRunning(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLButtonElement)) {
      e.preventDefault();
      setRunning(!running);
    }
  });
  const trials = $<HTMLSelectElement>("trials");
  trials.append(...TRIALS.map((t, i) => new Option(t.name, String(i))));
  const about = () => ($("about").textContent = TRIALS[Number(trials.value)].about);
  trials.addEventListener("change", about);
  about();
  $("try").addEventListener("click", () => {
    const t = TRIALS[Number(trials.value)];
    show(t.params, t.drive);
    live.set_params(t.params.mass, t.params.stiffness, t.params.damping);
    live.set_drive(t.drive.on, t.drive.amplitude, t.drive.freq_hz);
    live.reset();
    data.clear();
    if (t.pluck_m) {
      live.hold(t.pluck_m);
      live.let_go();
    }
    readParams();
    setRunning(true); // a trial starts it
  });
  readParams();

  const xPlot = plot($("plot-x"), "x (mm), f (N)", [["x (mm)", "--x"], ["f (N)", "--f"]], [changes(() => edits)]);
  const ePlot = plot(
    $("plot-energy"),
    "energy (mJ)",
    [["stored", "--stored"], ["added + work − dissipated", "--books"], ["dissipated", "--dissipated"]],
    [],
    "t (s)",
  );

  // the body and its grip
  const body = $<HTMLCanvasElement>("body");
  const fbd = $<HTMLCanvasElement>("fbd");
  const geometry = () => {
    const w = body.clientWidth;
    return { rest: w / 2, scale: (w * 0.3) / SHOWN_M, wall: 20 };
  };
  body.addEventListener("pointerdown", (e) => {
    const g = geometry();
    const cx = g.rest + live.x * g.scale;
    if (Math.abs(e.offsetX - cx) > 35 || Math.abs(e.offsetY - body.clientHeight / 2) > 30) return;
    body.setPointerCapture(e.pointerId);
    live.hold(Math.max(-SHOWN_M, Math.min(SHOWN_M, (e.offsetX - g.rest) / g.scale)));
  });
  body.addEventListener("pointermove", (e) => {
    if (!body.hasPointerCapture(e.pointerId)) return;
    const g = geometry();
    live.hold(Math.max(-SHOWN_M, Math.min(SHOWN_M, (e.offsetX - g.rest) / g.scale)));
  });
  const release = (e: PointerEvent) => {
    if (body.hasPointerCapture(e.pointerId)) {
      body.releasePointerCapture(e.pointerId);
      live.let_go();
    }
  };
  body.addEventListener("pointerup", release);
  body.addEventListener("pointercancel", release);

  const fit = (c: HTMLCanvasElement) => {
    const dpr = devicePixelRatio || 1;
    const [w, h] = [Math.round(c.clientWidth * dpr), Math.round(c.clientHeight * dpr)];
    if (c.width !== w || c.height !== h) [c.width, c.height] = [w, h];
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, c.clientWidth, c.clientHeight);
    return ctx;
  };

  const drawBody = () => {
    const ctx = fit(body);
    const g = geometry();
    const h = body.clientHeight;
    const ink = css("--text");
    const cx = g.rest + live.x * g.scale;
    const [mw, mh] = [70, 60];
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(g.wall, 25);
    ctx.lineTo(g.wall, h - 25);
    for (let i = 0; i < 8; i++) {
      ctx.moveTo(g.wall, 30 + i * 15);
      ctx.lineTo(g.wall - 8, 38 + i * 15);
    }
    const ys = h / 2 - 14;
    const [a, b] = [g.wall, cx - mw / 2];
    ctx.moveTo(a, ys);
    ctx.lineTo(a + 10, ys);
    for (let i = 0; i < 10; i++) ctx.lineTo(a + 10 + ((i + 0.5) / 10) * (b - a - 20), ys + (i % 2 ? 9 : -9));
    ctx.lineTo(b - 10, ys);
    ctx.lineTo(b, ys);
    const yd = h / 2 + 16;
    const mid = (a + b) / 2;
    const pot = mid - 6;
    ctx.moveTo(a, yd);
    ctx.lineTo(mid, yd);
    ctx.moveTo(mid, yd - 8);
    ctx.lineTo(mid, yd + 8);
    ctx.moveTo(pot, yd - 10);
    ctx.lineTo(pot + 30, yd - 10);
    ctx.lineTo(pot + 30, yd + 10);
    ctx.lineTo(pot, yd + 10);
    ctx.moveTo(pot + 30, yd);
    ctx.lineTo(b, yd);
    ctx.stroke();
    ctx.fillStyle = css(live.held ? "--held" : "--mass");
    ctx.beginPath();
    ctx.roundRect(cx - mw / 2, h / 2 - mh / 2, mw, mh, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = ink;
    ctx.font = "italic 16px 'STIX Two Text', serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("m", cx, h / 2);
    ctx.strokeStyle = css("--muted");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(g.rest, h / 2 + mh / 2 + 6);
    ctx.lineTo(g.rest, h / 2 + mh / 2 + 16);
    ctx.stroke();
  };

  const drawForces = () => {
    const ctx = fit(fbd);
    const [w, h] = [fbd.clientWidth, fbd.clientHeight];
    const k = inputs.stiffness.valueAsNumber;
    const c = inputs.damping.valueAsNumber;
    const forces: [string, number, string][] = [
      ["spring  −kx", -k * live.x, "--spring"],
      ["damper  −cv", -c * live.v, "--damper"],
      ["drive   f", live.force_now, "--drive"],
      ["hand", live.held ? k * live.x : 0, "--hand"],
    ];
    const biggest = Math.max(k * 0.05, ...forces.map((f) => Math.abs(f[1])));
    const rowH = (h - 20) / forces.length;
    const x0 = 160;
    const reach = Math.max(20, w - x0 - 12) / 2;
    const centre = x0 + reach;
    const ink = css("--text");
    forces.forEach(([name, f, color], i) => {
      const y = 10 + (i + 0.5) * rowH;
      ctx.fillStyle = ink;
      ctx.textBaseline = "middle";
      ctx.font = "13px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(name, 6, y);
      ctx.font = "12px monospace";
      ctx.textAlign = "right";
      ctx.fillText(`${f.toFixed(2).padStart(7)} N`, 150, y);
      const len = (f / biggest) * reach;
      if (Math.abs(len) > 1) {
        ctx.strokeStyle = ctx.fillStyle = css(color);
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(centre, y);
        ctx.lineTo(centre + len, y);
        ctx.stroke();
        const s = Math.sign(len);
        ctx.beginPath();
        ctx.moveTo(centre + len, y);
        ctx.lineTo(centre + len - s * 8, y - 5);
        ctx.lineTo(centre + len - s * 8, y + 5);
        ctx.fill();
      }
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.arc(centre, y, 2.5, 0, 2 * Math.PI);
      ctx.fill();
    });
  };

  const books = $<HTMLTableElement>("books");
  const names = ["stored", "added", "work in", "dissipated"];
  books.innerHTML = names.map((n) => `<tr><td>${n}</td><td></td></tr>`).join("");
  const bookCells = Array.from(books.querySelectorAll("td:last-child"));

  // the frame loop, timed
  const frames: number[] = [];
  const work: number[] = [];
  const recent = (v: number[]) => v.slice(-HISTORY);
  const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] : NaN);
  const pct = (v: number[], q: number) => (v.length ? [...v].sort((a, b) => a - b)[Math.floor((v.length - 1) * q)] : NaN);
  let last = -1;

  const frame = (now: number) => {
    const began = performance.now();
    if (last >= 0) frames.push(now - last);
    const dt = last >= 0 ? Math.min(0.1, (now - last) / 1000) : 0;
    last = now;
    if (bench) {
      if (bench.started < 0) {
        bench.started = now;
        live.hold(0.05);
        live.let_go();
        setRunning(true);
      }
      const into = (now - bench.started) / 1000;
      if (into > 2 && !inputs.on.checked) {
        show({ mass: 1, stiffness: inputs.stiffness.valueAsNumber, damping: 2 }, { on: true, amplitude: 2, freq_hz: 3.2 });
        readDrive();
      }
      const due = Math.floor(into / 3);
      if (due > bench.stiffened) {
        bench.stiffened = due;
        inputs.stiffness.valueAsNumber = due % 2 ? 600 : 400;
        readParams();
      }
      if (into >= bench.seconds) {
        const f = frames.slice(1);
        document.title = "bench " + JSON.stringify({
          frames: f.length, fps_median: +(1000 / median(f)).toFixed(1),
          frame_ms_median: +median(f).toFixed(3), frame_ms_p95: +pct(f, 0.95).toFixed(3),
          cpu_ms_median: +median(work).toFixed(3), cpu_ms_p95: +pct(work, 0.95).toFixed(3),
          cpu_ms_mean: +(work.reduce((a, b) => a + b, 0) / work.length).toFixed(3),
        });
        setRunning(false);
        return;
      }
    }
    if (running) live.advance(dt);
    data.add(new Float64Array(live.take()));
    edits = Array.from(live.edits());
    const t = data.cols[0];
    const end = Math.max(WINDOW_S, t.length ? t[t.length - 1] : 0);
    let first = 0;
    while (first < t.length && t[first] < end - WINDOW_S) first++;
    const px = Math.max(100, xPlot.bbox.width); // device pixels (uPlot's bbox is in them)
    xPlot.batch(() => {
      xPlot.setData(minMax(data.cols, first, [1, 2], px) as uPlot.AlignedData, false);
      xPlot.setScale("x", { min: end - WINDOW_S, max: end });
    });
    ePlot.batch(() => {
      ePlot.setData(minMax(data.cols, first, [3, 4, 5], px) as uPlot.AlignedData, false);
      ePlot.setScale("x", { min: end - WINDOW_S, max: end });
    });
    drawBody();
    drawForces();
    const b = live.books();
    b.forEach((v, i) => (bookCells[i].textContent = v.toFixed(2)));
    $("clock").textContent = `t = ${live.t.toFixed(2)} s`;
    work.push(performance.now() - began);
    const fr = recent(frames);
    $("fps").textContent = `${(1000 / median(fr)).toFixed(1)} fps   ${median(recent(work)).toFixed(2)} ms a frame (JS)`;
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  loadNotes("sdof_page.html").catch((e) => ($("notes").textContent = `The notes didn't load: ${e}`));
}

main();
