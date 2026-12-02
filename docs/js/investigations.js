import { el, linear } from "./figures.js";

const id = (name) => document.getElementById(name);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const refitZoom = id("refit-zoom");
refitZoom.addEventListener("click", () => {
  const zoomed = id("refit-bars").classList.toggle("zoomed");
  refitZoom.setAttribute("aria-pressed", String(zoomed));
  refitZoom.textContent = zoomed ? "Return to 6 pp" : "Zoom to 1 pp";
  const ticks = zoomed ? ["0", "0.33", "0.67", "1 pp"] : ["0", "2", "4", "6 pp"];
  [...id("refit-axis").children].forEach((tick, index) => { tick.textContent = ticks[index]; });
  id("refit-scale").textContent = zoomed
    ? "Shared scale: 0–1 percentage points. The 5.27-point single-query bar extends beyond this view."
    : "Shared scale: 0–6 percentage points of RCP-nDCG@10. The two maxima occurred in different tasks.";
});

function randomFrom(seed) {
  let state = seed;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

const thinningRandom = randomFrom(1929);
const thinningRedraw = id("thinning-redraw");
const windows = Array.from({ length: 8 }, (_, index) => {
  const unit = document.createElement("div");
  unit.className = "window-unit";
  for (let criterion = 0; criterion < 9; criterion++) {
    const response = document.createElement("span");
    response.classList.toggle("approves", (index + criterion * 3) % 7 < 4);
    unit.append(response);
  }
  id(index < 4 ? "windows-p1" : "windows-p2").append(unit);
  return unit;
});

function drawThinning() {
  const mode = document.querySelector('[name="thinning"]:checked').value;
  const samplePair = () => {
    const first = Math.floor(thinningRandom() * 4);
    const second = (first + 1 + Math.floor(thinningRandom() * 3)) % 4;
    return [first, second];
  };
  const pair = samplePair();
  const kept = {
    all: windows.map((_, index) => index),
    p1: pair,
    p2: [0, 1, 2, 3, ...pair.map((index) => index + 4)]
  }[mode];
  windows.forEach((unit, index) => unit.classList.toggle("is-removed", !kept.includes(index)));
  thinningRedraw.disabled = mode === "all";
  id("thinning-status").textContent = {
    all: "8 of 8 windows kept. The phase 1 reference is all of phase 1, while the phase 2 reference includes both phases.",
    p1: "2 of 8 windows kept. The design compares against all four phase 1 windows.",
    p2: "6 of 8 windows kept. The design compares against all eight windows."
  }[mode];
}

document.querySelectorAll('[name="thinning"]').forEach((input) => input.addEventListener("change", drawThinning));
thinningRedraw.addEventListener("click", drawThinning);

const queryScores = [
  { label: "A", fixed: -3, refit: -2.4 },
  { label: "B", fixed: 1, refit: .6 },
  { label: "C", fixed: 2, refit: 2.1 },
  { label: "D", fixed: 4, refit: 4.2 }
];
const signed = (value) => value >= 0 ? `+${value.toFixed(2)}` : value.toFixed(2).replace("-", "−");
const variance = (values) => {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1);
};
const plot = id("bootstrap-plot");
const x = linear([-4, 5], [24, 416]);
const stepButton = id("bootstrap-step");
const playButton = id("bootstrap-play");
const history = [];
let bootstrapRandom = randomFrom(1847);
let playback = null;
let remaining = 0;

const makeTile = (label, className = "") => {
  const tile = document.createElement("span");
  tile.className = `query-tile ${className}`;
  tile.textContent = label;
  return tile;
};
const poolTiles = queryScores.map(({ label }) => makeTile(label));
id("bootstrap-pool").append(...poolTiles);
const sampleTiles = id("bootstrap-draw");

function drawAxes() {
  plot.replaceChildren();
  el(plot, "desc", {}, "Each draw contributes a connected pair. Fixed calibration is the top row and illustrative refit the bottom row.");
  for (const y of [20, 65]) el(plot, "line", { class: "ruler", x1: x(-4), x2: x(5), y1: y, y2: y });
  el(plot, "line", { class: "zero", x1: x(0), x2: x(0), y1: 8, y2: 77 });
  for (const value of [-4, 0, 5]) {
    el(plot, "text", { x: x(value), y: 91, "text-anchor": "middle" }, String(value).replace("-", "−"));
  }
  el(plot, "text", { x: x(5), y: 109, "text-anchor": "end" }, "Mean reranker difference (toy points)");
}

function drawBootstrap() {
  const draw = Array.from({ length: queryScores.length }, () => queryScores[Math.floor(bootstrapRandom() * queryScores.length)]);
  const average = (field) => draw.reduce((sum, query) => sum + query[field], 0) / draw.length;
  const fixed = average("fixed");
  const refit = average("refit");
  history.push({ fixed, refit });
  if (history.length > 24) history.shift();

  poolTiles.forEach((tile) => tile.classList.toggle("in-sample", draw.some(({ label }) => label === tile.textContent)));
  sampleTiles.replaceChildren(...draw.map(({ label }, index) => {
    const tile = makeTile(label, "in-sample arriving");
    tile.style.setProperty("--delay", index);
    return tile;
  }));
  id("bootstrap-fixed").textContent = signed(fixed);
  id("bootstrap-refit").textContent = signed(refit);
  drawAxes();
  history.forEach((pair, index) => {
    const group = el(plot, "g", { class: `pair ${index === history.length - 1 ? "is-latest" : "is-previous"}` });
    el(group, "line", { x1: x(pair.fixed), x2: x(pair.refit), y1: 20, y2: 65 });
    el(group, "circle", { cx: x(pair.fixed), cy: 20, r: 6 });
    el(group, "circle", { cx: x(pair.refit), cy: 65, r: 6 });
  });
  const ratio = history.length > 1 && variance(history.map((pair) => pair.fixed)) > 0
    ? ` Refitted variance ÷ fixed variance ≈ ${(variance(history.map((pair) => pair.refit)) / variance(history.map((pair) => pair.fixed))).toFixed(2)} over the ${history.length} visible draws.`
    : "";
  id("bootstrap-status").textContent = `Sample: ${draw.map(({ label }) => label).join(", ")}. Fixed ${signed(fixed)}, illustrative refit ${signed(refit)}.${ratio}`;
}

function pause() {
  clearTimeout(playback);
  playback = null;
  stepButton.disabled = false;
  playButton.textContent = remaining ? "Resume draws" : "Play 8 draws";
}

function playDraw() {
  drawBootstrap();
  remaining--;
  if (remaining === 0) return pause();
  playback = setTimeout(playDraw, 860);
}

function resetBootstrap() {
  remaining = 0;
  pause();
  history.length = 0;
  bootstrapRandom = randomFrom(1847);
  poolTiles.forEach((tile) => tile.classList.remove("in-sample"));
  sampleTiles.replaceChildren(...Array.from({ length: queryScores.length }, () => makeTile("—")));
  id("bootstrap-fixed").textContent = "—";
  id("bootstrap-refit").textContent = "—";
  id("bootstrap-status").textContent = "Draw four queries. A query can appear more than once.";
  drawAxes();
}

function syncMotionPreference() {
  if (reducedMotion.matches) {
    remaining = 0;
    pause();
  }
  playButton.hidden = reducedMotion.matches;
}

stepButton.addEventListener("click", drawBootstrap);
playButton.addEventListener("click", () => {
  if (playback !== null) return pause();
  if (!remaining) remaining = 8;
  playButton.textContent = "Pause draws";
  stepButton.disabled = true;
  playDraw();
});
id("bootstrap-reset").addEventListener("click", resetBootstrap);
reducedMotion.addEventListener("change", syncMotionPreference);
resetBootstrap();
syncMotionPreference();

const approxToggle = id("approx-toggle");
approxToggle.addEventListener("click", () => {
  const failed = id("approx-plot").classList.toggle("is-failed");
  approxToggle.setAttribute("aria-pressed", String(failed));
  approxToggle.textContent = failed ? "Show a passing prediction" : "Show a failed prediction";
  id("approx-status").textContent = failed
    ? "Toy example fails both checks. The ratio is 1.30, above 1.25. Its interval of 1.11–1.43 excludes 1."
    : "Toy example passes. The ratio is 1.05, within 0.8–1.25. Its interval of 0.90–1.18 contains 1.";
});

if (new URLSearchParams(location.search).has("layoutcheck")) {
  import("./layout-check.js").then(({ run }) => run());
}
