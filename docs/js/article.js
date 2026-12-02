import { TAU_LOWER, fitQuery, gain, objective, passProbabilities } from "./rcp-math.js";
import { describeFit, describeScale, describeShift, equation, passShares, transitionWidth } from "./explain.js";
import { clamp, createPlayer, curvePath, el, linear, ruler } from "./figures.js";

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const fixture = await (await fetch("data/calibration_fixture.json")).json();
const { gamma, beta } = fixture.items;
const query = Object.fromEntries(fixture.queries.map((q) => [q.id, q]));
const $ = (id) => document.getElementById(id);
const fmt = (value, digits = 2) => value.toFixed(digits).replace("-", "−");
const pct = (value) => `${Math.round(100 * value)}%`;
const CRITERION_COLORS = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)"];
const THETA = [-7, 11];
const compact = window.matchMedia("(max-width: 650px)").matches;
const width = compact ? 520 : 900;
const right = width - (compact ? 20 : 30);

function chart(id, height) {
  const svg = $(id);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  return svg;
}

function spotlight(figure, name) {
  figure.dataset.term = name;
  document.querySelectorAll("[data-cal-term]").forEach((term) => {
    term.classList.toggle("active-term", term.dataset.calTerm === name);
  });
}

// Invented, illustrative query texts. Scores and answers come from the fixture.
const STORY = {
  A: { text: "How do noise-cancelling headphones work?", color: "var(--plum)" },
  B: { text: "How should I keep fresh herbs from wilting?", color: "var(--teal)" },
  C: { text: "Who drew the first transit map of Lisbon?", color: "var(--ochre)" }
};
const HERB_DOC = 3, LISBON_DOC = 2;

function placementScores(q) {
  return q.rows.map((doc) => q.bt[doc]);
}

function loss(q, params) {
  return objective(params, placementScores(q), q.judgments, gamma, beta).loss;
}

function sliderPair(tauInput, alphaInput) {
  return [Math.max(Number(tauInput.value), TAU_LOWER), Number(alphaInput.value)];
}

// ---------- Scene 1: same score, different meaning ----------
{
  const svg = chart("scene1-chart", 250);
  const x = linear([-6.5, 10.5], [22, right]);
  const rows = [
    { q: query.B, y: 90, doc: HERB_DOC, name: "Herb-storage guide" },
    { q: query.C, y: 200, doc: LISBON_DOC, name: "Lisbon tram blog" }
  ];

  for (const { q, y, doc, name } of rows) {
    const color = STORY[q.id].color;
    el(svg, "text", { class: "doc-label", x: x(-6.5), y: y - 32, "font-style": "italic" }, compact ? (q.id === "B" ? "Storing fresh herbs" : "Lisbon transit map") : `“${STORY[q.id].text}”`);
    ruler(svg, x, y, { step: 2, title: rows[1].q === q ? "tournament score →" : "", titleY: 38 });
    q.bt.forEach((score, d) => {
      el(svg, "circle", { cx: x(score), cy: y, r: d === doc ? 7 : 5, fill: color, opacity: d === doc ? 1 : 0.45 });
    });
    el(svg, "circle", { class: "focus-ring", cx: x(q.bt[doc]), cy: y, r: 11 });
    el(svg, "text", { class: "doc-label", x: x(q.bt[doc]) + 15, y: y - 12 }, `${name}: ${fmt(q.bt[doc])}`);
  }

  const verdict = $("scene1-verdict");
  const herb = passShares(query.B.rows, query.B.judgments, HERB_DOC);
  const lisbon = passShares(query.C.rows, query.C.judgments, LISBON_DOC);
  const passed = (s) => Math.round(s.overall * s.placements * s.perCriterion.length);

  document.querySelectorAll("[data-choice]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-choice]").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      const right = button.dataset.choice === "herbs";
      verdict.innerHTML = `<strong>${right ? "Right." : "Not quite."}</strong> The rubric answers tell a very different story
        from the near-identical scores. The herb guide passed ${passed(herb)} of ${herb.placements * 5} checks
        (${pct(herb.overall)}); the tram blog passed ${passed(lisbon)} of ${lisbon.placements * 5} (${pct(lisbon.overall)}).`;
      $("scene1-reveal").hidden = false;
    });
  });

  // Rubric answer grids for the two documents.
  const grids = $("scene1-grids");
  [[query.B, HERB_DOC, "Herb-storage guide", herb, 40], [query.C, LISBON_DOC, "Lisbon tram blog", lisbon, 360]]
    .forEach(([q, doc, name, share, left]) => {
      el(grids, "text", { class: "doc-label", x: left, y: 22 }, `${name}: ${pct(share.overall)} passed`);
      ["C1", "C2", "C3", "C4", "C5"].forEach((label, c) => el(grids, "text", { x: left + c * 30 + 11, y: 48, "text-anchor": "middle" }, label));
      q.judgments.filter((_, n) => q.rows[n] === doc).forEach((answers, r) => {
        answers.forEach((value, c) => {
          el(grids, "rect", {
            class: value ? "cell-pass" : "cell-fail",
            x: left + c * 30, y: 58 + r * 24, width: 22, height: 18, rx: 2
          });
        });
      });
    });
}

// ---------- Scene 2: a shared reference ----------
{
  const svg = chart("scene2-chart", 290);
  const x = linear(THETA, [compact ? 58 : 70, right]);
  const y = linear([0, 1], [240, 30]);
  const inputs = { beta: $("s2-beta"), gamma: $("s2-gamma"), theta: $("s2-theta") };

  el(svg, "line", { class: "tick", x1: x(THETA[0]), x2: x(THETA[1]), y1: y(0.5), y2: y(0.5), "stroke-dasharray": "3 4" });
  ruler(svg, x, y(0), { title: "document ability θ →" });
  [[0, "0%"], [0.5, "50%"], [1, "100%"]].forEach(([p, label]) =>
    el(svg, "text", { x: x(THETA[0]) - 10, y: y(p) + 4, "text-anchor": "end" }, label));
  el(svg, "text", { class: "axis-title", x: x(THETA[0]), y: 16 }, "chance of passing the check");

  const rubric = el(svg, "g", { class: "cal-rubric", "aria-hidden": "true" });
  gamma.forEach((g, c) => {
    el(rubric, "path", { class: "curve", stroke: CRITERION_COLORS[c], d: curvePath((t) => passProbabilities(t, [g], [beta[c]])[0], x, y) });
    el(rubric, "text", { x: x(beta[c]) - 6, y: y(0.5) - 8, "text-anchor": "end" }, `C${c + 1}`);
  });
  el(rubric, "path", { class: "gain", d: curvePath((t) => gain(t, gamma, beta), x, y) });
  el(rubric, "text", { class: "doc-label", x: x(9.5), y: y(gain(9.5, gamma, beta)) + 22, "text-anchor": "end" }, "gain");

  const curve = el(svg, "path", { class: "curve cal-editable-curve", stroke: "var(--teal)" });
  const difficultyMark = el(svg, "line", { class: "cal-difficulty", stroke: "var(--c4)", "stroke-width": 2 });
  const difficultyLabel = el(svg, "text", { "text-anchor": "middle" });
  const guide = el(svg, "line", { class: "tick", "stroke-dasharray": "2 3" });
  const point = el(svg, "circle", { class: "cal-ability", r: 7, fill: "var(--ink)" });

  const values = () => Object.values(inputs).map((input) => Number(input.value));
  let shown = values();
  let animation = 0;

  function draw([b, g, t]) {
    shown = [b, g, t];
    const p = passProbabilities(t, [g], [b])[0];
    curve.setAttribute("d", curvePath((v) => passProbabilities(v, [g], [b])[0], x, y));
    for (const [line, attrs] of [[difficultyMark, { x1: x(b), x2: x(b), y1: y(0.5) - 8, y2: y(0.5) + 8 }],
                                 [guide, { x1: x(t), x2: x(t), y1: y(0), y2: y(p) }]]) {
      for (const [k, v] of Object.entries(attrs)) line.setAttribute(k, v);
    }
    difficultyLabel.setAttribute("x", x(b));
    difficultyLabel.setAttribute("y", y(0.5) + 24);
    difficultyLabel.textContent = "difficulty";
    point.setAttribute("cx", x(t));
    point.setAttribute("cy", y(p));
  }

  function update() {
    const [b, g, t] = values();
    cancelAnimationFrame(animation);
    if (reducedMotion.matches) {
      draw([b, g, t]);
    } else {
      const from = shown;
      const target = [b, g, t];
      const start = performance.now();
      const tick = (now) => {
        const progress = Math.min(1, (now - start) / 135);
        const ease = 1 - (1 - progress) ** 2;
        draw(target.map((value, i) => from[i] + (value - from[i]) * ease));
        if (progress < 1) animation = requestAnimationFrame(tick);
      };
      animation = requestAnimationFrame(tick);
    }
    const p = passProbabilities(t, [g], [b])[0];
    $("s2-beta").nextElementSibling.value = fmt(b);
    $("s2-gamma").nextElementSibling.value = fmt(g);
    $("s2-theta").nextElementSibling.value = fmt(t);

    const text = `Pass chance ${pct(p)}. At θ = β, it is 50%. The rise from 12% to 88% spans ${fmt(transitionWidth(g))} ability units.`;
    $("scene2-live").textContent = text.replace(/\s+/g, " ");
    $("scene2-desc").textContent = text.replace(/\s+/g, " ");
  }

  for (const [name, input] of Object.entries(inputs)) {
    const highlight = () => spotlight(svg, name);
    input.addEventListener("focus", highlight);
    input.addEventListener("input", () => { highlight(); update(); });
  }
  $("s2-reveal").addEventListener("click", (event) => {
    const show = event.currentTarget.getAttribute("aria-expanded") === "false";
    rubric.classList.toggle("is-shown", show);
    curve.setAttribute("stroke-dasharray", show ? "6 5" : "");
    event.currentTarget.textContent = show ? "Hide the five checks" : "Show all five checks";
    event.currentTarget.setAttribute("aria-expanded", String(show));
    $("scene2-reveal").hidden = !show;
    $("scene2-caption").textContent = show
      ? "The colored curves are five synthetic checks. The black line is their weighted gain."
      : "Move the sliders to see what changes the pass chance.";
  });
  draw(shown);
  update();
}

// ---------- Scene 3: stretch and shift ----------
{
  const q = query.C;
  const svg = chart("scene3-chart", 300);
  const xRaw = linear([-1.2, 1.6], [35, right]);
  const xTheta = linear(THETA, [35, right]);
  const top = 60, bottom = 240;
  const gainY = linear([0, 1], [bottom, bottom - 75]);

  ruler(svg, xRaw, top, { step: 0.4, title: "tournament score", titleY: -14 });
  el(svg, "path", { class: "gain", d: curvePath((t) => gain(t, gamma, beta), xTheta, gainY), opacity: 0.18 });
  ruler(svg, xTheta, bottom, { title: "shared ability scale θ →" });

  const links = q.bt.map(() => el(svg, "line", { class: "link" }));
  q.bt.forEach((score) => el(svg, "circle", { cx: xRaw(score), cy: top, r: 6, fill: STORY.C.color }));
  const dots = q.bt.map(() => el(svg, "circle", { class: "cal-mapped-dot", cy: bottom, r: 6, fill: STORY.C.color }));
  const best = q.bt.indexOf(Math.max(...q.bt));
  links[best].classList.add("cal-highlight-link");
  dots[best].setAttribute("r", "8");
  const tau = $("s3-tau"), alpha = $("s3-alpha");
  const startLoss = loss(q, [1, 0]);

  function update() {
    const [t, a] = sliderPair(tau, alpha);
    q.bt.forEach((score, d) => {
      const theta = t * score + a;
      const shown = clamp(theta, THETA);
      dots[d].setAttribute("cx", xTheta(shown));
      dots[d].setAttribute("fill-opacity", shown === theta ? 1 : 0.3);
      links[d].setAttribute("x1", xRaw(score)); links[d].setAttribute("y1", top + 7);
      links[d].setAttribute("x2", xTheta(shown)); links[d].setAttribute("y2", bottom - 7);
    });
    tau.nextElementSibling.value = fmt(t);
    alpha.nextElementSibling.value = fmt(a);
    const current = loss(q, [t, a]);
    const active = svg.dataset.term;
    $("scene3-live").innerHTML = `<span class="equation">θ = <span data-cal-term="tau">${fmt(t)} × score</span>
      <span data-cal-term="alpha">${a < 0 ? "−" : "+"} ${fmt(Math.abs(a))}</span></span>
      ${describeScale(t)} ${describeShift(a)}
      The top document lands at θ = ${fmt(t * q.bt[best] + a)}, gain ${fmt(gain(t * q.bt[best] + a, gamma, beta), 2)}.
      Fit objective ${fmt(current, 1)} (it was ${fmt(startLoss, 1)} on raw scores; lower means a better fit).`;
    spotlight(svg, active || "");
    $("scene3-desc").textContent = `${equation(t, a)}. ${describeScale(t)} ${describeShift(a)}`;
  }
  for (const [name, input] of [["tau", tau], ["alpha", alpha]]) {
    input.addEventListener("focus", () => spotlight(svg, name));
    input.addEventListener("input", () => { svg.dataset.term = name; update(); });
  }
  update();

  document.querySelectorAll("[data-check]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-check]").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      const feedback = $("checkpoint-feedback");
      feedback.hidden = false;
      feedback.innerHTML = `<strong>${button.dataset.check === "no" ? "Correct: never." : "No, it can't."}</strong>
        The gap between them becomes τ × (0.5 − 0.2) = 0.3τ. With τ &gt; 0 that is always positive, and α moves both
        documents by the same amount. Only a negative τ could swap them, and RCP does not allow one.`;
    });
  });
}

// ---------- Scene 4: fit the calibration ----------
{
  const svg = chart("scene4-chart", 330);
  const left = compact ? 85 : 130;
  const labelX = left - 10;
  const x = linear(THETA, [left, right]);
  const gainY = linear([0, 1], [100, 20]);
  const ids = ["A", "B", "C"];
  const strips = {};

  el(svg, "path", { class: "gain", d: curvePath((t) => gain(t, gamma, beta), x, gainY) });
  el(svg, "text", { x: labelX, y: gainY(1) + 4, "text-anchor": "end" }, "gain 1");
  el(svg, "text", { x: labelX, y: gainY(0) + 4, "text-anchor": "end" }, "0");
  ruler(svg, x, 290, { title: "shared ability scale θ →" });

  ids.forEach((id, i) => {
    const y = 150 + i * 50, q = query[id], color = STORY[id].color;
    el(svg, "line", { class: "tick", x1: x(THETA[0]), x2: x(THETA[1]), y1: y, y2: y });
    el(svg, "text", { class: "doc-label", x: labelX, y: y + 5, "text-anchor": "end" }, `Query ${id}`);
    q.bt.forEach((score) => el(svg, "line", {
      class: "cal-raw-mark", x1: x(score), x2: x(score), y1: y - 13, y2: y + 13, stroke: color
    }));
    const rings = q.true.theta.map((t) => el(svg, "circle", { class: "truth", cx: x(t), cy: y, r: 9, stroke: color, display: "none" }));
    const dots = q.bt.map(() => el(svg, "circle", { class: "cal-mapped-dot", cy: y, r: 6, fill: color }));
    strips[id] = { q, dots, rings, params: [1, 0], rawLoss: loss(q, [1, 0]) };
  });

  // Control panels.
  const panels = $("s4-panels");
  ids.forEach((id) => {
    const panel = document.createElement("section");
    panel.className = "panel";
    panel.style.setProperty("--panel-color", STORY[id].color);
    panel.innerHTML = `<h3>Query ${id}</h3><p class="query-text">${STORY[id].text}</p>
      <label class="slider"><span>Scale τ</span><input type="range" min="0" max="4" step="0.01"><output></output></label>
      <label class="slider"><span>Shift α</span><input type="range" min="-6" max="6" step="0.01"><output></output></label>
      <p class="objective"></p>`;
    panels.appendChild(panel);
    const [tauInput, alphaInput] = panel.querySelectorAll("input");
    strips[id].inputs = { tauInput, alphaInput, objective: panel.querySelector(".objective") };
    const onInput = () => {
      const params = sliderPair(tauInput, alphaInput);
      clearPlayback();
      strips[id].params = params;
      render();
      renderObjectives();
    };
    tauInput.addEventListener("input", onInput);
    alphaInput.addEventListener("input", onInput);
  });

  function render() {
    for (const id of ids) {
      const s = strips[id], [t, a] = s.params;
      s.q.bt.forEach((score, d) => {
        const theta = t * score + a, shown = clamp(theta, THETA);
        s.dots[d].setAttribute("cx", x(shown));
        s.dots[d].setAttribute("fill-opacity", shown === theta ? 1 : 0.3);
      });
      s.inputs.tauInput.value = t; s.inputs.alphaInput.value = a;
      s.inputs.tauInput.nextElementSibling.value = fmt(t);
      s.inputs.alphaInput.nextElementSibling.value = fmt(a);
      s.inputs.objective.textContent = `Fit objective ${fmt(loss(s.q, s.params), 1)} (lower means a better fit)`;
    }
    $("scene4-desc").textContent = ids.map((id) =>
      `Query ${id}: τ ${fmt(strips[id].params[0])}, α ${fmt(strips[id].params[1])}`).join("; ");
  }

  const pause = $("s4-pause");
  const fitButton = $("s4-fit");
  const timeline = $("s4-timeline");
  const status = $("s4-status");
  let traces = null;
  let index = 0;
  let lastIndex = 0;
  let timer = null;
  const objectives = {};
  for (const id of ids) {
    const row = document.createElement("div");
    row.className = "cal-loss-row";
    row.style.setProperty("--query-color", STORY[id].color);
    row.innerHTML = `<strong>Query ${id}</strong><span class="cal-loss-track" aria-hidden="true"><span></span></span><span class="cal-loss-value"></span>`;
    $("s4-losses").append(row);
    objectives[id] = {
      track: row.querySelector(".cal-loss-track"),
      bar: row.querySelector(".cal-loss-track span"),
      value: row.querySelector(".cal-loss-value")
    };
  }

  function renderObjectives() {
    for (const id of ids) {
      const { q, params, rawLoss } = strips[id];
      const state = traces?.[id][Math.min(index, traces[id].length - 1)];
      const now = state ? state.loss : loss(q, params);
      const { bar, track, value } = objectives[id];
      const ratio = now / rawLoss;
      track.classList.toggle("is-worse", ratio > 1);
      bar.style.width = `${Math.min(1, ratio) * 100}%`;
      value.textContent = `${fmt(rawLoss, 1)} → ${fmt(now, 1)}`;
    }
  }

  function stopTimer() {
    clearTimeout(timer);
    timer = null;
  }

  function clearPlayback() {
    stopTimer();
    timeline.disabled = true;
    timeline.value = 0;
    $("s4-iteration").textContent = "0";
    traces = null;
    pause.disabled = true;
    pause.textContent = "Pause";
    fitButton.textContent = "Run optimizer";
    status.textContent = "Run the fit to see the objective change at each accepted step.";
    $("s4-table").tBodies[0].innerHTML = `<tr><td colspan="5">Run the fit to see results.</td></tr>`;
  }

  function showStep(nextIndex) {
    index = nextIndex;
    ids.forEach((id) => {
      const step = traces[id][Math.min(index, traces[id].length - 1)];
      strips[id].params = [step.tau, step.alpha];
    });
    timeline.value = index;
    timeline.setAttribute("aria-valuetext", `Iteration ${index} of ${lastIndex}`);
    $("s4-iteration").textContent = `${index} / ${lastIndex}`;
    render();
    renderObjectives();
  }

  function finish() {
    stopTimer();
    fitButton.textContent = "Replay iterations";
    pause.disabled = true;
    pause.textContent = "Pause";
    status.textContent = `Playback complete at iteration ${lastIndex}. Move the slider to inspect any recorded step.`;
  }

  function schedule() {
    if (index >= lastIndex) return finish();
    timer = setTimeout(() => {
      showStep(index + 1);
      schedule();
    }, 340);
  }

  function runFit() {
    const rows = [];
    traces = {};
    for (const id of ids) {
      const s = strips[id], steps = [];
      const fit = fitQuery(placementScores(s.q), s.q.judgments, gamma, beta,
        { onStep: (state) => steps.push(state) });
      traces[id] = fit.converged ? steps : steps.slice(0, 1);
      rows.push(`<tr><th scope="row">Query ${id}</th>
        <td>1.00, 0.00, ${fmt(s.rawLoss, 1)}</td>
        <td>${fit.converged ? `${fmt(fit.tau)}, ${fmt(fit.alpha)}, ${fmt(fit.loss, 1)}` : "No fitted result"}</td>
        <td>${fit.converged ? `Converged in ${fit.iterations} Newton steps; projected gradient ${fit.gradNorm.toExponential(1)}` : `<strong>Stopped:</strong> ${fit.message}`}</td>
        <td class="reading">${describeFit(fit)}</td></tr>`);
    }
    $("s4-table").tBodies[0].innerHTML = rows.join("");
    lastIndex = Math.max(...Object.values(traces).map((steps) => steps.length - 1));
    timeline.max = lastIndex;
    timeline.disabled = lastIndex === 0;
  }

  fitButton.addEventListener("click", () => {
    stopTimer();
    if (!traces) runFit();
    if (reducedMotion.matches) {
      showStep(lastIndex);
      finish();
      return;
    }
    showStep(0);
    pause.disabled = false;
    pause.textContent = "Pause";
    fitButton.textContent = "Restart playback";
    status.textContent = "Playing recorded Newton iterations from the raw scores.";
    schedule();
  });

  function holdPlayback() {
    stopTimer();
    const atEnd = index >= lastIndex;
    pause.textContent = atEnd ? "Pause" : "Resume";
    pause.disabled = atEnd;
    fitButton.textContent = "Replay iterations";
    status.textContent = `Viewing iteration ${index} of ${lastIndex}.`;
  }

  pause.addEventListener("click", () => {
    if (timer !== null) {
      holdPlayback();
    } else {
      pause.textContent = "Pause";
      status.textContent = "Playing recorded Newton iterations.";
      schedule();
    }
  });

  timeline.addEventListener("input", () => {
    showStep(Number(timeline.value));
    holdPlayback();
  });

  reducedMotion.addEventListener("change", (event) => {
    if (timer !== null && event.matches) {
      showStep(lastIndex);
      finish();
    }
  });

  $("s4-reset").addEventListener("click", () => {
    clearPlayback();
    ids.forEach((id) => { strips[id].params = [1, 0]; });
    render();
    renderObjectives();
  });

  $("s4-truth").addEventListener("change", (event) => {
    ids.forEach((id) => strips[id].rings.forEach((ring) => { ring.setAttribute("display", event.target.checked ? "inline" : "none"); }));
  });

  render();
  renderObjectives();
  fitButton.disabled = false;
}

// ---------- Scene 5: challenge the model ----------
{
  const q = query.boundary;
  const svg = chart("scene5-chart", 320);
  const xRaw = linear([-3.6, 4.6], [35, right]);
  const xTheta = linear(THETA, [35, right]);
  const top = 120, bottom = 270;
  const shares = q.bt.map((_, d) => passShares(q.rows, q.judgments, d).overall);
  const state = { params: [1, 0] };

  el(svg, "text", { class: "axis-title", x: xRaw(-3.6), y: 18 }, "rubric pass rate");
  q.bt.forEach((score, d) => {
    el(svg, "rect", { x: xRaw(score) - 7, y: top - 12 - 70 * shares[d], width: 14, height: 70 * shares[d], fill: "var(--c3)" });
  });
  ruler(svg, xRaw, top, { step: 1, title: "tournament score", titleY: 38 });
  ruler(svg, xTheta, bottom, { title: "fitted ability θ →" });
  const links = q.bt.map(() => el(svg, "line", { class: "link" }));
  q.bt.forEach((score) => el(svg, "circle", { cx: xRaw(score), cy: top, r: 6, fill: "var(--graphite)" }));
  const dots = q.bt.map(() => el(svg, "circle", { cy: bottom, r: 6, fill: "var(--graphite)" }));

  function render() {
    const [t, a] = state.params;
    q.bt.forEach((score, d) => {
      const shown = clamp(t * score + a, THETA);
      dots[d].setAttribute("cx", xTheta(shown));
      links[d].setAttribute("x1", xRaw(score)); links[d].setAttribute("y1", top + 7);
      links[d].setAttribute("x2", xTheta(shown)); links[d].setAttribute("y2", bottom - 7);
    });
    $("scene5-desc").textContent = `Current mapping: ${equation(t, a)}.`;
  }

  const player = createPlayer({ apply: (s, params) => { s.params = params; }, render, reducedMotion });
  const report = $("s5-report");

  function run(maxIterations) {
    player.stop();
    state.params = [1, 0];
    render();
    const steps = [];
    const fit = fitQuery(placementScores(q), q.judgments, gamma, beta,
      { maxIterations, onStep: (s) => steps.push([s.tau, s.alpha]) });

    if (!fit.converged) {
      $("scene5-explain").hidden = true;
      report.className = "live failure";
      report.innerHTML = `<strong>Fit failed.</strong> ${fit.message} after ${fit.iterations} steps; projected gradient
        ${fit.gradNorm.toExponential(1)}, above the 10<sup>−8</sup> test. The chart shows the raw positions.`;
      return;
    }
    const thetas = q.bt.map((score) => fit.tau * score + fit.alpha);
    const gains = thetas.map((theta) => gain(theta, gamma, beta));
    const spread = (values) => Math.max(...values) - Math.min(...values);
    report.className = fit.atBound ? "live boundary" : "live success";
    report.innerHTML = `<strong>${fit.message}.</strong> τ = ${fit.tau.toExponential(1)}, α = ${fmt(fit.alpha)} after
      ${fit.iterations} Newton steps; projected gradient ${fit.gradNorm.toExponential(1)}, within the 10<sup>−8</sup> test.
      The ten documents now lie within ${spread(thetas).toExponential(1)} of each other around θ ≈ ${fmt(fit.alpha)}.
      Their gains, about ${fmt(gains[0])}, differ by at most ${spread(gains).toExponential(1)}: not identical, but
      indistinguishable at any displayed precision.`;
    $("scene5-explain").hidden = false;
    player.play(steps.map((params) => [{ target: state, params }]));
  }

  $("s5-fit").addEventListener("click", () => run(100));
  $("s5-stop").addEventListener("click", () => run(2));
  render();
}

if (new URLSearchParams(location.search).has("layoutcheck")) {
  import("./layout-check.js").then((module) => module.run());
}
