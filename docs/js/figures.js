// Minimal SVG helpers shared by the article's figures.

const SVG = "http://www.w3.org/2000/svg";

export function el(parent, name, attributes = {}, text = null) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== null) node.textContent = text;
  parent.appendChild(node);
  return node;
}

export function linear([d0, d1], [r0, r1]) {
  const scale = (value) => r0 + (value - d0) / (d1 - d0) * (r1 - r0);
  scale.domain = [d0, d1];
  return scale;
}

export function clamp(value, [low, high]) {
  return Math.min(Math.max(value, low), high);
}

export function curvePath(f, x, y, samples = 240) {
  const [d0, d1] = x.domain;
  let path = "";
  for (let i = 0; i <= samples; i++) {
    const t = d0 + (d1 - d0) * i / samples;
    path += `${i ? "L" : "M"}${x(t).toFixed(1)},${y(f(t)).toFixed(1)}`;
  }
  return path;
}

// A horizontal number line with labelled ticks below it.
export function ruler(parent, x, y, { step = 2, title = "", titleY = 36 } = {}) {
  const [d0, d1] = x.domain;
  const group = el(parent, "g");
  el(group, "line", { class: "ruler", x1: x(d0), x2: x(d1), y1: y, y2: y });
  for (let t = Math.ceil(d0 / step) * step; t <= d1 + 1e-9; t += step) {
    const value = Math.round(t * 100) / 100;
    el(group, "line", { class: "ruler", x1: x(value), x2: x(value), y1: y, y2: y + 5 });
    el(group, "text", { x: x(value), y: y + 20, "text-anchor": "middle" }, value === 0 ? "0" : String(value).replace("-", "−"));
  }
  if (title) el(group, "text", { class: "axis-title", x: x(d1), y: y + titleY, "text-anchor": "end" }, title);
  return group;
}

// Replays a sequence of parameter frames, tweening between them.
// frames: array of arrays of { target, params }; apply(target, params) updates state.
export function createPlayer({ apply, render, stepMs = 320, reducedMotion, onEnd = () => {} }) {
  let frames = [], index = 0, paused = false, raf = null, start = null, from = null;
  // A timer rather than requestAnimationFrame, so headless test runs advance too.
  const schedule = (callback) => setTimeout(() => callback(performance.now()), 16);
  const cancel = (handle) => clearTimeout(handle);

  function finish() {
    cancel(raf);
    raf = null;
    onEnd();
  }

  function tick(now) {
    if (paused) return;
    if (index >= frames.length) return finish();
    if (start === null) {
      start = now;
      from = frames[index].map(({ target }) => target.params.slice());
    }
    const t = Math.min((now - start) / stepMs, 1);
    const eased = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    frames[index].forEach(({ target, params }, k) => {
      apply(target, params.map((value, j) => from[k][j] + (value - from[k][j]) * eased));
    });
    render();
    if (t === 1) { index += 1; start = null; }
    raf = schedule(tick);
  }

  return {
    play(newFrames) {
      cancel(raf);
      frames = newFrames; index = 0; paused = false; start = null;
      if (reducedMotion.matches) {
        frames.flat().forEach(({ target, params }) => apply(target, params));
        render();
        return finish();
      }
      raf = schedule(tick);
    },
    togglePause() {
      paused = !paused;
      if (!paused) { start = null; raf = schedule(tick); }
      return paused;
    },
    stop() { cancel(raf); raf = null; frames = []; paused = false; },
    get running() { return raf !== null; }
  };
}
