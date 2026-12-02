// Browser implementation of RCP's per-query (conditional) calibration with
// fixed item parameters. Mirrors src/calibration.py and src/gain.py and is
// tested against them in rcp-math.test.mjs.

export const TAU_LOWER = 1e-8;

export function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

// log(1 + exp(x)) without overflow.
function softplus(x) {
  return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x));
}

// Probability of passing each criterion at calibrated ability theta.
export function passProbabilities(theta, gamma, beta) {
  return gamma.map((g, c) => sigmoid(g * (theta - beta[c])));
}

// Discrimination-weighted mean pass probability (the RCP gain).
export function gain(theta, gamma, beta) {
  const total = gamma.reduce((sum, g) => sum + g, 0);
  return passProbabilities(theta, gamma, beta)
    .reduce((sum, p, c) => sum + gamma[c] * p, 0) / total;
}

// Loss, gradient and Hessian of the conditional MAP objective in sum units:
// binary cross-entropy + (tau - 1)^2 / 2 + alpha^2 / 8.
export function objective([tau, alpha], bt, judgments, gamma, beta) {
  let loss = (tau - 1) ** 2 / 2 + alpha ** 2 / 8;
  let gTau = tau - 1;
  let gAlpha = alpha / 4;
  let hTT = 1, hTA = 0, hAA = 0.25;

  for (let n = 0; n < bt.length; n++) {
    const theta = tau * bt[n] + alpha;

    for (let c = 0; c < gamma.length; c++) {
      const z = gamma[c] * (theta - beta[c]);
      const y = judgments[n][c];
      loss += softplus(y === 1 ? -z : z);

      const p = sigmoid(z);
      const r = (p - y) * gamma[c];
      const w = p * (1 - p) * gamma[c] ** 2;

      gTau += r * bt[n];
      gAlpha += r;
      hTT += w * bt[n] ** 2;
      hTA += w * bt[n];
      hAA += w;
    }
  }

  return { loss, gradient: [gTau, gAlpha], hessian: [[hTT, hTA], [hTA, hAA]] };
}

// KKT residual: at the lower bound only a negative tau-gradient violates optimality.
export function projectedGradientNorm([tau], [gTau, gAlpha]) {
  if (![tau, gTau, gAlpha].every(Number.isFinite) || tau < TAU_LOWER) return Infinity;
  const projectedTau = tau <= TAU_LOWER ? Math.min(gTau, 0) : gTau;
  return Math.max(Math.abs(projectedTau), Math.abs(gAlpha));
}

// Projected damped Newton from (tau, alpha) = (1, 0). The objective is
// strictly convex, so the minimiser on {tau >= TAU_LOWER} is unique.
// Returns an explicit failure instead of a silent unconverged result.
export function fitQuery(bt, judgments, gamma, beta,
                         { tolerance = 1e-8, maxIterations = 100, onStep = null } = {}) {
  let params = [1, 0];
  let state = objective(params, bt, judgments, gamma, beta);

  for (let iteration = 0; iteration <= maxIterations; iteration++) {
    const gradNorm = projectedGradientNorm(params, state.gradient);
    const atBound = params[0] <= TAU_LOWER;
    const report = { tau: params[0], alpha: params[1], loss: state.loss, gradNorm, iterations: iteration, atBound };

    if (onStep) onStep(report);

    if (!Number.isFinite(state.loss) || !Number.isFinite(gradNorm)) {
      return { ...report, converged: false, message: "Non-finite objective or gradient" };
    }
    if (gradNorm <= tolerance) {
      return { ...report, converged: true, message: atBound ? "Converged at the lower bound of tau" : "Converged" };
    }
    if (iteration === maxIterations) break;

    const [[a, b], [, d]] = state.hessian;
    const [gT, gA] = state.gradient;
    let direction;

    if (atBound && gT >= 0) {
      direction = [0, -gA / d];  // tau stays at its bound; only alpha is free
    } else {
      const det = a * d - b * b;
      direction = [-(d * gT - b * gA) / det, -(a * gA - b * gT) / det];
    }

    let step = 1;
    let accepted = null;

    while (step >= 1e-10) {
      const candidate = [Math.max(params[0] + step * direction[0], TAU_LOWER), params[1] + step * direction[1]];
      const next = objective(candidate, bt, judgments, gamma, beta);

      if (Number.isFinite(next.loss) && next.loss <= state.loss + 4 * Number.EPSILON * Math.abs(state.loss)) {
        accepted = { candidate, next };
        break;
      }
      step /= 2;
    }

    if (!accepted) {
      return { ...report, converged: false, message: "Line search failed to decrease the objective" };
    }

    params = accepted.candidate;
    state = accepted.next;
  }

  const gradNorm = projectedGradientNorm(params, state.gradient);
  return {
    tau: params[0], alpha: params[1], loss: state.loss, gradNorm, iterations: maxIterations,
    atBound: params[0] <= TAU_LOWER, converged: false, message: "Iteration limit reached"
  };
}
