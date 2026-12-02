// Small pure helpers for the article text. Tested in explain.test.mjs.

// Share of rubric checks a document passed: per criterion and overall.
export function passShares(rows, judgments, doc) {
  const answers = judgments.filter((_, n) => rows[n] === doc);
  if (answers.length === 0) throw new Error(`Document ${doc} has no rubric answers`);

  const criteria = answers[0].length;
  const perCriterion = Array.from({ length: criteria }, (_, c) =>
    answers.reduce((sum, row) => sum + row[c], 0) / answers.length);

  return {
    placements: answers.length,
    perCriterion,
    overall: perCriterion.reduce((sum, value) => sum + value, 0) / criteria
  };
}

export function describeScale(tau) {
  if (tau <= 1e-6) return "The scale is at its lower limit: every document lands on practically the same spot.";
  if (tau > 1.05) return `Distances between documents are stretched ${tau.toFixed(2)}×.`;
  if (tau < 0.95) return `Distances between documents are squeezed to ${tau.toFixed(2)}× their size.`;
  return "Distances between documents keep about their original size.";
}

export function describeShift(alpha) {
  if (Math.abs(alpha) < 0.05) return "The query is not shifted.";
  const direction = alpha > 0 ? "right" : "left";
  return `Every document moves ${Math.abs(alpha).toFixed(2)} to the ${direction}.`;
}

// Width of ability over which the pass chance rises from σ(−2) ≈ 12% to σ(2) ≈ 88%.
export function transitionWidth(gamma) {
  return 4 / gamma;
}

// Live equation text, for example "θ = 2.40 × score − 2.14".
export function equation(tau, alpha) {
  const sign = alpha < 0 ? "−" : "+";
  return `θ = ${tau.toFixed(2)} × score ${sign} ${Math.abs(alpha).toFixed(2)}`;
}

export function describeFit(fit) {
  if (!fit.converged) {
    return `The optimizer stopped without meeting the convergence test (${fit.message.toLowerCase()}). Its last parameters are not a valid fit.`;
  }
  return `${describeScale(fit.tau)} ${describeShift(fit.alpha)}`;
}
