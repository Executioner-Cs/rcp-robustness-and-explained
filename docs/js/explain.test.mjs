// Run from the repository root: node --test docs/js/explain.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { describeFit, describeScale, describeShift, equation, passShares, transitionWidth } from "./explain.js";
import { passProbabilities } from "./rcp-math.js";

const fixture = JSON.parse(readFileSync("docs/data/calibration_fixture.json", "utf8"));

test("pass shares count each placement's answers", () => {
  const rows = [0, 0, 1, 0];
  const judgments = [[1, 0], [1, 1], [0, 0], [0, 0]];
  const shares = passShares(rows, judgments, 0);
  assert.equal(shares.placements, 3);
  assert.deepEqual(shares.perCriterion, [2 / 3, 1 / 3]);
  assert.equal(shares.overall, 0.5);
  assert.throws(() => passShares(rows, judgments, 2));
});

test("Scene 1 documents: lower raw score, far more rubric passes", () => {
  const herbs = fixture.queries.find((q) => q.id === "B");
  const lisbon = fixture.queries.find((q) => q.id === "C");
  const herbShare = passShares(herbs.rows, herbs.judgments, 3);
  const lisbonShare = passShares(lisbon.rows, lisbon.judgments, 2);

  assert.ok(herbs.bt[3] < lisbon.bt[2]);
  assert.equal(herbShare.placements, 7);
  assert.ok(Math.abs(herbShare.overall - 26 / 35) < 1e-12);
  assert.ok(Math.abs(lisbonShare.overall - 3 / 35) < 1e-12);
});

test("scale and shift descriptions", () => {
  assert.match(describeScale(2.4), /stretched 2\.40×/);
  assert.match(describeScale(0.41), /squeezed to 0\.41×/);
  assert.match(describeScale(1.0), /about their original size/);
  assert.match(describeScale(1e-8), /lower limit/);
  assert.match(describeShift(-2.14), /2\.14 to the left/);
  assert.match(describeShift(1.68), /1\.68 to the right/);
  assert.equal(describeShift(0.01), "The query is not shifted.");
  assert.equal(equation(2.4, -2.14), "θ = 2.40 × score − 2.14");
});

test("transition width spans 12% to 88% pass chance", () => {
  for (const gamma of [0.2, 1, 2.75]) {
    const half = transitionWidth(gamma) / 2;
    const [low] = passProbabilities(-half, [gamma], [0]);
    const [high] = passProbabilities(half, [gamma], [0]);
    assert.ok(Math.abs(low - 0.1192029220221175) < 1e-12);
    assert.ok(Math.abs(high - 0.8807970779778823) < 1e-12);
  }
});

test("an unconverged fit is never described as a result", () => {
  const text = describeFit({ converged: false, message: "Iteration limit reached", tau: 1, alpha: 0 });
  assert.match(text, /not a valid fit/);
});
