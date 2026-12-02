// Run from the repository root: node --test docs/js/rcp-math.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { fitQuery, gain, objective } from "./rcp-math.js";

const fixture = JSON.parse(readFileSync("docs/data/calibration_fixture.json", "utf8"));
const { gamma, beta } = fixture.items;

function placements(query) {
  return query.rows.map((doc) => query.bt[doc]);
}

for (const query of fixture.queries) {
  test(`query ${query.id} matches the Python fit`, () => {
    const expected = query.python_fit;
    const fit = fitQuery(placements(query), query.judgments, gamma, beta);

    assert.equal(fit.converged, true, fit.message);
    assert.ok(fit.gradNorm <= 1e-8, `gradient norm ${fit.gradNorm}`);
    assert.equal(fit.atBound, expected.at_bound);
    assert.ok(Math.abs(fit.tau - expected.tau) <= 1e-7, `tau ${fit.tau} vs ${expected.tau}`);
    assert.ok(Math.abs(fit.alpha - expected.alpha) <= 1e-7, `alpha ${fit.alpha} vs ${expected.alpha}`);
    assert.ok(Math.abs(fit.loss - expected.loss) <= 1e-10 * Math.abs(expected.loss), `loss ${fit.loss} vs ${expected.loss}`);
  });

  test(`query ${query.id} gains match at the Python parameters`, () => {
    query.python_fit.theta.forEach((theta, doc) => {
      assert.ok(Math.abs(gain(theta, gamma, beta) - query.python_fit.gain[doc]) <= 1e-12);
    });
  });

  test(`query ${query.id} objective matches Python at the Python optimum`, () => {
    const { tau, alpha, loss } = query.python_fit;
    const state = objective([tau, alpha], placements(query), query.judgments, gamma, beta);
    assert.ok(Math.abs(state.loss - loss) <= 1e-10 * Math.abs(loss));
  });
}

test("an exhausted iteration budget is reported as a failure", () => {
  const query = fixture.queries[0];
  const fit = fitQuery(placements(query), query.judgments, gamma, beta, { maxIterations: 1 });
  assert.equal(fit.converged, false);
  assert.match(fit.message, /Iteration limit/);
});
