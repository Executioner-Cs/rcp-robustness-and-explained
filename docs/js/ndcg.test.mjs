// Run from the repository root: node --test docs/js/ndcg.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { exampleNdcg, ndcg } from "./ndcg.js";

const fixture = JSON.parse(readFileSync("docs/data/ndcg_fixture.json", "utf8"));
const example = JSON.parse(readFileSync("docs/data/intro_example.json", "utf8"));

test("nDCG matches src/metrics.py on 60 random cases, including ties and zero ideals", () => {
  for (const { scores, gains, k, ndcg: expected } of fixture.cases) {
    assert.ok(Math.abs(ndcg(scores, gains, k) - expected) <= 1e-12, JSON.stringify({ scores, gains, k }));
  }
});

test("the landing-page example matches the Python reference", () => {
  for (const [key, expected] of Object.entries(fixture.intro_example)) {
    const [system, view] = key.split(".");
    assert.ok(Math.abs(exampleNdcg(example, example.systems[system], view) - expected) <= 1e-12, key);
  }
});

test("tied scores share their group's mean gain", () => {
  // Two tied documents at the top: each is credited (3 + 1) / 2.
  const tied = ndcg([2, 2, 1], [3, 1, 0], 2);
  const expected = (2 + 2 / Math.log2(3)) / (3 + 1 / Math.log2(3));
  assert.ok(Math.abs(tied - expected) <= 1e-15);
});
