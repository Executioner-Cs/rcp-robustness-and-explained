// nDCG with group-mean tie handling. Mirrors src/metrics.py (itself checked
// against the upstream scorer) and is tested against it in ndcg.test.mjs.

export function discount(rank) {
  return 1 / Math.log2(rank + 1);  // rank is 1-based
}

export function dcg(gains, k = 10) {
  return gains.slice(0, k).reduce((total, gain, i) => total + gain * discount(i + 1), 0);
}

// Gains in ranked order after crediting each group of tied scores with the group's mean gain.
export function rankedGains(scores, gains) {
  if (scores.length !== gains.length) throw new Error("scores and gains must have equal length");
  const ranked = scores.map((score, i) => [score, gains[i]]).sort((a, b) => b[0] - a[0]);
  const result = [];
  for (let i = 0; i < ranked.length;) {
    let j = i + 1;
    while (j < ranked.length && ranked[j][0] === ranked[i][0]) j++;
    const mean = ranked.slice(i, j).reduce((sum, [, gain]) => sum + gain, 0) / (j - i);
    for (let n = i; n < j; n++) result.push(mean);
    i = j;
  }
  return result;
}

// The ideal ranking is built from every gain supplied: the judged pool.
export function ndcg(scores, gains, k = 10) {
  const ideal = dcg([...gains].sort((a, b) => b - a), k);
  return ideal === 0 ? 0 : dcg(rankedGains(scores, gains), k) / ideal;
}

// Score one system's ranking of the synthetic example under either the judgments
// that exist ("judged": unjudged documents count as 0) or the complete set.
export function exampleNdcg(example, ranking, view) {
  const position = new Map(ranking.map((id, i) => [id, i]));
  const scores = [], gains = [];
  for (const doc of example.documents) {
    const retrieved = position.has(doc.id);
    if (view === "complete" || doc.judged || retrieved) {
      scores.push(retrieved ? ranking.length - position.get(doc.id) : -1);
      gains.push(view === "complete" || doc.judged ? doc.grade : 0);
    }
  }
  return ndcg(scores, gains, example.k);
}
