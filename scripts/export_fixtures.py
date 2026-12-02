import json

import numpy as np

from src.calibration import fit_query_calibration
from src.gain import rcp_gain
from src.metrics import ndcg


# Synthetic educational example for the calibration playground and the
# reference values that the browser implementation is tested against.
# The criterion parameters are invented for the teaching example.

OUTPUT = "docs/data/calibration_fixture.json"
SEED = 20261202

gamma = np.array([1.0, 1.35, 1.7, 1.2, 0.9])
beta = np.array([-2.4, -1.1, 0.25, 1.45, 2.8])

rng = np.random.default_rng(SEED)

# Each query has its own true affine map from tournament (BT) scores to the
# shared ability scale, so equal BT scores mean different things per query.
QUERIES = [
    {"id": "A", "label": "Mixed relevance", "tau": 1.0, "alpha": 0.5,
     "theta": np.linspace(-3.0, 4.0, 10), "placements": 7, "reverse": False},
    {"id": "B", "label": "Mostly relevant, wide BT spread", "tau": 0.35, "alpha": 1.5,
     "theta": np.linspace(-0.5, 5.0, 10), "placements": 7, "reverse": False},
    {"id": "C", "label": "Mostly irrelevant, narrow BT spread", "tau": 2.5, "alpha": -2.0,
     "theta": np.linspace(-4.0, 1.0, 10), "placements": 7, "reverse": False},
    # Tournament order contradicts the rubric: the scale hits its lower bound.
    {"id": "boundary", "label": "Tournament contradicts rubric", "tau": 1.0, "alpha": 0.0,
     "theta": np.linspace(-3.0, 4.0, 10), "placements": 20, "reverse": True}
]


def simulate(query):
    theta = query["theta"]
    bt = (theta - query["alpha"]) / query["tau"]

    if query["reverse"]:
        bt = bt[::-1].copy()

    rows = np.repeat(np.arange(len(theta)), query["placements"])

    probabilities = 1 / (1 + np.exp(-gamma * (theta[rows, None] - beta)))
    judgments = (rng.random(probabilities.shape) < probabilities).astype(int)

    return bt, rows, judgments


fixture = {
    "description": (
        "Synthetic example. Tournament scores and rubric answers are simulated "
        "from invented criterion parameters."
    ),
    "seed": SEED,
    "items": {"gamma": gamma.tolist(), "beta": beta.tolist(), "source": "synthetic"},
    "queries": []
}

for query in QUERIES:
    bt, rows, judgments = simulate(query)

    fit = fit_query_calibration(bt[rows], judgments, gamma, beta)
    assert fit["converged"], query["id"]

    fitted_theta = fit["tau"] * bt + fit["alpha"]

    fixture["queries"].append({
        "id": query["id"],
        "label": query["label"],
        "true": {"tau": query["tau"], "alpha": query["alpha"],
                 "theta": query["theta"].tolist()},
        "bt": bt.tolist(),
        "rows": rows.tolist(),
        "judgments": judgments.tolist(),
        "python_fit": {
            "tau": fit["tau"],
            "alpha": fit["alpha"],
            "loss": fit["loss"],
            "gradient_norm": fit["gradient_norm"],
            "at_bound": bool(fit["at_bound"]),
            "theta": fitted_theta.tolist(),
            "gain": [rcp_gain(value, gamma, beta) for value in fitted_theta]
        }
    })

    print(f"{query['id']:9s} tau {fit['tau']:.6f}  alpha {fit['alpha']:.6f}"
          f"  |pg| {fit['gradient_norm']:.2e}  at bound {fit['at_bound']}")

assert fixture["queries"][-1]["python_fit"]["at_bound"]

with open(OUTPUT, "w") as file:
    json.dump(fixture, file, indent=1)
    file.write("\n")

print("Wrote", OUTPUT)


# ---------- nDCG reference cases (src/metrics.py) ----------

NDCG_OUTPUT = "docs/data/ndcg_fixture.json"
ndcg_rng = np.random.default_rng(SEED + 1)
cases = []

for case in range(60):
    n = int(ndcg_rng.integers(1, 16))
    # Coarse scores create ties; some cases have all-zero gains.
    scores = ndcg_rng.integers(0, 4 if case % 3 == 0 else 1000, size=n).astype(float).tolist()
    gains = (ndcg_rng.integers(0, 4, size=n) * (case % 7 != 0)).astype(float).tolist()
    if case % 5 == 0:
        gains = ndcg_rng.random(n).tolist()
    k = int(ndcg_rng.choice([1, 3, 5, 10, 20]))
    cases.append({"scores": scores, "gains": gains, "k": k, "ndcg": ndcg(scores, gains, k=k)})

# The landing page's synthetic example, scored by the Python reference.
with open("docs/data/intro_example.json") as file:
    example = json.load(file)

named = {}
for system, ranking in example["systems"].items():
    for view in ["judged", "complete"]:
        pool = [doc for doc in example["documents"] if view == "complete" or doc["judged"]]
        rank = {doc_id: position for position, doc_id in enumerate(ranking)}
        # Retrieved documents score by rank; the rest of the pool is unretrieved (score -1).
        scores = [float(len(ranking) - rank[doc["id"]]) if doc["id"] in rank else -1.0 for doc in pool]
        gains = [float(doc["grade"]) for doc in pool]
        retrieved_unjudged = [doc for doc in example["documents"] if doc["id"] in rank and not doc["judged"]]
        if view == "judged":
            # Unjudged retrieved documents count as gain 0; zeros leave the ideal unchanged.
            scores += [float(len(ranking) - rank[doc["id"]]) for doc in retrieved_unjudged]
            gains += [0.0] * len(retrieved_unjudged)
        named[f"{system}.{view}"] = ndcg(scores, gains, k=example["k"])

with open(NDCG_OUTPUT, "w") as file:
    json.dump({"description": "Random cases scored by src/metrics.py ndcg", "seed": SEED + 1,
               "cases": cases, "intro_example": named}, file, indent=1)
    file.write("\n")

print("Wrote", NDCG_OUTPUT, "with", len(cases), "cases; intro example:",
      {key: round(value, 4) for key, value in named.items()})
