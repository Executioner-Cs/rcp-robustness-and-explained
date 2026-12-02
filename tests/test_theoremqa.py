import json

import pandas as pd

from experiments.theoremqa_gold_ids import leaderboard


def test_leaderboard_aggregation():
    # Cells are per-dataset means x 100; the reranker mean averages cells,
    # not queries, as in upstream leaderboards.check_table.
    per_query = pd.DataFrame({
        "reranker": ["a", "a", "a", "b", "b", "b"],
        "dataset": ["x", "x", "y", "x", "x", "y"],
        "qrel_ndcg10": [0.2, 0.4, 0.9, 0.0, 1.0, 0.5]
    })

    cells, means = leaderboard(per_query)

    assert abs(cells[("a", "x")] - 30.0) < 1e-12
    assert abs(cells[("a", "y")] - 90.0) < 1e-12
    assert abs(means["a"] - 60.0) < 1e-12
    assert abs(means["b"] - 50.0) < 1e-12

    print("Leaderboard aggregation matches upstream's rule.")


def test_saved_result_is_consistent():
    try:
        table = pd.read_csv("results/bright/theoremqa_gold_ids.csv")
        with open("results/bright/theoremqa_gold_ids_summary.json") as file:
            summary = json.load(file)

    except FileNotFoundError:
        raise FileNotFoundError(
            "results/bright is missing: run the TheoremQA command in README.md "
            "or unpack the results archive described in README.md"
        )

    matches = (table["later_revision"].round(1) == table["paper"]).sum()

    assert len(table) == 28
    assert matches == summary["later_matches"]
    assert (table["hub_qrel"].round(1) == table["paper"]).sum() == summary["hub_matches"]

    print("Saved TheoremQA result is internally consistent.")


if __name__ == "__main__":
    test_leaderboard_aggregation()
    test_saved_result_is_consistent()
    print("All TheoremQA checks passed.")
