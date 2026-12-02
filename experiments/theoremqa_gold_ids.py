import json

import pandas as pd
from huggingface_hub import hf_hub_download


# Tests the one documented deviation in Cohere's release-2 reproduction:
# BRIGHT qrel-nDCG@10 on TheoremQA Theorems (14 cells, 11 means). Upstream
# attributes it to gold ids from a later xlangai/BRIGHT revision. We rescore
# those cells with the later gold ids through upstream's own scoring code.
#
# Run from the repository root after the README setup, which clones the
# pinned upstream code and runs its `fetch_data.py leaderboards` step.
# Upstream's experiment scripts are not a package, so the command puts
# their directory on PYTHONPATH:
#   PYTHONPATH=upstream-rcp/experiments python -m experiments.theoremqa_gold_ids

BRIGHT = "xlangai/BRIGHT"
HUB_REVISION = "a75a0eb483f6a5233a6efc2d63d71540a4443dfb"      # 2024-06-18, used by mteb and the hub
LATER_REVISION = "2f6b290f434db48132b60002bbc9bae7b5efd7cf"    # 2024-07-14, first revision with the later gold ids
EXAMPLES = "examples/theoremqa_theorems-00000-of-00001.parquet"
DATASET = "theoremqa_theorems"
DATA_DIRECTORY = "data/raw/bright"
OUTPUT = "results/bright/theoremqa_gold_ids"


def gold_ids(revision):
    path = hf_hub_download(
        BRIGHT, EXAMPLES, repo_type="dataset", revision=revision,
        local_dir=f"{DATA_DIRECTORY}/{revision}", token=False
    )
    examples = pd.read_parquet(path)

    # gold_ids repeats ids, so compare sets.
    return {
        query_id: set(ids)
        for query_id, ids in zip(examples["id"], examples["gold_ids"], strict=True)
    }


def leaderboard(per_query):
    # Same aggregation as upstream leaderboards.check_table.
    per_dataset = per_query.groupby(["reranker", "dataset"])["qrel_ndcg10"].mean() * 100
    return per_dataset, per_dataset.groupby("reranker").mean()


if __name__ == "__main__":
    import leaderboards
    from checks import paper_values

    hub_positives, gains = leaderboards._qrels("rcp-ndcg-bright", DATASET)

    if len(hub_positives) != 58:
        raise ValueError("Expected 58 TheoremQA Theorems queries on the hub")

    hub_gold = gold_ids(HUB_REVISION)
    later_gold = gold_ids(LATER_REVISION)

    # The hub qrels must be exactly the hub revision's gold ids.
    for query_id, positives in hub_positives.items():
        if hub_gold[query_id] != set(positives):
            raise ValueError(f"Hub qrels differ from {HUB_REVISION} on {query_id}")

    changed = sum(later_gold[query_id] != hub_gold[query_id] for query_id in hub_positives)

    if changed != 27:
        raise ValueError(f"Expected 27 of 58 changed gold sets, found {changed}")

    # Upstream's per-query scores; swap only the TheoremQA Theorems positives.
    per_query = leaderboards.per_query("bright")
    runs = leaderboards._runs("rcp-ndcg-bright", DATASET)
    later_positives = {
        query_id: {document: 1.0 for document in later_gold[query_id]}
        for query_id in hub_positives
    }
    rescored = pd.DataFrame(
        list(leaderboards._score_subset("bright", DATASET, runs, later_positives, gains)),
        columns=per_query.columns
    )
    later_per_query = pd.concat([per_query[per_query["dataset"] != DATASET], rescored])

    hub_cells, hub_means = leaderboard(per_query)
    later_cells, later_means = leaderboard(later_per_query)

    paper = paper_values()["leaderboards"]["bright"]["qrel_ndcg10"]

    rows = []

    for reranker, cells in paper.items():
        for cell, hub_value, later_value in [
            (DATASET, hub_cells[(reranker, DATASET)], later_cells[(reranker, DATASET)]),
            ("mean", hub_means[reranker], later_means[reranker])
        ]:
            printed = cells[cell]
            rows.append({
                "reranker": reranker,
                "cell": cell,
                "paper": printed,
                "hub_qrel": hub_value,
                "later_revision": later_value,
                "hub_matches_paper": round(hub_value, 1) == printed,
                "later_matches_paper": round(later_value, 1) == printed,
                "later_minus_paper": later_value - printed
            })

    table = pd.DataFrame(rows)

    summary = {
        "hub_revision": HUB_REVISION,
        "later_revision": LATER_REVISION,
        "queries": len(hub_positives),
        "changed_gold_sets": changed,
        "values": len(table),
        "hub_matches": int(table["hub_matches_paper"].sum()),
        "later_matches": int(table["later_matches_paper"].sum()),
        "max_abs_later_minus_paper": float(table["later_minus_paper"].abs().max())
    }

    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))

    table.to_csv(f"{OUTPUT}.csv", index=False, mode="x")

    with open(f"{OUTPUT}_summary.json", "x") as file:
        json.dump(summary, file, indent=2)
