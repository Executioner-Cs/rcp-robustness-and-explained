import hashlib
import json

import numpy as np
import pandas as pd

from src.calibration import fit_all_queries
from src.gain import rcp_gain
from src.metrics import ndcg


REVISION = "cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e"

CRITERION_COLUMNS = ["C1", "C2", "C3", "C4", "C5"]

DEVELOPMENT_TASKS = (
    "NanoFiQA2018Retrieval",
    "NanoFEVERRetrieval",
    "NanoNFCorpusRetrieval"
)

# Paths are relative to the repository root; run from there.
DATA_DIR = f"upstream-rcp/experiments/data/rcp-ndcg-nanobeir/{REVISION}"
RAW_DIR = f"data/raw/nanobeir/{REVISION}"

# SHA-256 of every released file load_task reads, recorded 2026-12-02.
# A mismatch means the local copy is not the released bytes.
DATA_SHA256 = {
    f"{DATA_DIR}/provenance/runs/NanoFiQA2018Retrieval.parquet":
        "4240eb3f1d395a55406f287428cdce408edb5e9c88f00addeba366e459e4a92c",
    f"{DATA_DIR}/provenance/runs/NanoFEVERRetrieval.parquet":
        "a75e77b03b191cb1c8f596faf2a68808d41284918deed4deab97df3210c1db1c",
    f"{DATA_DIR}/provenance/runs/NanoNFCorpusRetrieval.parquet":
        "9ca3e89a5b5c37f4a2f5be007d7c11ecaf00f6668ebbeafb678855ec8342196d",
    f"{RAW_DIR}/provenance/judge_criteria/NanoFiQA2018Retrieval.parquet":
        "88c209d22ca4633e89ec2ca69dd4bb9238e2cd62ad5b13406869859f0742ed9c",
    f"{RAW_DIR}/provenance/judge_criteria/NanoFEVERRetrieval.parquet":
        "f889e00c9a9378a35b2faf54a7c2a4a94edbddd4bd4709a551c3f6d02f9009a6",
    f"{RAW_DIR}/provenance/judge_criteria/NanoNFCorpusRetrieval.parquet":
        "abcc47f0c8525c30a16ced6954b2cb2d46ef144058957fc6a772c579d68bdc5f",
    # Validation tasks, downloaded after the protocol-freeze tag.
    f"{DATA_DIR}/provenance/runs/NanoDBPediaRetrieval.parquet":
        "12ba7d9036c70449b0bf61ffdda42483fca23db34cf3603f33c3ae9ff98a6514",
    f"{RAW_DIR}/provenance/judge_criteria/NanoDBPediaRetrieval.parquet":
        "ff1c852629ad931c8a49c834b3bcb7b819ca5d524a54431a3585ace11dba268c",
    f"{DATA_DIR}/provenance/runs/NanoArguAnaRetrieval.parquet":
        "9b8325287660bdea7499e54ccab2282f5b1125aa1d4155e8532822012f110d61",
    f"{RAW_DIR}/provenance/judge_criteria/NanoArguAnaRetrieval.parquet":
        "0e2ab5094cf73352583594c641b8315b87c930ae6c32ec58f01593c7aa87e852",
    f"{DATA_DIR}/provenance/runs/NanoMSMARCORetrieval.parquet":
        "dcc01dbcdbb45214e6f8927957e6253022101f838c37db0ff79527cb9546abdf",
    f"{RAW_DIR}/provenance/judge_criteria/NanoMSMARCORetrieval.parquet":
        "f4bf2ca3bc9c13705149f202219f1cdae11e9348f81e2dd2b96f56d524de3fe0",
    f"{DATA_DIR}/provenance/runs/NanoTouche2020Retrieval.parquet":
        "2e12ce65a56bdf9fcfcbfa5b909bcaa0717a1e343548c8200e19ffb7db67adba",
    f"{RAW_DIR}/provenance/judge_criteria/NanoTouche2020Retrieval.parquet":
        "2e3d1296a0e166f6a3bfb4f91e6550b59fbb4d38c639b38f641bdbd6ca1ea02c",
    # Held-out tasks, downloaded after the validation report was committed.
    f"{DATA_DIR}/provenance/runs/NanoClimateFeverRetrieval.parquet":
        "eb22a5c70119d4be0ebc557886b24114fce74ad29f1a58fd4128bd17ab8899d9",
    f"{RAW_DIR}/provenance/judge_criteria/NanoClimateFeverRetrieval.parquet":
        "41fb0d1adc784f2c31581f0ed731eec9089c798949a443d07ec29faee753a927",
    f"{DATA_DIR}/provenance/runs/NanoQuoraRetrieval.parquet":
        "998e98b1f616f33776ad4204e5e21a7dc120ba8d57515f056873621062dc794b",
    f"{RAW_DIR}/provenance/judge_criteria/NanoQuoraRetrieval.parquet":
        "7f79afae39115d78bbd8ded27815629ab3a8ca3f6625b3f5fabf9d45e16ccb32",
    f"{DATA_DIR}/provenance/runs/NanoNQRetrieval.parquet":
        "e7ab9a542f04a0769a3f3ca80e52798a53af0109f76b3cd77412216f920ba2b6",
    f"{RAW_DIR}/provenance/judge_criteria/NanoNQRetrieval.parquet":
        "ca57cf6394ef1e0c8e3f28832997b473aff4b551469fb98ffcc71b1338bd7840",
    f"{DATA_DIR}/provenance/runs/NanoSCIDOCSRetrieval.parquet":
        "fbe88db46c6517a68160f643ca24808935c6d0bc8bf6a9b7407d191fb1a78216",
    f"{RAW_DIR}/provenance/judge_criteria/NanoSCIDOCSRetrieval.parquet":
        "e17083e4256d0aa946c35a1e568efd0a116bc29b62b8bdde157f131ced4c11a4",
    f"{DATA_DIR}/provenance/runs/NanoSciFactRetrieval.parquet":
        "a9db3af5abafae21556b6a6bc20810fd564e69a61e481e04202751f33641bf67",
    f"{RAW_DIR}/provenance/judge_criteria/NanoSciFactRetrieval.parquet":
        "20e1ee6e52fa6af9eef02a5d00ae5abce37e0e557af825943b53b9200569086a",
    f"{DATA_DIR}/provenance/runs/NanoHotpotQARetrieval.parquet":
        "8b7daec13965bc171f072b29bde94d4682df4a2ae49e79cca716ceb57d911d2d",
    f"{RAW_DIR}/provenance/judge_criteria/NanoHotpotQARetrieval.parquet":
        "b56cf6c0d7008f32666fa77a3bc907ab9e7417e0ac12c8311f51d49b52ccdd18",
    f"{RAW_DIR}/provenance/item_params.qwen35.json":
        "4dc636324d72b4cd85a0c6a48370cdf8bc614754fbc20b5856f17a7b453db086",
}


def check_sha256(path, expected):
    with open(path, "rb") as file:
        actual = hashlib.sha256(file.read()).hexdigest()

    if actual != expected:
        raise ValueError(
            f"{path} does not match the released file "
            f"(sha256 {actual}, expected {expected})"
        )


def check(condition, message):
    # Explicit check instead of assert, which python -O removes.
    if not condition:
        raise ValueError(message)


# Task split of references/research_design.md section 10 (seed 20261127).
VALIDATION_TASKS = (
    "NanoDBPediaRetrieval",
    "NanoArguAnaRetrieval",
    "NanoMSMARCORetrieval",
    "NanoTouche2020Retrieval"
)

HELD_OUT_TASKS = (
    "NanoClimateFeverRetrieval",
    "NanoQuoraRetrieval",
    "NanoNQRetrieval",
    "NanoSCIDOCSRetrieval",
    "NanoSciFactRetrieval",
    "NanoHotpotQARetrieval"
)


def load_task(task):
    runs_path = f"{DATA_DIR}/provenance/runs/{task}.parquet"
    judgments_path = (
        f"{RAW_DIR}/provenance/judge_criteria/{task}.parquet"
    )
    parameters_path = f"{RAW_DIR}/provenance/item_params.qwen35.json"

    # A task is usable only once its files' hashes are committed above;
    # reserved tasks stay locked until PROTOCOL.md allows their download.
    if runs_path not in DATA_SHA256 or judgments_path not in DATA_SHA256:
        raise ValueError(
            f"Task {task} is not an approved task: its data hashes are not recorded"
        )

    for path in (runs_path, judgments_path, parameters_path):
        check_sha256(path, DATA_SHA256[path])

    runs = pd.read_parquet(runs_path)

    judgments = pd.read_parquet(judgments_path)

    with open(parameters_path) as file:
        parameters = json.load(file)

    gamma = np.array(parameters["gamma"])
    beta = np.array(parameters["beta"])

    judges = runs[runs["is_judge"] == True]

    tournament = judges[
        judges["model"].str.contains("tournament")
    ].rename(
        columns={"score": "tournament_score"}
    )

    candidates = tournament[
        ["query-id", "corpus-id", "tournament_score"]
    ].copy()

    rerankers = runs[
        runs["is_judge"] == False
    ].rename(
        columns={"score": "model_score"}
    )

    # Rubric answers outside the evaluation pool never enter a metric.
    # NanoArguAna has 142 such rows (21 pairs): the query's own argument,
    # which its protocol excludes, and one duplicate argument.
    in_pool = judgments.merge(
        candidates[["query-id", "corpus-id"]].assign(in_pool=True),
        on=["query-id", "corpus-id"],
        how="left"
    )["in_pool"].notna().to_numpy()

    judgments = judgments[in_pool]

    observations = judgments.merge(
        candidates,
        on=["query-id", "corpus-id"],
        how="left",
        validate="many_to_one"
    )

    # Validate the released observations and item parameters.
    check(not observations.empty, "No judge observations")
    check(not candidates.empty, "No tournament candidates")
    check(not rerankers.empty, "No reranker runs")

    check(
        observations["tournament_score"].notna().all(),
        "Judged pair has no tournament score"
    )
    check(
        observations[CRITERION_COLUMNS].isin([0, 1]).all().all(),
        "Criterion judgments must be 0 or 1"
    )
    check(
        observations["finish_reason"].eq("stop").all(),
        "Judge call did not finish with 'stop'"
    )

    check(
        gamma.shape == beta.shape == (len(CRITERION_COLUMNS),),
        "Item parameters must have one value per criterion"
    )
    check(np.isfinite(gamma).all(), "Nonfinite gamma")
    check(np.isfinite(beta).all(), "Nonfinite beta")
    check((gamma > 0).all(), "Gamma must be positive")

    check(
        np.isfinite(candidates["tournament_score"]).all(),
        "Nonfinite tournament score"
    )
    check(
        np.isfinite(rerankers["model_score"]).all(),
        "Nonfinite reranker score"
    )

    check(
        not candidates.duplicated(["query-id", "corpus-id"]).any(),
        "Duplicate tournament candidate pairs"
    )

    check(
        not rerankers.duplicated(
            ["model", "query-id", "corpus-id"]
        ).any(),
        "Duplicate reranker candidate pairs"
    )

    check(
        not observations.duplicated(
            ["query-id", "call_index", "corpus-id"]
        ).any(),
        "Duplicate judge observations"
    )

    # The three development tasks use complete released
    # RCP evaluation pools. Preserve the candidate universe.
    candidate_pairs = set(
        zip(candidates["query-id"], candidates["corpus-id"])
    )

    judgment_pairs = set(
        zip(observations["query-id"], observations["corpus-id"])
    )

    reranker_pairs = set(
        zip(rerankers["query-id"], rerankers["corpus-id"])
    )

    check(
        judgment_pairs == candidate_pairs,
        "Judged pairs differ from the tournament candidate pool"
    )
    check(
        reranker_pairs == candidate_pairs,
        "Reranker pairs differ from the tournament candidate pool"
    )

    candidate_counts = candidates.groupby("query-id").size()

    run_counts = rerankers.groupby(
        ["model", "query-id"]
    ).size()

    check(
        len(run_counts) == (
            rerankers["model"].nunique() * len(candidate_counts)
        ),
        "Some reranker is missing a query"
    )

    check(
        all(
            count == candidate_counts[query_id]
            for (model, query_id), count in run_counts.items()
        ),
        "Some reranker does not score the full pool of a query"
    )

    return observations, candidates, rerankers, gamma, beta


def judged_pool_sizes(task):
    # Pool size at judging time, which fixes the rubric window schedule.
    # It equals the evaluation pool except for NanoArguAna, whose own-argument
    # documents were judged but leave the evaluation pool.
    path = f"{RAW_DIR}/provenance/judge_criteria/{task}.parquet"
    check_sha256(path, DATA_SHA256[path])

    judgments = pd.read_parquet(path, columns=["query-id", "corpus-id"])

    return judgments.groupby("query-id")["corpus-id"].nunique()


def score_queries(
    parameters,
    candidates,
    rerankers,
    gamma,
    beta,
    k=10
):
    if set(parameters["query-id"]) != set(candidates["query-id"]):
        raise ValueError(
            "Calibration queries do not match the evaluation pool"
        )

    calibrated = candidates.merge(
        parameters[["query-id", "tau", "alpha"]],
        on="query-id",
        how="left",
        validate="many_to_one"
    )

    check(
        np.isfinite(calibrated[["tau", "alpha"]]).all().all(),
        "Nonfinite calibration parameters"
    )
    check((calibrated["tau"] > 0).all(), "Tau must be positive")

    calibrated["theta"] = (
        calibrated["tau"] * calibrated["tournament_score"]
        + calibrated["alpha"]
    )

    calibrated["gain"] = calibrated["theta"].apply(
        lambda theta: rcp_gain(theta, gamma, beta)
    )

    # Gains are weighted means of probabilities; outside [0, 1] is a bug.
    if not calibrated["gain"].between(0, 1).all():
        raise RuntimeError("Gain outside [0, 1]")

    evaluation = rerankers.merge(
        calibrated[["query-id", "corpus-id", "gain"]],
        on=["query-id", "corpus-id"],
        how="left",
        validate="many_to_one"
    )

    if evaluation.empty or evaluation["gain"].isna().any():
        raise ValueError(
            "Reranker scores contain missing or unknown candidate pairs"
        )

    if evaluation.duplicated(
        ["model", "query-id", "corpus-id"]
    ).any():
        raise ValueError(
            "Duplicate reranker candidate pairs"
        )

    candidate_counts = candidates.groupby("query-id").size()

    run_counts = evaluation.groupby(
        ["model", "query-id"]
    ).size()

    expected_run_count = (
        evaluation["model"].nunique() * len(candidate_counts)
    )

    if len(run_counts) != expected_run_count or not all(
        count == candidate_counts[query_id]
        for (model, query_id), count in run_counts.items()
    ):
        raise ValueError(
            "Every reranker must score the full pool for every query"
        )

    results = []

    for (model, query_id), group in evaluation.groupby(
        ["model", "query-id"]
    ):
        score = ndcg(
            group["model_score"].tolist(),
            group["gain"].tolist(),
            k=k
        )

        results.append([
            model,
            query_id,
            score
        ])

    results = pd.DataFrame(
        results,
        columns=["model", "query-id", "rcp_ndcg"]
    )

    if not results["rcp_ndcg"].between(0, 1 + 1e-12).all():
        raise RuntimeError("RCP-nDCG outside [0, 1]")

    return results


def evaluate(
    observations,
    candidates,
    rerankers,
    gamma,
    beta,
    k=10
):
    if (
        observations.empty
        or set(observations["query-id"]) != set(candidates["query-id"])
    ):
        raise ValueError(
            "Calibration evidence must cover every evaluation query"
        )

    fits = pd.DataFrame(
        fit_all_queries(
            observations,
            CRITERION_COLUMNS,
            gamma,
            beta
        )
    )

    failed_queries = fits.loc[
        ~fits["converged"],
        "query-id"
    ].tolist()

    if failed_queries:
        raise RuntimeError(
            f"Calibration did not converge for queries: {failed_queries}"
        )

    results = score_queries(
        fits,
        candidates,
        rerankers,
        gamma,
        beta,
        k
    )

    return results, fits