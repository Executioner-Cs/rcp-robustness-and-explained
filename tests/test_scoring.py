
import json
import math

import numpy as np
import pandas as pd

from src.gain import rcp_gain
from src.metrics import ndcg

from src.pipeline import (
    REVISION,
    DEVELOPMENT_TASKS,
    CRITERION_COLUMNS,
    DATA_SHA256,
    check_sha256,
    load_task,
    score_queries
)

from src.sampling import sample_calls, sample_phase_calls


def test_gain_formula_and_edge_cases():
    gamma = np.array([1.0, 2.0])
    beta = np.array([0.0, 1.0])

    expected = (0.5 + 2.0 / (1 + math.exp(2.0))) / 3.0
    assert math.isclose(
        rcp_gain(0.0, gamma, beta),
        expected,
        rel_tol=1e-15
    )

    assert rcp_gain(-1000.0, gamma, beta) == 0.0
    assert rcp_gain(1000.0, gamma, beta) == 1.0

    for theta in np.linspace(-50, 50, 101):
        assert 0.0 <= rcp_gain(theta, gamma, beta) <= 1.0

    try:
        rcp_gain(0.0, gamma, beta[:1])
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Mismatched gamma and beta lengths must raise"
        )


def test_ndcg_rankings_and_ties():
    assert ndcg(
        [3, 2, 1], [1.0, 0.5, 0.0], k=3
    ) == 1.0

    assert math.isclose(
        ndcg([1, 2, 3], [1.0, 0.0, 0.0], k=3),
        0.5
    )

    # Average the entire tied group before applying
    # the top-k cutoff.
    assert math.isclose(
        ndcg([3, 2, 2], [0.0, 1.0, 0.0], k=2),
        0.5 / math.log2(3)
    )

    assert ndcg(
        [3, 2, 1], [0.0, 0.0, 0.0]
    ) == 0.0

    try:
        ndcg([3, 2], [1.0, 0.5, 0.0])
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Mismatched scores and gains lengths must raise"
        )


def test_mixed_sampling_preserves_complete_windows():
    rows = [
        (query_id, call_index, document_id)
        for query_id in ["q1", "q2", "q3"]
        for call_index in range(4)
        for document_id in ["d1", "d2"]
    ]

    observations = pd.DataFrame(
        rows,
        columns=["query-id", "call_index", "corpus-id"]
    )

    sample = sample_calls(
        observations,
        fraction=0.5,
        seed=7
    )

    assert set(sample["query-id"]) == {
        "q1", "q2", "q3"
    }

    assert (
        sample.groupby("query-id")["call_index"]
        .nunique() == 2
    ).all()

    assert (
        sample.groupby(["query-id", "call_index"])
        .size() == 2
    ).all()

    assert sample.equals(
        sample_calls(
            observations,
            fraction=0.5,
            seed=7
        )
    )

    assert sample_calls(
        observations,
        fraction=1.0,
        seed=7
    ).equals(observations)

    for fraction in [0.0, -0.1, 1.5]:
        try:
            sample_calls(
                observations,
                fraction=fraction,
                seed=7
            )
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Fraction {fraction} must raise"
            )


def test_phase_sampling_counts_and_nested_budgets():
    # Query q2 is missing one scheduled window
    # in each phase.
    rows = [
        (query_id, call_index, document_id)
        for query_id in ["q1", "q2"]
        for call_index in range(100)
        if not (
            query_id == "q2"
            and call_index in (10, 99)
        )
        for document_id in ["a", "b"]
    ]

    observations = pd.DataFrame(
        rows,
        columns=["query-id", "call_index", "corpus-id"]
    )

    original = observations.copy()

    pool_sizes = {
        "q1": 150,
        "q2": 150
    }

    def get_selected_calls(sample, query_id):
        return set(
            sample.loc[
                sample["query-id"] == query_id,
                "call_index"
            ]
        )

    phase_one_only = sample_phase_calls(
        observations,
        pool_sizes,
        1.0,
        0.0,
        seed=3
    )

    reduced_phase_one = sample_phase_calls(
        observations,
        pool_sizes,
        0.5,
        0.0,
        seed=3
    )

    reduced_phase_two = sample_phase_calls(
        observations,
        pool_sizes,
        1.0,
        0.5,
        seed=3
    )

    smaller_sample = sample_phase_calls(
        observations,
        pool_sizes,
        1.0,
        0.25,
        seed=3
    )

    full_sample = sample_phase_calls(
        observations,
        pool_sizes,
        1.0,
        1.0,
        seed=3
    )

    for query_id in pool_sizes:

        available_calls = get_selected_calls(
            observations,
            query_id
        )

        phase_one_calls = (
            available_calls & set(range(50))
        )

        phase_two_calls = (
            available_calls - phase_one_calls
        )

        assert get_selected_calls(
            phase_one_only,
            query_id
        ) == phase_one_calls

        selected_phase_one = get_selected_calls(
            reduced_phase_one,
            query_id
        )

        assert selected_phase_one <= phase_one_calls

        assert len(selected_phase_one) == round(
            len(phase_one_calls) * 0.5
        )

        selected_calls = get_selected_calls(
            reduced_phase_two,
            query_id
        )

        assert phase_one_calls <= selected_calls
        assert selected_calls <= available_calls

        assert len(
            selected_calls - phase_one_calls
        ) == round(
            len(phase_two_calls) * 0.5
        )

        assert get_selected_calls(
            smaller_sample,
            query_id
        ) <= selected_calls

    for sample in [
        phase_one_only,
        reduced_phase_one,
        reduced_phase_two,
        smaller_sample,
        full_sample
    ]:

        assert set(sample["query-id"]) == set(
            pool_sizes
        )

        assert (
            sample.groupby(
                ["query-id", "call_index"]
            ).size() == 2
        ).all()

    assert reduced_phase_two.equals(
        sample_phase_calls(
            observations,
            pool_sizes,
            1.0,
            0.5,
            seed=3
        )
    )

    assert full_sample.equals(observations)
    assert observations.equals(original)

    for phase_one_fraction, phase_two_fraction in [
        (0.0, 0.5),
        (1.5, 0.0),
        (1.0, -0.1),
        (1.0, 1.5),
        (float("nan"), 0.0)
    ]:

        try:
            sample_phase_calls(
                observations,
                pool_sizes,
                phase_one_fraction,
                phase_two_fraction,
                seed=3
            )

        except ValueError:
            pass

        else:
            raise AssertionError(
                "Invalid phase fractions must raise"
            )

    empty_sample = sample_phase_calls(
        observations.iloc[:0],
        {},
        1.0,
        0.5,
        seed=3
    )

    assert empty_sample.empty

    try:
        sample_phase_calls(
            observations.iloc[:0],
            pool_sizes,
            1.0,
            0.5,
            seed=3
        )

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Missing evaluation queries must raise"
        )


def test_phase_boundary_changes_with_pool_size():

    observations = pd.DataFrame({
        "query-id": ["q1"] * 40,
        "call_index": list(range(40)),
        "corpus-id": ["d1"] * 40
    })

    pool_sizes = {"q1": 60}

    phase_one_only = sample_phase_calls(
        observations,
        pool_sizes,
        phase_one_fraction=1.0,
        phase_two_fraction=0.0,
        seed=42
    )

    assert set(
        phase_one_only["call_index"]
    ) == set(range(20))

    # A 60-document pool has slots 0-39.
    # Phase 1 occupies slots 0-19.
    invalid_observations = observations.copy()

    invalid_observations.loc[
        0, "call_index"
    ] = 40

    missing_phase_one = observations[
        observations["call_index"] >= 20
    ]

    for invalid_sample in [
        invalid_observations,
        missing_phase_one
    ]:

        try:
            sample_phase_calls(
                invalid_sample,
                pool_sizes,
                1.0,
                0.5,
                seed=42
            )

        except ValueError:
            pass

        else:
            raise AssertionError(
                "Invalid schedule or missing Phase 1 "
                "must raise"
            )


def test_fiqa_phase_membership_and_coverage():

    observations, candidates, _, _, _ = load_task(
        "NanoFiQA2018Retrieval"
    )

    pool_sizes = candidates.groupby(
        "query-id"
    ).size()

    assert (pool_sizes == 150).all()

    candidate_pairs = set(
        candidates[
            ["query-id", "corpus-id"]
        ].itertuples(
            index=False,
            name=None
        )
    )

    phase_one_only = sample_phase_calls(
        observations,
        pool_sizes,
        1.0,
        0.0,
        seed=42
    )

    placements = phase_one_only.groupby(
        ["query-id", "corpus-id"]
    ).size()

    assert set(placements.index) == candidate_pairs

    assert placements.max() - placements.min() <= 2

    assert phase_one_only["call_index"].max() < 50

    assert set(
        phase_one_only["query-id"]
    ) == set(
        candidates["query-id"]
    )

    # The Phase 2 score spread is a dataset diagnostic,
    # not a sampling invariant.
    spread = observations.groupby(
        ["query-id", "call_index"]
    )["tournament_score"].agg(
        lambda scores: scores.max() - scores.min()
    )

    call_indices = spread.index.get_level_values(
        "call_index"
    )

    phase_one_spread = spread[
        call_indices < 50
    ].mean()

    phase_two_spread = spread[
        call_indices >= 50
    ].mean()

    judgment_coverage = (
        len(placements) / len(candidate_pairs)
    )

    number_of_windows = phase_one_only.groupby(
        ["query-id", "call_index"]
    ).ngroups

    print(
        f"FiQA Phase 1 only: "
        f"{number_of_windows} windows, "
        f"judgment coverage {judgment_coverage:.3f}"
    )

    print(
        f"Mean BT range: "
        f"Phase 1 {phase_one_spread:.2f}, "
        f"Phase 2 {phase_two_spread:.2f}"
    )

    # Historical pilot window count, not an exact
    # sample-identity check.
    legacy_sample = sample_calls(
        observations,
        fraction=0.5,
        seed=42
    )

    assert legacy_sample.groupby(
        ["query-id", "call_index"]
    ).ngroups == 2499


def test_released_gain_reconstruction():

    revision = (
        "cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e"
    )

    with open(
        f"data/raw/nanobeir/{revision}/"
        "provenance/item_params.qwen35.json"
    ) as file:
        params = json.load(file)

    qrels = pd.read_parquet(
        "upstream-rcp/experiments/data/"
        f"rcp-ndcg-nanobeir/{revision}/"
        "NanoFiQA2018Retrieval/qrels.parquet"
    )

    gains = qrels["theta"].apply(
        lambda theta: rcp_gain(
            theta,
            params["gamma"],
            params["beta"]
        )
    )

    assert len(qrels) == 7500

    assert np.max(
        np.abs(gains - qrels["gain"])
    ) <= 1e-12


def test_development_task_scoring():

    data_dir = (
        "upstream-rcp/experiments/data/"
        f"rcp-ndcg-nanobeir/{REVISION}"
    )

    expected_windows = {
        "NanoFiQA2018Retrieval": 4995,
        "NanoFEVERRetrieval": 4993,
        "NanoNFCorpusRetrieval": 4993
    }

    expected_placements = {
        "NanoFiQA2018Retrieval": 49950,
        "NanoFEVERRetrieval": 49930,
        "NanoNFCorpusRetrieval": 49930
    }

    for task in DEVELOPMENT_TASKS:

        print("\n" + "=" * 60)
        print(task)
        print("=" * 60)

        observations, candidates, rerankers, gamma, beta = (
            load_task(task)
        )

        query_ids = sorted(
            candidates["query-id"].unique()
        )

        assert len(query_ids) == 50
        assert len(candidates) == 7500

        assert rerankers["model"].nunique() == 14
        assert len(rerankers) == 105000

        assert (
            len(observations)
            == expected_placements[task]
        )

        assert observations[CRITERION_COLUMNS].isin(
            [0, 1]
        ).all().all()

        pool_sizes = candidates.groupby(
            "query-id"
        ).size()

        assert (pool_sizes == 150).all()

        window_sizes = observations.groupby(
            ["query-id", "call_index"]
        ).size()

        assert (
            len(window_sizes)
            == expected_windows[task]
        )

        assert (window_sizes == 10).all()

        # Verify released calibrated qrels.
        qrels = pd.read_parquet(
            f"{data_dir}/{task}/qrels.parquet"
        )

        keys = ["query-id", "corpus-id"]

        assert not qrels.duplicated(keys).any()

        candidate_pairs = set(
            candidates[keys].itertuples(
                index=False,
                name=None
            )
        )

        qrel_pairs = set(
            qrels[keys].itertuples(
                index=False,
                name=None
            )
        )

        # Every calibrated candidate must have
        # a released qrel.
        assert candidate_pairs <= qrel_pairs

        if task == "NanoNFCorpusRetrieval":

            # NFCorpus contains additional conventional
            # relevance judgments outside the released
            # RCP calibration candidate pool.
            qrel_membership = qrels.merge(
                candidates[keys],
                on=keys,
                how="left",
                indicator=True,
                validate="one_to_one"
            )

            extra_qrels = qrel_membership[
                qrel_membership["_merge"] == "left_only"
            ]

            assert len(qrels) == 8167
            assert len(extra_qrels) == 667

            # These documents have conventional
            # relevance but no calibrated theta.
            assert extra_qrels["score"].eq(1).all()

            assert extra_qrels["gain"].eq(
                0.0
            ).all()

            assert extra_qrels["theta"].isna().all()

            expected_extra_counts = {
                "PLAIN-1288": 46,
                "PLAIN-1409": 103,
                "PLAIN-1909": 313,
                "PLAIN-2051": 205
            }

            actual_extra_counts = (
                extra_qrels.groupby("query-id")
                .size()
                .to_dict()
            )

            assert (
                actual_extra_counts
                == expected_extra_counts
            )

            # Restrict only the in-memory calibration
            # verification to the released RCP pool.
            #
            # The original qrel files are not modified.
            # Additional zero-gain documents do not
            # change RCP ideal DCG at the evaluated cutoff.
            qrels = qrels.merge(
                candidates[keys],
                on=keys,
                how="inner",
                validate="one_to_one"
            )

            qrel_pairs = set(
                qrels[keys].itertuples(
                    index=False,
                    name=None
                )
            )

            print(
                "Additional conventional qrels:",
                len(extra_qrels)
            )

            print(
                "Additional qrels have zero RCP gain:",
                True
            )

            print(
                "Additional qrels have missing theta:",
                True
            )

        # After task-specific handling, the released
        # calibrated qrels must exactly match the
        # evaluation candidate universe.
        assert candidate_pairs == qrel_pairs
        assert len(qrels) == len(candidates)

        assert np.isfinite(qrels["theta"]).all()
        assert np.isfinite(qrels["gain"]).all()

        # Reconstruct gains from released theta
        # and published item parameters.
        reconstructed_gains = qrels["theta"].apply(
            lambda theta: rcp_gain(
                theta,
                gamma,
                beta
            )
        )

        gain_error = np.max(
            np.abs(
                reconstructed_gains - qrels["gain"]
            )
        )

        assert gain_error <= 1e-12

        # Reconstruct released affine query parameters.
        pool = candidates.merge(
            qrels[
                ["query-id", "corpus-id", "theta"]
            ],
            on=keys,
            validate="one_to_one"
        )

        parameters = []
        affine_errors = []

        for query_id, group in pool.groupby(
            "query-id"
        ):

            x = group["tournament_score"].to_numpy(
                dtype=float
            )

            theta = group["theta"].to_numpy(
                dtype=float
            )

            assert np.ptp(x) > 0

            tau, alpha = np.polyfit(
                x,
                theta,
                1
            )

            assert tau > 0

            reconstructed_theta = tau * x + alpha

            error = np.max(
                np.abs(
                    reconstructed_theta - theta
                )
            )

            affine_errors.append(error)

            parameters.append({
                "query-id": query_id,
                "tau": tau,
                "alpha": alpha
            })

        maximum_affine_error = max(affine_errors)

        assert maximum_affine_error <= 1e-12

        parameters = pd.DataFrame(parameters)

        # Evaluate with the existing scoring pipeline.
        scores = score_queries(
            parameters,
            candidates,
            rerankers,
            gamma,
            beta
        )

        assert len(scores) == 700

        assert not scores.duplicated(
            ["model", "query-id"]
        ).any()

        assert np.isfinite(
            scores["rcp_ndcg"]
        ).all()

        # Reference: score the released gains directly,
        # without reconstructing theta or calibration.
        reference_data = rerankers.merge(
            qrels[
                ["query-id", "corpus-id", "gain"]
            ],
            on=keys,
            how="left",
            validate="many_to_one"
        )

        assert reference_data["gain"].notna().all()

        reference_rows = []

        for (model, query_id), group in (
            reference_data.groupby(
                ["model", "query-id"]
            )
        ):

            reference_rows.append({
                "model": model,
                "query-id": query_id,
                "reference_ndcg": ndcg(
                    group["model_score"].tolist(),
                    group["gain"].tolist(),
                    k=10
                )
            })

        reference_scores = pd.DataFrame(
            reference_rows
        )

        comparison = scores.merge(
            reference_scores,
            on=["model", "query-id"],
            validate="one_to_one"
        )

        assert len(comparison) == 700

        score_error = np.max(
            np.abs(
                comparison["rcp_ndcg"]
                - comparison["reference_ndcg"]
            )
        )

        assert score_error <= 1e-12

        # Verify phase-aware evidence selection.
        phase_one = sample_phase_calls(
            observations,
            pool_sizes,
            phase_one_fraction=1.0,
            phase_two_fraction=0.0,
            seed=42
        )

        assert phase_one["call_index"].max() < 50

        assert set(
            phase_one["query-id"]
        ) == set(query_ids)

        phase_one_pairs = set(
            phase_one[keys].itertuples(
                index=False,
                name=None
            )
        )

        coverage = (
            len(phase_one_pairs)
            / len(candidate_pairs)
        )

        full_sample = sample_phase_calls(
            observations,
            pool_sizes,
            phase_one_fraction=1.0,
            phase_two_fraction=1.0,
            seed=42
        )

        pd.testing.assert_frame_equal(
            full_sample.sort_index(),
            observations.sort_index()
        )

        print("Queries:", len(query_ids))

        print(
            "Candidate pairs:",
            len(candidates)
        )

        print(
            "Rerankers:",
            rerankers["model"].nunique()
        )

        print(
            "Judgment placements:",
            len(observations)
        )

        print(
            "Available windows:",
            len(window_sizes)
        )

        print(
            "Released qrel pool matches:",
            True
        )

        print(
            "Maximum gain error:",
            gain_error
        )

        print(
            "Maximum affine error:",
            maximum_affine_error
        )

        print(
            "Maximum nDCG difference:",
            score_error
        )

        print(
            "Valid per-query scores:",
            len(scores)
        )

        print(
            "Phase 1 coverage:",
            coverage
        )

        print(
            "Development task validation passed."
        )

    # Tasks without recorded data hashes stay locked. (Held-out tasks were
    # unlocked only after the validation report, per PROTOCOL.md B1.)
    try:
        load_task("NanoUnreleasedRetrieval")

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Task without recorded hashes was not rejected"
        )

    print(
        "\nAll development task scoring checks passed."
    )


def test_released_data_hashes():
    # Every file load_task reads must match its recorded hash.
    for path, expected in DATA_SHA256.items():
        check_sha256(path, expected)

    # A wrong hash must be rejected, not ignored.
    path = next(iter(DATA_SHA256))

    try:
        check_sha256(path, "0" * 64)

    except ValueError:
        pass

    else:
        raise AssertionError(
            "Hash mismatch was not rejected"
        )

    print("Released data hashes verified.")


if __name__ == "__main__":

    test_released_data_hashes()
    test_gain_formula_and_edge_cases()
    test_ndcg_rankings_and_ties()
    test_mixed_sampling_preserves_complete_windows()
    test_phase_sampling_counts_and_nested_budgets()
    test_phase_boundary_changes_with_pool_size()
    test_fiqa_phase_membership_and_coverage()
    test_released_gain_reconstruction()
    test_development_task_scoring()

    print("All scoring checks passed.")
