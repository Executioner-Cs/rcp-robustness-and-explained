import numpy as np

from scipy.special import softmax

from src.calibration import calibration_loss

from src.joint_calibration import (
    joint_loss_gradient,
    joint_hessian,
    aggregate_judgments,
    ITEM_REGULARIZATION
)

from src.pipeline import load_task, CRITERION_COLUMNS


def check_gradient(
    parameters,
    bt_scores,
    judgments,
    query_indices,
    number_of_queries
):
    _, analytical = joint_loss_gradient(
        parameters,
        bt_scores,
        judgments,
        query_indices,
        number_of_queries
    )

    numerical = np.zeros_like(parameters)

    for index in range(len(parameters)):
        step = 1e-5 * max(
            1, abs(parameters[index])
        )

        upper = parameters.copy()
        lower = parameters.copy()

        upper[index] += step
        lower[index] -= step

        upper_loss, _ = joint_loss_gradient(
            upper,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        lower_loss, _ = joint_loss_gradient(
            lower,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        numerical[index] = (
            upper_loss - lower_loss
        ) / (2 * step)

    relative_error = (
        np.linalg.norm(analytical - numerical)
        / max(
            1,
            np.linalg.norm(analytical),
            np.linalg.norm(numerical)
        )
    )

    print("Relative gradient error:", relative_error)

    assert relative_error <= 1e-6


def test_synthetic_gradient():
    rng = np.random.default_rng(42)

    number_of_queries = 3
    number_of_criteria = 5

    bt_scores = rng.normal(size=60)

    judgments = rng.integers(
        0, 2, size=(60, number_of_criteria)
    )

    query_indices = np.repeat(
        np.arange(number_of_queries), 20
    )

    for scale in [0.1, 0.5, 1.0]:
        parameters = np.concatenate([
            rng.uniform(0.5, 2, number_of_queries),
            rng.normal(0, scale, number_of_queries),
            rng.normal(0, scale, number_of_criteria),
            rng.normal(0, scale, number_of_criteria)
        ])

        check_gradient(
            parameters,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )


def test_fixed_item_objective_equivalence():
    rng = np.random.default_rng(42)

    number_of_queries = 3
    number_of_criteria = 5

    bt_scores = rng.normal(size=60)

    judgments = rng.integers(
        0, 2, size=(60, number_of_criteria)
    )

    query_indices = np.repeat(
        np.arange(number_of_queries), 20
    )

    tau = rng.uniform(0.5, 2, number_of_queries)
    alpha = rng.normal(size=number_of_queries)

    gamma_raw = rng.normal(size=number_of_criteria)
    beta_raw = rng.normal(size=number_of_criteria)

    gamma = number_of_criteria * softmax(gamma_raw)
    beta = beta_raw - beta_raw.mean()

    parameters = np.concatenate([
        tau,
        alpha,
        gamma_raw,
        beta_raw
    ])

    joint_loss, _ = joint_loss_gradient(
        parameters,
        bt_scores,
        judgments,
        query_indices,
        number_of_queries
    )

    separate_loss = 0.0

    for query in range(number_of_queries):
        selected = query_indices == query

        separate_loss += calibration_loss(
            [tau[query], alpha[query]],
            bt_scores[selected],
            judgments[selected],
            gamma,
            beta
        )

    item_penalty = (
        0.5
        * judgments.size
        * ITEM_REGULARIZATION
        * (
            np.sum(gamma_raw ** 2)
            + np.sum(beta_raw ** 2)
        )
    )

    np.testing.assert_allclose(
        joint_loss,
        separate_loss + item_penalty,
        rtol=1e-12,
        atol=1e-10
    )

    print("Fixed-item objective equivalence passed")


def test_real_gradient():
    observations, _, _, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    query_ids = sorted(
        observations["query-id"].unique()
    )[:3]

    selected = observations[
        observations["query-id"].isin(query_ids)
    ]

    query_indices = selected["query-id"].map({
        query_id: index
        for index, query_id in enumerate(query_ids)
    }).to_numpy()

    bt_scores = selected[
        "tournament_score"
    ].to_numpy(dtype=float)

    judgments = selected[
        CRITERION_COLUMNS
    ].to_numpy(dtype=float)

    number_of_queries = len(query_ids)

    gamma_raw = np.log(gamma)
    gamma_raw -= gamma_raw.mean()

    for scale in [0.5, 1.0, 2.0]:
        parameters = np.concatenate([
            np.full(number_of_queries, scale),
            np.zeros(number_of_queries),
            gamma_raw * scale,
            beta * scale
        ])

        check_gradient(
            parameters,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )


def test_aggregation_and_hessian():
    rng = np.random.default_rng(42)

    number_of_queries = 5
    number_of_criteria = 5

    query_indices = np.repeat(
        np.arange(number_of_queries), 320
    )

    bt_scores = np.repeat(
        rng.normal(size=200), 8
    )

    judgments = rng.integers(
        0, 2, size=(1600, number_of_criteria)
    )

    scores, passes, indices, counts = aggregate_judgments(
        bt_scores,
        judgments,
        query_indices
    )

    assert counts.sum() == len(judgments)
    assert len(scores) == 200

    np.testing.assert_array_equal(
        passes.sum(axis=0),
        judgments.sum(axis=0)
    )

    for scale in [0.1, 0.5, 1.0]:

        parameters = np.concatenate([
            rng.uniform(0.5, 2, number_of_queries),
            rng.normal(
                0,
                scale,
                number_of_queries + 2 * number_of_criteria
            )
        ])

        original_loss, original_gradient = joint_loss_gradient(
            parameters,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        compressed_loss, compressed_gradient = joint_loss_gradient(
            parameters,
            scores,
            passes,
            indices,
            number_of_queries,
            counts
        )

        original_hessian = joint_hessian(
            parameters,
            bt_scores,
            judgments,
            query_indices,
            number_of_queries
        )

        compressed_hessian = joint_hessian(
            parameters,
            scores,
            passes,
            indices,
            number_of_queries,
            counts
        )

        np.testing.assert_allclose(
            original_loss,
            compressed_loss,
            atol=1e-10,
            rtol=1e-12
        )

        np.testing.assert_allclose(
            original_gradient,
            compressed_gradient,
            atol=1e-9,
            rtol=1e-10
        )

        np.testing.assert_allclose(
            original_hessian,
            compressed_hessian,
            atol=1e-9,
            rtol=1e-10
        )

        np.testing.assert_allclose(
            compressed_hessian,
            compressed_hessian.T,
            atol=1e-10,
            rtol=1e-12
        )

        numerical_hessian = np.zeros_like(
            compressed_hessian
        )

        for index in range(len(parameters)):

            step = 1e-5 * max(
                1, abs(parameters[index])
            )

            upper = parameters.copy()
            lower = parameters.copy()

            upper[index] += step
            lower[index] -= step

            _, upper_gradient = joint_loss_gradient(
                upper,
                scores,
                passes,
                indices,
                number_of_queries,
                counts
            )

            _, lower_gradient = joint_loss_gradient(
                lower,
                scores,
                passes,
                indices,
                number_of_queries,
                counts
            )

            numerical_hessian[:, index] = (
                upper_gradient - lower_gradient
            ) / (2 * step)

        relative_error = (
            np.linalg.norm(
                compressed_hessian - numerical_hessian
            )
            / max(
                1, np.linalg.norm(numerical_hessian)
            )
        )

        print("Hessian relative error:", relative_error)

        assert relative_error <= 1e-6

    print("Aggregation and Hessian equivalence passed")


def test_real_aggregation():
    observations, _, _, gamma, beta = load_task(
        "NanoFiQA2018Retrieval"
    )

    query_ids = sorted(
        observations["query-id"].unique()
    )

    number_of_queries = len(query_ids)

    query_indices = observations["query-id"].map({
        query_id: index
        for index, query_id in enumerate(query_ids)
    }).to_numpy()

    bt_scores = observations[
        "tournament_score"
    ].to_numpy(dtype=float)

    judgments = observations[
        CRITERION_COLUMNS
    ].to_numpy(dtype=float)

    scores, passes, indices, counts = aggregate_judgments(
        bt_scores,
        judgments,
        query_indices
    )

    assert counts.sum() == len(judgments)

    np.testing.assert_array_equal(
        passes.sum(axis=0),
        judgments.sum(axis=0)
    )

    gamma_raw = np.log(gamma)
    gamma_raw -= gamma_raw.mean()

    parameters = np.concatenate([
        np.ones(number_of_queries),
        np.zeros(number_of_queries),
        gamma_raw,
        beta - beta.mean()
    ])

    original_loss, original_gradient = joint_loss_gradient(
        parameters,
        bt_scores,
        judgments,
        query_indices,
        number_of_queries
    )

    compressed_loss, compressed_gradient = joint_loss_gradient(
        parameters,
        scores,
        passes,
        indices,
        number_of_queries,
        counts
    )

    original_hessian = joint_hessian(
        parameters,
        bt_scores,
        judgments,
        query_indices,
        number_of_queries
    )

    compressed_hessian = joint_hessian(
        parameters,
        scores,
        passes,
        indices,
        number_of_queries,
        counts
    )

    np.testing.assert_allclose(
        original_loss,
        compressed_loss,
        atol=1e-8,
        rtol=1e-12
    )

    np.testing.assert_allclose(
        original_gradient,
        compressed_gradient,
        atol=1e-8,
        rtol=1e-10
    )

    np.testing.assert_allclose(
        original_hessian,
        compressed_hessian,
        atol=1e-8,
        rtol=1e-10
    )

    print("\nReal FiQA aggregation")
    print("Original rows:", len(bt_scores))
    print("Compressed rows:", len(scores))
    print("Compression factor:", len(bt_scores) / len(scores))

    print(
        "Absolute loss difference:",
        abs(original_loss - compressed_loss)
    )

    print(
        "Maximum gradient difference:",
        np.abs(
            original_gradient - compressed_gradient
        ).max()
    )

    print(
        "Maximum Hessian difference:",
        np.abs(
            original_hessian - compressed_hessian
        ).max()
    )

    print("Real FiQA aggregation equivalence passed")


if __name__ == "__main__":
    test_synthetic_gradient()
    test_fixed_item_objective_equivalence()
    test_real_gradient()
    test_aggregation_and_hessian()
    test_real_aggregation()

    print("\nAll joint calibration tests passed.")