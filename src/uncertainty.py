import numpy as np
import pandas as pd

from itertools import combinations
from scipy.special import expit
from rcp.judging.schedule import RubricSchedule

from src.pipeline import CRITERION_COLUMNS
from src.calibration import calibration_hessian, TAU_LOWER
from src.pipeline import score_queries


def paired_contrasts(results):
    scores = results.pivot(
        index="query-id",
        columns="model",
        values="rcp_ndcg"
    )

    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Incomplete or nonfinite model scores")

    contrasts = {}

    for model_a, model_b in combinations(scores.columns, 2):
        contrasts[(model_a, model_b)] = scores[model_a] - scores[model_b]

    return pd.DataFrame(contrasts, index=scores.index)


def bootstrap_phase_calls(observations, pool_sizes, seed, fraction=1.0):
    # fraction < 1 draws that share of each phase's windows (budget curves).
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be greater than 0 and at most 1")

    if set(observations["query-id"]) != set(pool_sizes.keys()):
        raise ValueError("Observation queries do not match evaluation pools")

    if observations.empty:
        raise ValueError("Cannot bootstrap empty evidence")

    rng = np.random.default_rng(seed)
    schedule = RubricSchedule()
    selected_windows = []

    for query_id, group in observations.groupby("query-id"):
        phase_one_count, phase_two_count = schedule.windows_for(
            pool_sizes[query_id]
        )

        windows = dict(tuple(group.groupby("call_index")))
        available_calls = np.array(sorted(windows))

        if not np.isin(
            available_calls,
            np.arange(phase_one_count + phase_two_count)
        ).all():
            raise ValueError(f"Invalid call index for query {query_id}")

        phase_one_calls = available_calls[
            available_calls < phase_one_count
        ]

        phase_two_calls = available_calls[
            available_calls >= phase_one_count
        ]

        for phase_calls, scheduled_count in [
            (phase_one_calls, phase_one_count),
            (phase_two_calls, phase_two_count)
        ]:
            if len(phase_calls) == 0:
                if scheduled_count > 0:
                    raise ValueError(f"Missing phase for query {query_id}")
                continue

            sampled_calls = rng.choice(
                phase_calls,
                size=max(1, round(len(phase_calls) * fraction)),
                replace=True
            )

            for call_index in sampled_calls:
                selected_windows.append(windows[call_index])

    return pd.concat(selected_windows, ignore_index=True)


def simulate_judgments(
    observations,
    parameters,
    gamma,
    beta,
    seed,
    window_dependence=0.0
):
    if not 0 <= window_dependence <= 1:
        raise ValueError("Window dependence must be between 0 and 1")

    if set(observations["query-id"]) != set(parameters["query-id"]):
        raise ValueError("Calibration queries do not match observations")

    calibrated = observations.merge(
        parameters[["query-id", "tau", "alpha"]],
        on="query-id",
        how="left",
        validate="many_to_one"
    )

    theta = (
        calibrated["tau"] * calibrated["tournament_score"]
        + calibrated["alpha"]
    ).to_numpy()

    probabilities = expit(
        gamma * (theta[:, None] - beta)
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite judgment probabilities")

    rng = np.random.default_rng(seed)

    simulated = observations.copy()

    if window_dependence == 0:
        judgments = rng.binomial(1, probabilities)

    else:
        window_ids = pd.MultiIndex.from_frame(
            observations[["query-id", "call_index"]]
        )

        window_indices, unique_windows = pd.factorize(window_ids)

        independent_draws = rng.random(probabilities.shape)

        shared_draws = rng.random(len(unique_windows))

        shared_windows = (
            rng.random(len(unique_windows)) < window_dependence
        )

        draws = np.where(
            shared_windows[window_indices, None],
            shared_draws[window_indices, None],
            independent_draws
        )

        judgments = (draws < probabilities).astype(int)

    simulated[CRITERION_COLUMNS] = judgments

    return simulated

def delta_variances(
    observations,
    candidates,
    rerankers,
    parameters,
    gamma,
    beta,
    step=1e-4
):
    parameters = parameters.copy()

    if step <= 0 or not np.isfinite(step):
        raise ValueError("Step must be finite and positive")

    if not parameters["converged"].all():
        raise ValueError("Delta method requires converged fits")

    baseline = paired_contrasts(
        score_queries(
            parameters, candidates, rerankers, gamma, beta
        )
    )

    derivatives = []

    for column in ["tau", "alpha"]:
        upper = parameters.copy()
        lower = parameters.copy()

        upper[column] += step
        lower[column] -= step

        if column == "tau":
            lower[column] = lower[column].clip(lower=TAU_LOWER)

        upper_contrasts = paired_contrasts(
            score_queries(
                upper, candidates, rerankers, gamma, beta
            )
        )

        lower_contrasts = paired_contrasts(
            score_queries(
                lower, candidates, rerankers, gamma, beta
            )
        )

        displacement = (
            upper.set_index("query-id")[column]
            - lower.set_index("query-id")[column]
        )

        derivative = (
            upper_contrasts - lower_contrasts
        ).div(displacement, axis=0)

        derivatives.append(derivative)

    variances = pd.DataFrame(
        np.nan,
        index=baseline.index,
        columns=baseline.columns
    )

    parameters = parameters.set_index("query-id")

    for query_id, group in observations.groupby("query-id"):
        tau = parameters.loc[query_id, "tau"]
        alpha = parameters.loc[query_id, "alpha"]

        # The unconstrained covariance approximation is not
        # appropriate at, or very close to, an active boundary.
        if tau - TAU_LOWER <= step:
            continue

        bt_scores = group["tournament_score"].to_numpy()
        judgments = group[CRITERION_COLUMNS].to_numpy()

        hessian = calibration_hessian(
            [tau, alpha],
            bt_scores,
            judgments,
            gamma,
            beta
        )

        gradient = np.column_stack([
            derivative.loc[query_id].to_numpy()
            for derivative in derivatives
        ])

        covariance = np.linalg.inv(hessian)

        query_variances = np.einsum(
            "ij,jk,ik->i",
            gradient,
            covariance,
            gradient
        )

        if not np.isfinite(query_variances).all():
            raise RuntimeError(
                f"Nonfinite delta variance for query {query_id}"
            )

        if (query_variances < -1e-14).any():
            raise RuntimeError(
                f"Negative delta variance for query {query_id}"
            )

        variances.loc[query_id] = np.maximum(
            query_variances, 0.0
        )

    return variances