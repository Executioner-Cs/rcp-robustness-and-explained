import numpy as np
import pandas as pd
from rcp.judging.schedule import RubricSchedule

from src.pipeline import CRITERION_COLUMNS


def sample_calls(observations, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be between 0 and 1")

    if not observations.index.is_unique:
        raise ValueError("Mixed sampling requires unique row indices")

    rng = np.random.default_rng(seed)

    selected_indices = []

    for query_id, group in observations.groupby("query-id"):
        available_calls = group["call_index"].unique()

        number_of_calls = max(
            1, round(len(available_calls) * fraction)
        )

        selected_calls = rng.choice(
            available_calls,
            size=number_of_calls,
            replace=False
        )

        selected_rows = group[
            group["call_index"].isin(selected_calls)
        ]

        selected_indices.extend(selected_rows.index.tolist())

    return observations.loc[selected_indices].copy()


def sample_phase_calls(
    observations,
    pool_sizes,
    phase_one_fraction,
    phase_two_fraction,
    seed
):
    if not 0 < phase_one_fraction <= 1:
        raise ValueError(
            "Phase 1 fraction must be greater than 0 and at most 1"
        )

    if not 0 <= phase_two_fraction <= 1:
        raise ValueError(
            "Phase 2 fraction must be between 0 and 1"
        )

    if set(observations["query-id"]) != set(pool_sizes.keys()):
        raise ValueError(
            "Observation queries do not match the evaluation pools"
        )

    if observations.empty:
        return observations.copy()

    rng = np.random.default_rng(seed)
    schedule = RubricSchedule()

    selected_groups = []

    for query_id, group in observations.groupby("query-id"):
        available_calls = np.sort(
            group["call_index"].unique()
        )

        phase_one_count, phase_two_count = schedule.windows_for(
            pool_sizes[query_id]
        )

        total_windows = phase_one_count + phase_two_count

        if not np.isin(
            available_calls, np.arange(total_windows)
        ).all():
            raise ValueError(
                f"Invalid call index for query {query_id}"
            )

        phase_one_calls = available_calls[
            available_calls < phase_one_count
        ]

        phase_two_calls = available_calls[
            available_calls >= phase_one_count
        ]

        if len(phase_one_calls) == 0:
            raise ValueError(
                f"No Phase 1 observations for query {query_id}"
            )

        if (
            phase_two_fraction > 0
            and phase_two_count > 0
            and len(phase_two_calls) == 0
        ):
            raise ValueError(
                f"No Phase 2 observations for query {query_id}"
            )

        selected_calls = []

        for phase_calls, fraction in [
            (phase_one_calls, phase_one_fraction),
            (phase_two_calls, phase_two_fraction)
        ]:
            # Permute regardless of fraction to preserve nested budgets.
            shuffled_calls = rng.permutation(phase_calls)

            retained_count = round(len(phase_calls) * fraction)

            if fraction > 0 and len(phase_calls) > 0:
                retained_count = max(1, retained_count)

            selected_calls.extend(
                shuffled_calls[:retained_count]
            )

        selected_rows = group[
            group["call_index"].isin(selected_calls)
        ]

        selected_groups.append(selected_rows)

    return pd.concat(selected_groups).copy()

WINDOW_COVARIATES = ("score", "outcome")


def window_covariate(group, calls, covariate):
    windows = group[group["call_index"].isin(calls)].groupby("call_index")

    if covariate == "score":
        # M1: mean tournament score of the window's documents.
        values = windows["tournament_score"].mean()
    elif covariate == "outcome":
        # M2: share of passed rubric answers in the window.
        values = windows[CRITERION_COLUMNS].mean().mean(axis=1)
    else:
        raise ValueError(f"Unknown window covariate {covariate}")

    values = values.loc[calls].to_numpy(dtype=float)
    spread = values.std()

    if spread == 0:
        return np.zeros(len(values))

    return (values - values.mean()) / spread


def sample_phase_calls_weighted(
    observations,
    pool_sizes,
    phase_one_fraction,
    phase_two_fraction,
    seed,
    covariate,
    strength
):
    # Same budgets as sample_phase_calls, but windows are drawn by
    # successive sampling without replacement with weights exp(strength * z),
    # where z is the window covariate standardised within query and phase
    # (Gumbel top-k). Inclusion probabilities are therefore increasing in z
    # but not exactly proportional to the weights. Strength 0 is uniform removal (M0).
    if not 0 < phase_one_fraction <= 1:
        raise ValueError("Phase 1 fraction must be greater than 0 and at most 1")

    if not 0 <= phase_two_fraction <= 1:
        raise ValueError("Phase 2 fraction must be between 0 and 1")

    if not np.isfinite(strength):
        raise ValueError("Strength must be finite")

    if set(observations["query-id"]) != set(pool_sizes.keys()):
        raise ValueError("Observation queries do not match the evaluation pools")

    if observations.empty:
        return observations.copy()

    rng = np.random.default_rng(seed)
    schedule = RubricSchedule()

    selected_groups = []

    for query_id, group in observations.groupby("query-id"):
        available_calls = np.sort(group["call_index"].unique())

        phase_one_count, phase_two_count = schedule.windows_for(pool_sizes[query_id])

        if not np.isin(available_calls, np.arange(phase_one_count + phase_two_count)).all():
            raise ValueError(f"Invalid call index for query {query_id}")

        phase_one_calls = available_calls[available_calls < phase_one_count]
        phase_two_calls = available_calls[available_calls >= phase_one_count]

        if len(phase_one_calls) == 0:
            raise ValueError(f"No Phase 1 observations for query {query_id}")

        if phase_two_fraction > 0 and phase_two_count > 0 and len(phase_two_calls) == 0:
            raise ValueError(f"No Phase 2 observations for query {query_id}")

        selected_calls = []

        for phase_calls, fraction in [
            (phase_one_calls, phase_one_fraction),
            (phase_two_calls, phase_two_fraction)
        ]:
            # Draw keys regardless of fraction to keep the random stream fixed.
            noise = rng.gumbel(size=len(phase_calls))

            retained_count = round(len(phase_calls) * fraction)

            if fraction > 0 and len(phase_calls) > 0:
                retained_count = max(1, retained_count)

            if retained_count == 0:
                continue

            keys = strength * window_covariate(group, phase_calls, covariate) + noise
            order = np.argsort(-keys, kind="stable")

            selected_calls.extend(phase_calls[order[:retained_count]])

        selected_groups.append(group[group["call_index"].isin(selected_calls)])

    return pd.concat(selected_groups).copy()
