import hashlib

import numpy as np
import pandas as pd

from src.pipeline import check


# Independent read-only check of the pooled development bootstrap artifacts
# written by experiments/pooled_joint_bootstrap.py (commit feeee5b).

ARTIFACT = "results/development/pooled_joint_bootstrap_pilot"
SEED = 20261129
REPLICATES = 30


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def close(a, b):
    return np.allclose(a, b, rtol=1e-10, atol=1e-15, equal_nan=True)


data = np.load(f"{ARTIFACT}.npz")
summary = pd.read_csv(f"{ARTIFACT}_summary.csv")

# The stratified query draws must follow from the recorded seed.
rng = np.random.default_rng(SEED)
draws = rng.integers(0, 50, size=(REPLICATES, 3, 50))
draws += np.arange(3)[None, :, None] * 50
check(int(data["seed"]) == SEED, "check failed")
check(np.array_equal(draws, data["query_draws"]), "check failed")

fixed = data["fixed_draws"]
refit = data["refit_draws"]
check(fixed.shape == refit.shape == (REPLICATES, 4, 91), "check failed")

# The fixed branch is the scope mean of the stored reference contrasts.
reference = data["reference"]
for replicate in range(REPLICATES):
    task_means = reference[draws[replicate].ravel()].reshape(3, 50, 91).mean(axis=1)
    expected = np.vstack([task_means, task_means.mean(axis=0)])
    check(close(expected, fixed[replicate]), "check failed")

# The refit branch is the scope mean of the stored refit query contrasts.
refit_queries = data["refit_query_contrasts"]
task_means = refit_queries.reshape(REPLICATES, 3, 50, 91).mean(axis=2)
check(close(np.concatenate([task_means, task_means.mean(axis=1, keepdims=True)], axis=1), refit), "check failed")

shift = refit - fixed
fixed_variance = fixed.var(axis=0, ddof=1)
refit_variance = refit.var(axis=0, ddof=1)
shift_variance = shift.var(axis=0, ddof=1)
covariance = (
    (fixed - fixed.mean(axis=0)) * (shift - shift.mean(axis=0))
).sum(axis=0) / (REPLICATES - 1)

for name, value in [
    ("fixed_variance", fixed_variance),
    ("refit_variance", refit_variance),
    ("shift_variance", shift_variance),
    ("covariance", covariance)
]:
    check(close(value, data[name]), f"check failed for {name}")

# Exact variance decomposition, up to floating-point tolerance.
check(close(refit_variance, fixed_variance + shift_variance + 2 * covariance), "check failed")

minimum_variance = float(data["minimum_variance"])
valid = fixed_variance > minimum_variance
kappa = np.where(valid, refit_variance / fixed_variance, np.nan)
check(close(kappa, data["kappa"]), "check failed")

# Every CSV row must match the arrays.
scopes = data["scopes"].tolist()
pairs = data["model_pairs"]
check(len(summary) == 364, "check failed")

for index, scope in enumerate(scopes):
    rows = summary[summary["scope"] == scope]
    check(len(rows) == 91, "check failed")
    check(np.array_equal(rows["model_a"].to_numpy(), pairs[:, 0]), "check failed")
    check(np.array_equal(rows["model_b"].to_numpy(), pairs[:, 1]), "check failed")
    check(close(rows["kappa"].to_numpy(), kappa[index]), "check failed")
    check(close(rows["fixed_variance"].to_numpy(), fixed_variance[index]), "check failed")
    check(close(rows["refit_variance"].to_numpy(), refit_variance[index]), "check failed")
    check(close(rows["reference_contrast"].to_numpy(), data["reference_means"][index]), "check failed")

# Numerical safeguards recorded by the experiment.
check(data["gradients"].max() <= 1e-8, "check failed")
check(int(data["boundary_flags"].sum()) == 0, "check failed")
check(data["cold_checks"].shape[0] == 3, "check failed")
check((data["optimizer_paths"] == "newton-first").all(), "check failed")
check(len(data["optimizer_paths"]) == REPLICATES, "check failed")

print("All pooled-artifact checks passed.\n")

for index, scope in enumerate(scopes):
    values = kappa[index][valid[index]]
    print(
        f"{scope:28s} median kappa {np.median(values):.6f}"
        f"  min {values.min():.6f}  max {values.max():.6f}"
        f"  usable pairs {len(values)}"
    )

print("\nMaximum projected gradient:", data["gradients"].max())
print("Boundary fits:", int(data["boundary_flags"].sum()))

for suffix in [".npz", "_summary.csv"]:
    print(f"SHA-256 {ARTIFACT}{suffix}: {sha256(ARTIFACT + suffix)}")
