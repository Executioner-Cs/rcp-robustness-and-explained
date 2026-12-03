import glob
import json

import numpy as np


# Compares a rerun's results directory with the archived one. Arrays and
# values must be identical; only wall-clock timing fields may differ.
# Usage, from the repository root:
#   python -c "from scripts.compare_results import compare; compare('results', '../rerun/results')"

TIMING_KEYS = {"runtimes", "elapsed_seconds"}


def npz_differences(first, second):
    a, b = np.load(first), np.load(second)
    keys = set(a.files) | set(b.files)
    differences = []

    for key in sorted(keys - TIMING_KEYS):
        if key not in a.files or key not in b.files:
            differences.append(f"{key}: missing")
            continue

        x, y = a[key], b[key]
        same = x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")

        if not same:
            differences.append(key)

    return differences


def json_differences(first, second):
    with open(first) as file:
        a = json.load(file)
    with open(second) as file:
        b = json.load(file)

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in TIMING_KEYS}
        return value

    return [] if strip(a) == strip(b) else ["content"]


def compare(archived, rerun):
    files = sorted(
        path[len(rerun) + 1:] for path in glob.glob(f"{rerun}/**/*", recursive=True)
        if path.endswith((".npz", ".csv", ".json", ".log"))
    )
    problems = 0

    for name in files:
        first, second = f"{archived}/{name}", f"{rerun}/{name}"

        try:
            if name.endswith(".npz"):
                differences = npz_differences(first, second)
            elif name.endswith(".json"):
                differences = json_differences(first, second)
            else:
                with open(first, "rb") as a, open(second, "rb") as b:
                    differences = [] if a.read() == b.read() else ["bytes"]
        except FileNotFoundError:
            differences = ["not in archive"]

        problems += bool(differences)
        print(name, "identical" if not differences else f"DIFFERENT {differences}")

    print(f"{len(files)} files compared, {problems} with differences")

    if not files:
        raise ValueError(f"No result files found under {rerun}")

    if problems:
        raise ValueError(f"{problems} files differ; judge each against the deviations before accepting")

    return problems
