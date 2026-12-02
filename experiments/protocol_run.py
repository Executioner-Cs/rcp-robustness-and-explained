from src.pipeline import DEVELOPMENT_TASKS, VALIDATION_TASKS, HELD_OUT_TASKS

from experiments.protocol_evidence import evidence_run
from experiments.protocol_removal import removal_run
from experiments.protocol_kappa import run as kappa_run, nested_interval


# Runs PROTOCOL.md section B. Every setting here is fixed by that section;
# changing one after the protocol-freeze tag is a logged deviation.
# Usage, from the repository root (create results/protocol/<stage> first):
#   python -c "from experiments.protocol_run import task_analyses; task_analyses('validation', 'NanoDBPediaRetrieval')"
#   python -c "from experiments.protocol_run import kappa; kappa('validation')"
#   python -c "from experiments.protocol_run import kappa_interval; kappa_interval('validation')"

STAGES = {
    "validation": {"base_seed": 20261203, "tasks": VALIDATION_TASKS,
                   "kappa_tasks": DEVELOPMENT_TASKS + VALIDATION_TASKS},
    "held_out": {"base_seed": 20261204, "tasks": HELD_OUT_TASKS,
                 "kappa_tasks": DEVELOPMENT_TASKS + VALIDATION_TASKS + HELD_OUT_TASKS}
}

EVIDENCE_REPLICATES = 200
BUDGETS = (0.25, 0.5, 0.75)

REMOVAL_REPLICATES = 200
DESIGNS = (("p1_thin", 0.5, 0.0), ("p2_thin", 1.0, 0.5))
# Strengths chosen from the development trial (experiments/missingness_trial.py).
MECHANISMS = (
    ("M0", "score", 0.0),
    ("M1_s1", "score", 1.0),
    ("M1_s2", "score", 2.0),
    ("M2_s1", "outcome", 1.0),
    ("M2_s2", "outcome", 2.0)
)

KAPPA_REPLICATES = 1000
NESTED_OUTER = 50
NESTED_INNER = 50


def output(stage, name):
    return f"results/protocol/{stage}/{name}"


def task_analyses(stage, task):
    settings = STAGES[stage]
    position = settings["tasks"].index(task)

    evidence_run(task, settings["base_seed"] + position, EVIDENCE_REPLICATES,
                 output(stage, f"evidence_{task}"), budgets=BUDGETS)

    removal_run(task, settings["base_seed"] + 100 + position, REMOVAL_REPLICATES,
                DESIGNS, MECHANISMS, output(stage, f"removal_{task}"))


def kappa(stage):
    settings = STAGES[stage]
    kappa_run(list(settings["kappa_tasks"]), settings["base_seed"] + 200, KAPPA_REPLICATES,
              output(stage, "kappa"), save_query_contrasts=False)


def kappa_interval(stage):
    settings = STAGES[stage]
    nested_interval(list(settings["kappa_tasks"]), settings["base_seed"] + 300,
                    NESTED_OUTER, NESTED_INNER, output(stage, "kappa_interval"))
