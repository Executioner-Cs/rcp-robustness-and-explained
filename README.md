# RCP Explained

**An Interactive Guide and Independent Calibration Reproducibility Check**

Can a better search engine get a worse score? Reveal missing judgments, reorder search results, and fit a rubric calibration in your browser. The guide starts with nDCG and builds up to Cohere’s Rubric-Calibrated Preferences (RCP).

| Explore | What you can do |
| --- | --- |
| [Ranking playground](docs/index.html#playground) | Change document order, add a tie, and see how nDCG responds. |
| [Calibration](docs/calibration.html#scene-4) | Fit the scale and shift that map one query’s tournament scores onto the shared rubric scale. |
| [Independent checks](docs/investigations.html#inv-5) | Compare the released and refitted calibration and see what changed at query and leaderboard level. |

[Open the interactive guide](https://executioner-cs.github.io/rcp-robustness-and-explained/). For a local preview, run this and open <http://localhost:8000>.

```bash
python3 -m http.server -d docs 8000
```

## Findings

Every analysis below follows [PROTOCOL.md](PROTOCOL.md). Its rules, seeds and code were frozen and tagged (`protocol-freeze`, 2026-12-02 14:02Z) before any validation or held-out analysis. The tag's date is self-reported. The original GitHub release, published at 14:02:35Z, was lost when the repository was recreated (deviation 10). The rubric answers themselves had been downloaded about 7 hours earlier for an unrelated coverage check. An audit of the session logs found they were read only for column names and id coverage (deviation 6).

The held-out rubric answers played no part in any analysis decision. Their reranker runs and tournament scores were public and were used earlier, and the released item parameters were fit on all 13 tasks, so "held-out" does not mean unseen. Development and validation tasks also enter the pooled κ fit, by design.

Scope throughout:
- NanoBEIR (50 queries per task)
- the released Qwen3.5 judge
- the full judging budget
- fixed Stage A tournament scores

[METHODS.md](METHODS.md) lists everything that was run, everything that was not, every deviation, and the limitations. [reports/SENSITIVITY.md](reports/SENSITIVITY.md) adds post-hoc checks from an independent audit.

- **Re-estimating the 10 shared rubric item parameters did not measurably change query-bootstrap variance at full budget.**
  - The ratio of refitted to fixed-gain standard error (√κ) has a median of 0.9998–1.0006 per task, and every pair lies between 0.988 and 1.017 in the held-out-stage run.
  - The frozen rule rates 1,174 of 1,183 held-out-stage task–pair comparisons, and all 91 pairs of the suite mean, as negligible (interval inside [0.95, 1.05]). The other 9 are inconclusive, all on NanoTouche2020 (49 queries), and none differs from 1.
  - **Why this was expected.** With about 5,000 rubric answers per query, refitting moves each bootstrap draw by only about 1% of the query-sampling spread; the median correlation between fixed and refitted draws is at least 0.999 in every scope. The result does not extend to sparse judging budgets.
  - **Which tasks are pooled matters.** The pooled item parameters shift between the 7-task and 13-task fits, so per-task contrasts move slightly (up to 0.50 points on NanoTouche2020).
  - The 13-task pooled fit matches the released item parameters to within 0.002.
  - In a synthetic test with known truth, nominal 95% intervals covered 93.9% with fixed gains and 93.8% with refitting (Monte Carlo 95% interval about ±1 point). Both are inside the band fixed before the run (PROTOCOL A3, outcome 1). This is consistent with the paper's fixed-gain query bootstrap. Both branches cover slightly below nominal.
- **Resampling the released Stage B judging windows changes little.**
  - In window-resampling replicates (V1; no new judging, Stage A held fixed), this source accounts for at most 1.5% of per-query variance on held-out tasks (λ; threshold 9%). λ does not measure judge error, judge bias or Stage A noise.
  - The evidence SD of a reranker contrast has a median of 0.05–0.12 points per task; the largest pair is 0.21.
  - In 200 replicates per task, no pair with full-evidence |t| ≥ 3 changed sign on any of the 10 tasks. Given how small λ is, this follows almost automatically. Holm-adjusted separation status did change for up to 8 near-threshold pairs per task.
- **Removing judgments did not reverse any statistically separated pair, but the test had little room to fail.**
  - This covers 10 validation and held-out tasks, 2 removal designs and 5 mechanisms, with 200 replicates each. No Holm-separated pair reversed.
  - Holm-separated pairs led by at least 3.29 points, while no removal moved any pair by more than 1.96 points in any replicate.
  - Pairs that are not separated, mostly near-ties, did swap order: up to 6.9 strict reversals per replicate on one task (reports/SENSITIVITY.md).
  - Score-dependent removal (M1) shifted contrasts systematically: by a median of 0.02–0.14 points per task, and up to 0.40 points for one pair. H2a (ignorability) is therefore not supported. The design notes that this can reflect model misspecification or finite-sample MAP and prior effects; the study does not separate them.
  - The adversarial outcome-dependent stress test (M2) shifted contrasts by a median of up to 0.55 points per task, and up to 1.75 points for one pair.
- **The budget-scaling test (H1a) is not robust.**
  - Median slopes ranged from −0.91 to −1.05. Under the frozen rule, H1a was falsified on 1 of 4 validation and 5 of 6 held-out tasks.
  - Two things the frozen rule did not account for change these counts:
    - the realized budgets are 0.24/0.50/0.76 rather than 0.25/0.50/0.75 (deviation 7);
    - the interval leaves out Monte Carlo error.
  - Correcting both gives 1 of 4 and 3 of 6. The surviving departures are almost all flatter than −1, which prior shrinkage at low budget would produce.
- **Two loose ends in the release are closed.**
  - The released per-query calibrations differ slightly from a float64 re-optimization of the same objective, consistent with Cohere's documented float32 stopping rule (below).
  - The one documented deviation in Cohere's reproduction, BRIGHT TheoremQA Theorems, reproduces exactly with later BRIGHT gold ids (28 of 28 values).

Full tables: [reports/VALIDATION.md](reports/VALIDATION.md) and [reports/HELD-OUT.md](reports/HELD-OUT.md).

## The conditional refit

Cohere’s [release-2 table checks](https://raw.githubusercontent.com/cohere-ai/rcp/7ca1241452bb8beb2a4b2658be7b656db3e94d64/experiments/README.md) recompute results using released gains and explicitly leave 2PL calibration refitting outside their scope. This project holds the released tournament scores and five published criterion parameter pairs fixed and re-optimizes the scale and shift for each query against the released rubric answers.

Across 150 development queries in FiQA, FEVER and NFCorpus, the specified objective decreased for every query. Per-query RCP-nDCG@10 moved by **0.01–0.13 percentage points** on average in each task, the largest change in a reranker’s task mean was **0.139 points**, and **no pairwise ordering reversed**. The largest single-query change was 5.27 points. The difference is consistent with the float32 stopping rule documented in Cohere’s code ([`_tournament_2pl.py`, lines 38–42](https://github.com/cohere-ai/rcp/blob/7ca1241452bb8beb2a4b2658be7b656db3e94d64/packages/rcp-core/src/rcp_core/irt/_tournament_2pl.py#L38-L42); [`fit.py`, lines 785–791](https://github.com/cohere-ai/rcp/blob/7ca1241452bb8beb2a4b2658be7b656db3e94d64/packages/rcp/src/rcp/calibration/fit.py#L785-L791)), which we have not confirmed by rerunning Cohere’s fit. This check covers conditional optimization on three development tasks and supports no conclusion about human agreement.

The guide also reports the development-stage pilots: a 30-draw query bootstrap comparing fixed and jointly refitted rubric parameters (κ between 0.95 and 1.07), retrospective judgment removal, and a variance approximation of our own that failed its acceptance criteria. The frozen protocol then tested these questions on validation and held-out tasks (Findings, above). The [claims ledger](CLAIMS.md) gives definitions and provenance for every number.

## Reproduce the conditional refit

Use Python 3.13 and a CPU. Node.js 22 runs the optional browser math tests. Run from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt

git clone https://github.com/cohere-ai/rcp.git upstream-rcp
git -C upstream-rcp checkout --detach "$(cat upstream-commit.txt)"
python -m pip install ./upstream-rcp/packages/configkit ./upstream-rcp/packages/rcp-core ./upstream-rcp/packages/rcp
(cd upstream-rcp && python experiments/fetch_data.py leaderboards)

revision=cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e
hf download fabianschmidt-cohere/rcp-ndcg-nanobeir \
  --repo-type dataset --revision "$revision" \
  --include provenance/judge_criteria/NanoFiQA2018Retrieval.parquet \
  --include provenance/judge_criteria/NanoFEVERRetrieval.parquet \
  --include provenance/judge_criteria/NanoNFCorpusRetrieval.parquet \
  --include provenance/item_params.qwen35.json \
  --local-dir "data/raw/nanobeir/$revision"

export OPENBLAS_NUM_THREADS=1
mkdir -p results/development
python -m experiments.released_calibration_discrepancy
python -m scripts.verify_discrepancy_artifact

mkdir -p results/bright
PYTHONPATH=upstream-rcp/experiments python -m experiments.theoremqa_gold_ids
```

The script creates a CSV and a JSON summary and expects both paths to be absent. Use a fresh checkout or move the previous outputs before repeating the command. The independent verifier reevaluates both parameter sets and rebuilds the score comparisons. The [Reproduce page](docs/reproduce.html) maps the other checks to their code.

## Check the claims ledger

This check does not need the refit commands above: the archive supplies every source file. Every number in [CLAIMS.md](CLAIMS.md) names its source file, and `docs/data/claims.json` records that file's SHA-256. The source files are in the results archive attached to the [`results-final` release](https://github.com/Executioner-Cs/rcp-robustness-and-explained/releases/tag/results-final). After the setup above, run from the repository root:

```bash
gh release download results-final -R Executioner-Cs/rcp-robustness-and-explained
sha256sum -c rcp-robustness-results-final.zip.sha256
unzip -o rcp-robustness-results-final.zip
sha256sum -c results/SHA256SUMS
python -m scripts.export_site_data
git diff --exit-code CLAIMS.md docs/data
```

The last command prints nothing when the archive reproduces the ledger exactly. `unzip -o` replaces the outputs of the refit run during setup with the archived copies that the ledger hashes. A fresh refit matches them except for the `elapsed_seconds` timing field, so run `tests.test_site_data` with the archived copies in place. The protocol thresholds cited in the ledger come from [references/research_design.md](references/research_design.md).

## Rerun the frozen protocol

The validation and held-out analyses are defined in [PROTOCOL.md](PROTOCOL.md) and run by `experiments/protocol_run.py`. They need the rubric answers of all 13 tasks: rerun the `hf download` command above with `--include "provenance/judge_criteria/*.parquet"`. `load_task` checks every file against `DATA_SHA256`. Keep `OPENBLAS_NUM_THREADS=1`. With more threads the joint refits agree only to about 1e-15, not bit for bit. Each task needs a few CPU-hours, and κ is split into parts that can run in parallel. The parts merge into the same result as a single run (PROTOCOL deviation 5). For one stage:

```bash
mkdir -p results/protocol/validation
python -c "from experiments.protocol_run import task_analyses; task_analyses('validation', 'NanoDBPediaRetrieval')"
python -c "from experiments.protocol_run import kappa_part; kappa_part('validation', 0, 125)"
python -c "from experiments.protocol_run import kappa_merge; kappa_merge('validation')"
python -c "from experiments.protocol_run import interval_part; interval_part('validation', 0, 5)"
python -c "from experiments.protocol_run import interval_merge; interval_merge('validation')"
python -c "from scripts.protocol_report import report; report('validation')"
```

Run `task_analyses` for each task of the stage, `kappa_part` over 0–1000 in steps of 125, and `interval_part` over 0–50 in steps of 5. `scripts/verify_protocol_equivalence.py` shows that these modules reproduce the development results exactly.

The post-hoc audit checks in [reports/SENSITIVITY.md](reports/SENSITIVITY.md) are rebuilt from the saved results of both stages (a few minutes):

```bash
python -c "from scripts.audit_sensitivity import main; main()"
```

## Regression tests

Run these after the setup in "Reproduce the conditional refit".

```bash
python -m tests.test_calibration
python -m tests.test_joint_calibration
python -m tests.test_scoring
python -m tests.test_uncertainty
python -m tests.test_endpoints
python -m tests.test_protocol
python -m tests.test_missingness
node --test docs/js/*.test.mjs
```

With the results archive unpacked, also run:

```bash
python -m tests.test_newton_first
python -m tests.test_site_data
python -m tests.test_theoremqa
```

## Credit and licensing

An independent project inspired by Fabian David Schmidt, Donato Crisostomi, Carlos Lassance and Nils Reimers, [*Rubric-Calibrated Preferences*](https://arxiv.org/abs/2609.35739v1). Not affiliated with, endorsed by or sponsored by Cohere Inc. “Cohere” is a trademark of Cohere Inc. Developed with AI assistance.

Original code is [Apache-2.0](LICENSE). Original educational content is CC BY 4.0. [Licensing and attribution](CONTENT_LICENSE.md) identifies the upstream code, datasets and their terms. Cite the sources with [CITATIONS.bib](CITATIONS.bib).
