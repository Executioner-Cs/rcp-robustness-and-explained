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

## The conditional refit

Cohere’s [release-2 table checks](https://raw.githubusercontent.com/cohere-ai/rcp/7ca1241452bb8beb2a4b2658be7b656db3e94d64/experiments/README.md) recompute results using released gains and explicitly leave 2PL calibration refitting outside their scope. This project holds the released tournament scores and five published criterion parameter pairs fixed and re-optimizes the scale and shift for each query against the released rubric answers.

Across 150 development queries in FiQA, FEVER and NFCorpus, the specified objective decreased for every query. Per-query RCP-nDCG@10 moved by **0.01–0.13 percentage points** on average in each task, the largest change in a reranker’s task mean was **0.139 points**, and **no pairwise ordering reversed**. The largest single-query change was 5.27 points. The difference is consistent with the float32 stopping rule documented in Cohere’s code ([`_tournament_2pl.py`, lines 38–42](https://github.com/cohere-ai/rcp/blob/7ca1241452bb8beb2a4b2658be7b656db3e94d64/packages/rcp-core/src/rcp_core/irt/_tournament_2pl.py#L38-L42); [`fit.py`, lines 785–791](https://github.com/cohere-ai/rcp/blob/7ca1241452bb8beb2a4b2658be7b656db3e94d64/packages/rcp/src/rcp/calibration/fit.py#L785-L791)), which we have not confirmed by rerunning Cohere’s fit. This check covers conditional optimization on three development tasks and supports no conclusion about human agreement.

The guide also reports a separate 30-draw query bootstrap comparing fixed and jointly refitted rubric parameters (κ between 0.95 and 1.07, consistent with the paper’s fixed-gain bootstrap), retrospective judgment removal, and our own proposed variance approximation, which failed its original acceptance criteria. These are exploratory development findings. The protocol remained in development and no held-out confirmation was run. See the [claims ledger](CLAIMS.md) for definitions and provenance.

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

Every number in [CLAIMS.md](CLAIMS.md) names its source file, and `docs/data/claims.json` records that file's SHA-256. The source files are in the results archive attached to the [`results-2026-12-02` release](https://github.com/Executioner-Cs/rcp-robustness-and-explained/releases/tag/results-2026-12-02). After the setup above, run from the repository root:

```bash
gh release download results-2026-12-02 -R Executioner-Cs/rcp-robustness-and-explained
sha256sum -c rcp-robustness-results-2026-12-02.zip.sha256
unzip -o rcp-robustness-results-2026-12-02.zip
sha256sum -c results/SHA256SUMS
python -m scripts.export_site_data
git diff --exit-code CLAIMS.md docs/data
```

The last command prints nothing when the archive reproduces the ledger exactly. `unzip -o` replaces the outputs of the refit run during setup with the archived copies that the ledger hashes. A fresh refit matches them except for the `elapsed_seconds` timing field, so run `tests.test_site_data` with the archived copies in place. The protocol thresholds cited in the ledger come from [references/research_design.md](references/research_design.md).

Run the Python and JavaScript regression checks after setup.

```bash
python -m tests.test_calibration
python -m tests.test_joint_calibration
python -m tests.test_scoring
python -m tests.test_uncertainty
node --test docs/js/*.test.mjs
```

With the results archive unpacked, also run:

```bash
python -m tests.test_newton_first
python -m tests.test_site_data
```

## Credit and licensing

An independent project inspired by Fabian David Schmidt, Donato Crisostomi, Carlos Lassance and Nils Reimers, [*Rubric-Calibrated Preferences*](https://arxiv.org/abs/2609.35739v1). Not affiliated with, endorsed by or sponsored by Cohere Inc. “Cohere” is a trademark of Cohere Inc. Developed with AI assistance.

Original code is [Apache-2.0](LICENSE). Original educational content is CC BY 4.0. [Licensing and attribution](CONTENT_LICENSE.md) identifies the upstream code, datasets and their terms. Cite the sources with [CITATIONS.bib](CITATIONS.bib).
