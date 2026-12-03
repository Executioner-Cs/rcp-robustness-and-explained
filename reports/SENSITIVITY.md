# Post-hoc sensitivity analyses

Added after an independent audit (2026-12-03). These analyses were **not** pre-registered and do not change any frozen verdict in [VALIDATION.md](VALIDATION.md) or [HELD-OUT.md](HELD-OUT.md). They show how much each verdict depends on choices the protocol did not cover. Code: `scripts/audit_sensitivity.py`; numbers: `reports/audit_sensitivity.json`.

## H1a, budget scaling

`bootstrap_phase_calls` keeps `round(n × f)` windows per phase, and Python rounds halves to even, so the realized budgets are about 0.24, 0.50 and 0.76 rather than the nominal 0.25, 0.50 and 0.75 used in the slope (deviation 7). The frozen interval also omits Monte Carlo error from the 200 replicates per budget. The columns give the H1a verdict with the share of pairs whose interval excludes −1 and the direction of those departures (flatter/steeper than −1).

| Task | Frozen rule | Realized budgets | With MC error | Both |
|---|---|---|---|---|
| NanoDBPediaRetrieval | not falsified (0.10; 9/0) | falsified (0.14; 13/0) | not falsified (0.05; 5/0) | not falsified (0.10; 9/0) |
| NanoArguAnaRetrieval | not falsified (0.02; 0/2) | not falsified (0.09; 8/0) | not falsified (0.00; 0/0) | not falsified (0.01; 1/0) |
| NanoMSMARCORetrieval | falsified (0.14; 13/0) | falsified (0.32; 29/0) | not falsified (0.04; 4/0) | falsified (0.11; 10/0) |
| NanoTouche2020Retrieval | not falsified (0.09; 2/6) | falsified (0.31; 28/0) | not falsified (0.01; 0/1) | not falsified (0.04; 4/0) |
| NanoClimateFeverRetrieval | falsified (0.11; 3/7) | falsified (0.15; 13/1) | not falsified (0.03; 1/2) | not falsified (0.07; 5/1) |
| NanoQuoraRetrieval | falsified (0.27; 25/0) | falsified (0.38; 35/0) | falsified (0.26; 24/0) | falsified (0.33; 30/0) |
| NanoNQRetrieval | falsified (0.23; 20/1) | falsified (0.33; 30/0) | falsified (0.18; 16/0) | falsified (0.24; 22/0) |
| NanoSCIDOCSRetrieval | falsified (0.20; 0/18) | not falsified (0.05; 0/5) | not falsified (0.09; 0/8) | not falsified (0.00; 0/0) |
| NanoSciFactRetrieval | falsified (0.16; 15/0) | falsified (0.23; 21/0) | not falsified (0.07; 6/0) | falsified (0.12; 11/0) |
| NanoHotpotQARetrieval | not falsified (0.02; 0/2) | not falsified (0.03; 1/2) | not falsified (0.02; 0/2) | not falsified (0.02; 0/2) |

Tasks falsified (validation of 4 / held-out of 6): frozen rule 1/5; realized budgets 3/4; with mc error 0/2; realized budgets with mc error 1/3

Departures that survive are mostly flatter than −1, which finite-sample MAP prior shrinkage at low budget predicts. The frozen counts are therefore not robust, and departures are not reliably in both directions.

## H1b

Tasks with no sign flip at all pass H1b by the code's 0/0 convention: NanoArguAnaRetrieval, NanoTouche2020Retrieval. On these tasks H1b holds trivially.

## RQ2, why no Holm-separated pair reversed

| Task | Design | Holm-separated pairs | smallest margin (pp) | largest replicate shift of those pairs (pp) | largest replicate shift, any pair (pp) | most strict reversals per replicate, all pairs |
|---|---|---|---|---|---|---|
| NanoDBPediaRetrieval | p1_thin | 30 | 4.15 | 1.13 | 1.13 | 0.95 |
| NanoDBPediaRetrieval | p2_thin | 30 | 4.20 | 0.46 | 0.46 | 0.96 |
| NanoArguAnaRetrieval | p1_thin | 52 | 3.64 | 1.66 | 1.66 | 0.00 |
| NanoArguAnaRetrieval | p2_thin | 52 | 3.60 | 0.83 | 0.83 | 0.00 |
| NanoMSMARCORetrieval | p1_thin | 27 | 3.81 | 0.43 | 0.53 | 1.94 |
| NanoMSMARCORetrieval | p2_thin | 28 | 3.58 | 0.24 | 0.24 | 1.08 |
| NanoTouche2020Retrieval | p1_thin | 58 | 3.37 | 1.96 | 1.96 | 0.00 |
| NanoTouche2020Retrieval | p2_thin | 58 | 3.29 | 0.75 | 0.75 | 0.00 |
| NanoClimateFeverRetrieval | p1_thin | 55 | 3.59 | 1.89 | 1.89 | 1.13 |
| NanoClimateFeverRetrieval | p2_thin | 55 | 3.58 | 0.82 | 0.82 | 0.52 |
| NanoQuoraRetrieval | p1_thin | 27 | 3.59 | 1.68 | 1.68 | 3.89 |
| NanoQuoraRetrieval | p2_thin | 26 | 3.62 | 0.53 | 0.55 | 2.04 |
| NanoNQRetrieval | p1_thin | 32 | 3.96 | 0.92 | 1.24 | 1.00 |
| NanoNQRetrieval | p2_thin | 32 | 4.11 | 0.41 | 0.48 | 1.09 |
| NanoSCIDOCSRetrieval | p1_thin | 40 | 4.11 | 1.17 | 1.38 | 3.08 |
| NanoSCIDOCSRetrieval | p2_thin | 39 | 4.08 | 0.38 | 0.57 | 1.33 |
| NanoSciFactRetrieval | p1_thin | 30 | 3.70 | 1.69 | 1.69 | 2.05 |
| NanoSciFactRetrieval | p2_thin | 29 | 3.74 | 0.64 | 0.64 | 0.55 |
| NanoHotpotQARetrieval | p1_thin | 7 | 5.10 | 1.45 | 1.68 | 6.88 |
| NanoHotpotQARetrieval | p2_thin | 4 | 4.87 | 0.48 | 0.56 | 1.00 |

Holm-separated pairs lead by more than any removal moved a contrast, so this endpoint could hardly fire. Strict reversals (any pair, including near-ties) were pre-specified for reporting (RD l.167) and are listed in the last column.

## RQ3, why κ ≈ 1

| Stage | Scope | median corr(fixed, refit) | median SD(refit − fixed)/SD(fixed) | max |
|---|---|---|---|---|
| validation | NanoFiQA2018Retrieval | 0.99989 | 0.015 | 0.041 |
| validation | NanoFEVERRetrieval | 0.99982 | 0.019 | 0.046 |
| validation | NanoNFCorpusRetrieval | 0.99995 | 0.010 | 0.027 |
| validation | NanoDBPediaRetrieval | 0.99990 | 0.014 | 0.033 |
| validation | NanoArguAnaRetrieval | 0.99992 | 0.013 | 0.031 |
| validation | NanoMSMARCORetrieval | 0.99986 | 0.017 | 0.034 |
| validation | NanoTouche2020Retrieval | 0.99903 | 0.044 | 0.182 |
| validation | equal_weight | 0.99968 | 0.025 | 0.071 |
| held_out | NanoFiQA2018Retrieval | 0.99993 | 0.012 | 0.032 |
| held_out | NanoFEVERRetrieval | 0.99987 | 0.016 | 0.041 |
| held_out | NanoNFCorpusRetrieval | 0.99997 | 0.008 | 0.020 |
| held_out | NanoDBPediaRetrieval | 0.99994 | 0.011 | 0.026 |
| held_out | NanoArguAnaRetrieval | 0.99995 | 0.010 | 0.025 |
| held_out | NanoMSMARCORetrieval | 0.99990 | 0.014 | 0.027 |
| held_out | NanoTouche2020Retrieval | 0.99945 | 0.033 | 0.137 |
| held_out | NanoClimateFeverRetrieval | 0.99993 | 0.012 | 0.029 |
| held_out | NanoQuoraRetrieval | 0.99987 | 0.016 | 0.044 |
| held_out | NanoNQRetrieval | 0.99995 | 0.010 | 0.035 |
| held_out | NanoSCIDOCSRetrieval | 0.99981 | 0.019 | 0.046 |
| held_out | NanoSciFactRetrieval | 0.99996 | 0.009 | 0.041 |
| held_out | NanoHotpotQARetrieval | 0.99992 | 0.013 | 0.035 |
| held_out | equal_weight | 0.99971 | 0.024 | 0.077 |

Refitting the 10 shared item parameters moves each bootstrap draw by about 1% of the query-sampling spread, as expected with about 5,000 rubric answers per query. The result is specific to the full judging budget and to this task suite; it does not extend to sparse budgets.

## Item parameters depend on the task suite

The 13-task pooled fit matches the released item parameters to within 0.0018, so the released parameters are in-sample for every held-out task. Moving from the 7-task to the 13-task fit shifts β by -2.0, -1.1, +3.3, +2.9, -2.4 bootstrap SDs. The largest per-task contrast shift is NanoFiQA2018Retrieval 0.127 pp, NanoFEVERRetrieval 0.051 pp, NanoNFCorpusRetrieval 0.055 pp, NanoDBPediaRetrieval 0.066 pp, NanoArguAnaRetrieval 0.041 pp, NanoMSMARCORetrieval 0.093 pp, NanoTouche2020Retrieval 0.504 pp. The query bootstrap holds the task set fixed and does not include this.
