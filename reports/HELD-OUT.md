# Held-out report

Frozen rules of PROTOCOL.md section B applied by `scripts/protocol_report.py` to the held-out run (tasks NanoClimateFever, NanoQuora, NanoNQ, NanoSCIDOCS, NanoSciFact, NanoHotpotQA; κ pooled over all 13 tasks). Full numbers: `reports/held_out_report.json`.

## RQ1, evidence variance (B4)

| Task | median SD_E (pp) | max λ | λ verdict | H1a | H1b |
|---|---|---|---|---|---|
| NanoClimateFeverRetrieval | 0.091 | 0.0046 | negligible | falsified (0.11 of pairs exclude −1) | supported |
| NanoQuoraRetrieval | 0.085 | 0.0088 | negligible | falsified (0.27 of pairs exclude −1) | supported |
| NanoNQRetrieval | 0.077 | 0.0044 | negligible | falsified (0.23 of pairs exclude −1) | supported |
| NanoSCIDOCSRetrieval | 0.054 | 0.0038 | negligible | falsified (0.20 of pairs exclude −1) | supported |
| NanoSciFactRetrieval | 0.119 | 0.0151 | negligible | falsified (0.16 of pairs exclude −1) | supported |
| NanoHotpotQARetrieval | 0.088 | 0.0106 | negligible | not falsified (0.02 of pairs exclude −1) | supported |

## RQ2, removal at matched budget (B5)

| Task | Design | H2a (M1, s=1/2) | H2c (M2, s=1/2) | median abs shift M1 s=2 (pp) | median abs shift M2 s=2 (pp) | Holm-separated reversals, any mechanism |
|---|---|---|---|---|---|---|
| NanoClimateFeverRetrieval | p1_thin | not supported / not supported | supported / supported | 0.091 | 0.532 | 0.00 per replicate |
| NanoClimateFeverRetrieval | p2_thin | not supported / not supported | supported / supported | 0.076 | 0.249 | 0.00 per replicate |
| NanoQuoraRetrieval | p1_thin | not supported / not supported | supported / supported | 0.066 | 0.454 | 0.00 per replicate |
| NanoQuoraRetrieval | p2_thin | not supported / not supported | supported / supported | 0.069 | 0.098 | 0.00 per replicate |
| NanoNQRetrieval | p1_thin | not supported / not supported | supported / supported | 0.045 | 0.213 | 0.00 per replicate |
| NanoNQRetrieval | p2_thin | not supported / not supported | supported / supported | 0.038 | 0.065 | 0.00 per replicate |
| NanoSCIDOCSRetrieval | p1_thin | not supported / not supported | supported / supported | 0.037 | 0.418 | 0.00 per replicate |
| NanoSCIDOCSRetrieval | p2_thin | not supported / not supported | supported / supported | 0.056 | 0.151 | 0.00 per replicate |
| NanoSciFactRetrieval | p1_thin | not supported / not supported | supported / supported | 0.127 | 0.146 | 0.00 per replicate |
| NanoSciFactRetrieval | p2_thin | not supported / not supported | supported / supported | 0.054 | 0.047 | 0.00 per replicate |
| NanoHotpotQARetrieval | p1_thin | not supported / not supported | supported / supported | 0.052 | 0.350 | 0.00 per replicate |
| NanoHotpotQARetrieval | p2_thin | not supported / not supported | supported / supported | 0.070 | 0.060 | 0.00 per replicate |

## RQ3, variance ratio κ (B6)

| Scope | median √κ | median 95% interval | negligible | inconclusive | different |
|---|---|---|---|---|---|
| NanoFiQA2018Retrieval | 1.000 | [0.996, 1.004] | 91 | 0 | 0 |
| NanoFEVERRetrieval | 1.001 | [0.996, 1.006] | 91 | 0 | 0 |
| NanoNFCorpusRetrieval | 1.000 | [0.997, 1.003] | 91 | 0 | 0 |
| NanoDBPediaRetrieval | 1.000 | [0.996, 1.004] | 91 | 0 | 0 |
| NanoArguAnaRetrieval | 1.000 | [0.997, 1.004] | 91 | 0 | 0 |
| NanoMSMARCORetrieval | 1.000 | [0.995, 1.005] | 91 | 0 | 0 |
| NanoTouche2020Retrieval | 1.000 | [0.987, 1.018] | 82 | 9 | 0 |
| NanoClimateFeverRetrieval | 1.000 | [0.997, 1.004] | 91 | 0 | 0 |
| NanoQuoraRetrieval | 1.000 | [0.995, 1.004] | 91 | 0 | 0 |
| NanoNQRetrieval | 1.000 | [0.997, 1.003] | 91 | 0 | 0 |
| NanoSCIDOCSRetrieval | 1.000 | [0.995, 1.005] | 91 | 0 | 0 |
| NanoSciFactRetrieval | 1.000 | [0.997, 1.003] | 91 | 0 | 0 |
| NanoHotpotQARetrieval | 1.000 | [0.995, 1.004] | 91 | 0 | 0 |
| equal_weight | 1.000 | [0.993, 1.006] | 91 | 0 | 0 |

All joint refits converged (largest projected gradient 9.7e-09). Monte Carlo SE was within a quarter of the interval half-width for every pair except in equal_weight (90 of 91); those intervals are reported with this limitation.

## Stop rules (B8)

The stop rules apply after the validation run (see reports/VALIDATION.md); the held-out run proceeded as specified.
Every joint refit converged and no analysis failed on a task.
