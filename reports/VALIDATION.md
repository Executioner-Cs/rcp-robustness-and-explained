# Validation report

Frozen rules of PROTOCOL.md section B applied by `scripts/protocol_report.py` to the validation run (tasks NanoDBPedia, NanoArguAna, NanoMSMARCO, NanoTouche2020; κ pooled with the three development tasks). Full numbers: `reports/validation_report.json`.

## RQ1, evidence variance (B4)

| Task | median SD_E (pp) | max λ | λ verdict | H1a | H1b |
|---|---|---|---|---|---|
| NanoDBPediaRetrieval | 0.080 | 0.0105 | negligible | not falsified (0.10 of pairs exclude −1) | supported |
| NanoArguAnaRetrieval | 0.064 | 0.0028 | negligible | not falsified (0.02 of pairs exclude −1) | supported |
| NanoMSMARCORetrieval | 0.063 | 0.0083 | negligible | falsified (0.14 of pairs exclude −1) | supported |
| NanoTouche2020Retrieval | 0.052 | 0.0059 | negligible | not falsified (0.09 of pairs exclude −1) | supported |

## RQ2, removal at matched budget (B5)

| Task | Design | H2a (M1, s=1/2) | H2c (M2, s=1/2) | median abs shift M1 s=2 (pp) | median abs shift M2 s=2 (pp) | Holm-separated reversals, any mechanism |
|---|---|---|---|---|---|---|
| NanoDBPediaRetrieval | p1_thin | not supported / not supported | supported / supported | 0.063 | 0.144 | 0.00 per replicate |
| NanoDBPediaRetrieval | p2_thin | not supported / not supported | supported / supported | 0.028 | 0.062 | 0.00 per replicate |
| NanoArguAnaRetrieval | p1_thin | not supported / not supported | supported / supported | 0.139 | 0.550 | 0.00 per replicate |
| NanoArguAnaRetrieval | p2_thin | not supported / not supported | supported / supported | 0.128 | 0.272 | 0.00 per replicate |
| NanoMSMARCORetrieval | p1_thin | not supported / not supported | supported / supported | 0.044 | 0.087 | 0.00 per replicate |
| NanoMSMARCORetrieval | p2_thin | not supported / not supported | supported / supported | 0.029 | 0.040 | 0.00 per replicate |
| NanoTouche2020Retrieval | p1_thin | not supported / not supported | supported / supported | 0.055 | 0.512 | 0.00 per replicate |
| NanoTouche2020Retrieval | p2_thin | not supported / not supported | supported / supported | 0.079 | 0.198 | 0.00 per replicate |

## RQ3, variance ratio κ (B6)

| Scope | median √κ | median 95% interval | negligible | inconclusive | different |
|---|---|---|---|---|---|
| NanoFiQA2018Retrieval | 1.000 | [0.994, 1.005] | 91 | 0 | 0 |
| NanoFEVERRetrieval | 1.000 | [0.994, 1.007] | 91 | 0 | 0 |
| NanoNFCorpusRetrieval | 1.000 | [0.997, 1.003] | 91 | 0 | 0 |
| NanoDBPediaRetrieval | 1.000 | [0.995, 1.005] | 91 | 0 | 0 |
| NanoArguAnaRetrieval | 1.000 | [0.996, 1.005] | 91 | 0 | 0 |
| NanoMSMARCORetrieval | 1.000 | [0.994, 1.005] | 91 | 0 | 0 |
| NanoTouche2020Retrieval | 1.000 | [0.986, 1.019] | 69 | 22 | 0 |
| equal_weight | 1.000 | [0.994, 1.008] | 91 | 0 | 0 |

All joint refits converged (largest projected gradient 9.9e-09). Monte Carlo SE was within a quarter of the interval half-width for every pair.

## Stop rules (B8)

1. Not every validation κ verdict is negligible (NanoTouche2020: 22 of 91 inconclusive), so RQ3 is not closed as a null; the held-out κ run proceeds as specified.
2. M1 as well as M2 shifted results (H2a not supported), so RQ2 is not narrowed to M2.
3. Every joint refit converged; regime R is retained.
4. No analysis failed on a task. The first NanoArguAna run errored before writing output and was rerun after deviation 4.
