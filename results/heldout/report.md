# heldout

Split: heldout. Questions: 176. Model: Qwen/Qwen2.5-1.5B-Instruct. Labeler: nli.

| Measure | Value |
|---|---|
| Accuracy before verification (model alone) | 21.0% |
| Accuracy, after verification | 60.2% |
| Change (95% interval) | +39.2 points (+31.2 to +47.2) |
| McNemar p | 7.98e-17 |
| Accuracy, retrieval-augmented without verification | 79.5% |
| Wrong answers fixed | 74 (53.2% of wrong answers) |
| Right answers broken | 5 (false correction rate 13.5%) |
| Wrong answers flagged | 75.5% |
| Right answers flagged | 40.5% |
| Source passage retrieved | 87.5% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 2.76 / 15.66 / 4.06 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 9.7 / 14.7 / 7.9 |
| Mean tokens: answer / verification | 98 / 988 |
