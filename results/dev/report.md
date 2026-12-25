# dev

Split: dev. Questions: 59. Model: Qwen/Qwen2.5-1.5B-Instruct. Labeler: nli.

| Measure | Value |
|---|---|
| Accuracy before verification (model alone) | 16.9% |
| Accuracy, after verification | 62.7% |
| Change (95% interval) | +45.8 points (+32.2 to +57.6) |
| McNemar p | 1.49e-08 |
| Accuracy, retrieval-augmented without verification | 81.4% |
| Wrong answers fixed | 27 (55.1% of wrong answers) |
| Right answers broken | 0 (false correction rate 0.0%) |
| Wrong answers flagged | 83.7% |
| Right answers flagged | 20.0% |
| Source passage retrieved | 89.8% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 2.57 / 15.04 / 4.09 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 8.1 / 11.7 / 7.4 |
| Mean tokens: answer / verification | 95 / 983 |
