# dev-trained

Split: dev. Questions: 59. Model: OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov. Labeler: nli, trained.

| Measure | Value |
|---|---|
| Accuracy before verification (model alone) | 16.9% |
| Accuracy, after verification | 54.2% |
| Change (95% interval) | +37.3 points (+23.7 to +50.8) |
| McNemar p | 2.98e-06 |
| Accuracy, retrieval-augmented without verification | 78.0% |
| Wrong answers fixed | 23 (46.9% of wrong answers) |
| Right answers broken | 1 (false correction rate 10.0%) |
| Answers changed | 26, of which right afterwards: 92.3% |
| Wrong answers flagged | 79.6% |
| Right answers flagged | 20.0% |
| Source passage retrieved | 89.8% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 1.36 / 8.70 / 3.70 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 9.5 / 11.4 / 11.0 |
| Mean tokens: answer / verification | 97 / 955 |
