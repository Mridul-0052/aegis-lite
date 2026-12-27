# test-published

Split: test. Questions: 176. Model: OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov. Labeler: nli, as published.

| Measure | Value |
|---|---|
| Accuracy before verification (model alone) | 12.5% |
| Accuracy, after verification | 54.0% |
| Change (95% interval) | +41.5 points (+34.1 to +48.9) |
| McNemar p | 2.12e-22 |
| Accuracy, retrieval-augmented without verification | 80.1% |
| Wrong answers fixed | 73 (47.4% of wrong answers) |
| Right answers broken | 0 (false correction rate 0.0%) |
| Answers changed | 93, of which right afterwards: 82.8% |
| Wrong answers flagged | 71.4% |
| Right answers flagged | 22.7% |
| Source passage retrieved | 92.0% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 1.43 / 8.40 / 3.61 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 10.6 / 14.0 / 13.6 |
| Mean tokens: answer / verification | 100 / 896 |
