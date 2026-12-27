# test-trained

Split: test. Questions: 176. Model: OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov. Labeler: nli, trained.

| Measure | Value |
|---|---|
| Accuracy before verification (model alone) | 12.5% |
| Accuracy, after verification | 57.4% |
| Change (95% interval) | +44.9 points (+37.5 to +52.3) |
| McNemar p | 6.78e-23 |
| Accuracy, retrieval-augmented without verification | 80.1% |
| Wrong answers fixed | 80 (51.9% of wrong answers) |
| Right answers broken | 1 (false correction rate 4.5%) |
| Answers changed | 93, of which right afterwards: 90.3% |
| Wrong answers flagged | 85.1% |
| Right answers flagged | 22.7% |
| Source passage retrieved | 92.0% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 1.43 / 8.43 / 3.61 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 10.6 / 13.3 / 13.6 |
| Mean tokens: answer / verification | 100 / 1003 |
