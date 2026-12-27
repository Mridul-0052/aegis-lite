# test-grounded-published

Split: test. Questions: 176. Model: OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov. Labeler: nli, as published.

| Measure | Value |
|---|---|
| Accuracy before verification (retrieval-augmented) | 80.1% |
| Accuracy, after verification | 82.4% |
| Change (95% interval) | +2.3 points (+0.6 to +4.5) |
| McNemar p | 0.125 |
| Accuracy, retrieval-augmented without verification | 80.1% |
| Wrong answers fixed | 4 (11.4% of wrong answers) |
| Right answers broken | 0 (false correction rate 0.0%) |
| Answers changed | 12, of which right afterwards: 83.3% |
| Wrong answers flagged | 37.1% |
| Right answers flagged | 11.3% |
| Source passage retrieved | 92.0% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 3.61 / 4.16 / 3.61 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 13.6 / 13.9 / 13.6 |
| Mean tokens: answer / verification | 816 / 485 |
