# test-grounded-trained

Split: test. Questions: 176. Model: OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov. Labeler: nli, trained.

| Measure | Value |
|---|---|
| Accuracy before verification (retrieval-augmented) | 80.1% |
| Accuracy, after verification | 81.8% |
| Change (95% interval) | +1.7 points (+0.0 to +4.0) |
| McNemar p | 0.25 |
| Accuracy, retrieval-augmented without verification | 80.1% |
| Wrong answers fixed | 3 (8.6% of wrong answers) |
| Right answers broken | 0 (false correction rate 0.0%) |
| Answers changed | 13, of which right afterwards: 84.6% |
| Wrong answers flagged | 60.0% |
| Right answers flagged | 15.6% |
| Source passage retrieved | 92.0% |
| Verifications that failed | 0 |
| Median seconds: answer / verification / retrieval-augmented | 3.61 / 4.46 / 3.61 |
| Mean API cost: answer / verification / retrieval-augmented | $0.00000 / $0.00000 / $0.00000 |
| Mean words: original / verified / retrieval-augmented | 13.6 / 13.9 / 13.6 |
| Mean tokens: answer / verification | 816 / 556 |
