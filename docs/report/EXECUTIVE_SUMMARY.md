# AEGIS Lite

Evidence-Grounded LLM Verification System. Project summary by Mridul, 27 December 2026

**AEGIS Lite checks AI answers against documents, one fact at a time, and corrects only the facts that fail.** It is a complete machine learning project: a trained model, a live web app, an HTTP service, a database, 74 automated tests and an evaluation on questions kept aside from training.

| 12.5% to 57.4% | 9 of 93 | 80.1% | $0 |
|:---:|:---:|:---:|:---:|
| right answers before and after checking, from memory | changed answers that ended up wrong, down from 16 before training | right when the model reads the documents first (RAG) | API cost: every model runs on a processor |

## What was built

- **Verification pipeline:** a language model extracts claims, embeddings and FAISS find evidence, and two checkers label each claim. Every correction must pass the same check.
- **Trained claim checker:** DeBERTa fine-tuned on 20,900 pairs. It recognises contradictions 87% of the time, up from 28%, on 1,100 kept-back pairs.
- **Compact storage:** the training is stored as 4-bit differences, 22 MB instead of 87 MB.
- **Product:** a public Streamlit dashboard with optional history in Supabase, and a FastAPI service.

![Accuracy on 176 test questions.](images/accuracy.png)

_Accuracy on 176 test questions._

## What the evaluation showed

Checking clearly helps a model that answers from memory. Giving the model the documents first helps more, and checking on top of that adds little. The gain from training over the ready-made checker, 3.4 points, is too small to be sure of. A trial with a copy of Wikipedia was not released, because it approved too many wrong answers.

## Skills shown

Python, PyTorch, Transformers, FAISS, retrieval-augmented generation, natural language inference, fine-tuning, quantization, FastAPI, Streamlit, PostgreSQL, testing, experiment design and statistics.

**Live app:** [aegis-lite-mridul.streamlit.app](https://aegis-lite-mridul.streamlit.app)   **Code:** [github.com/Mridul-0052/aegis-lite](https://github.com/Mridul-0052/aegis-lite)
