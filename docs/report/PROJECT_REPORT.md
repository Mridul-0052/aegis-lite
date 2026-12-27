# AEGIS Lite

**Evidence-Grounded LLM Verification System**

AI Engineering and Machine Learning Project

| | |
|---|---|
| Author | Mridul ([github.com/Mridul-0052](https://github.com/Mridul-0052)) |
| Version | Report 1.0, describing commit 88f25f6 |
| Date | 27 December 2026 |
| Live app | <https://aegis-lite-mridul.streamlit.app> |

## Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [System Architecture](#4-system-architecture)
5. [Complete Working Process](#5-complete-working-process)
6. [Technology Stack](#6-technology-stack)
7. [Machine Learning Implementation](#7-machine-learning-implementation)
8. [Repository Structure](#8-repository-structure)
9. [Code Walkthrough](#9-code-walkthrough)
10. [Training Methodology](#10-training-methodology)
11. [Experimental Results](#11-experimental-results)
12. [Strengths and Limitations](#12-strengths-and-limitations)
13. [Case Study: Why Wikipedia Was Left Out](#13-case-study-why-wikipedia-was-left-out)
14. [Testing and Deployment](#14-testing-and-deployment)
15. [Future Improvements](#15-future-improvements)
16. [Interview Preparation](#16-interview-preparation)
17. [Conclusion](#17-conclusion)

## 1. Executive Summary

**The problem.** Language models answer questions fluently even when they are wrong, and nothing in the wording warns the reader.

**The solution.** AEGIS Lite takes an AI answer, splits it into single factual claims, looks for evidence for each claim in a set of documents, and labels the claim supported, contradicted or lacking evidence. It then rewrites only the claims that failed, and only when the replacement passes the same check.

**The implementation.** It is a Python system with a web dashboard, an HTTP service, a fine-tuned claim checker, an optional history database and 74 automated tests. Everything runs on an ordinary processor with free, open models. The dashboard is [live on the web](https://aegis-lite-mridul.streamlit.app).

| 12.5% to 57.4% | 80.1% | 1 of 22 | $0 |
|:---:|:---:|:---:|:---:|
| right answers before and after checking, when the model answers from memory | right answers when the model simply reads the documents first (RAG) | right answers broken by checking with the trained checker | API cost, because every model ran locally |

### Main findings

- **Checking helps a model that answers from memory.** On 176 test questions it added 44.9 percentage points (95% interval +37.5 to +52.3).
- **Reading the documents first helps more.** Retrieval-augmented generation (RAG) reached 80.1% and was faster than answering and then checking.
- **Checking on top of RAG added little.** It gained three or four answers out of 176, too few to be sure the gain is real.
- **Training the checker made corrections cleaner.** Changed answers that ended up wrong fell from 16 of 93 to 9 of 93. The gain in overall accuracy, 3.4 points, could be chance (p = 0.31).
- **The system depends on its documents.** A trial with a copy of Wikipedia approved too many wrong answers, so it was not published (section 13).

> **How to read the numbers**<br>
> Key results carry a label. _(measured)_ means it was recalculated for this report from saved answers or the stored weights. _(reported)_ means it comes from project records and was not repeated. _(estimate)_ means a judgement or estimate, not a measurement. Nobody outside the project has reproduced any of these results.

## 2. Problem Statement

### Language models can be confidently wrong

A language model writes by predicting likely text. Likely text is often true, but the model has no built-in step that looks a fact up. When it states something false as if it were true, this is called a **hallucination**.

The test model shows how large the problem can be. Asked 176 factual questions without documents, it answered 22 correctly, or 12.5% _(measured)_. It is a small model, so larger ones would do better, but the wrong answers read just as smoothly as the right ones.

### Three kinds of failure

| Failure | What it looks like | What the reader needs |
|---|---|---|
| Unsupported claim | The answer adds a detail that no source backs | A sign that nothing confirms it |
| Incorrect claim | "Nikola Tesla was born in Germany" | The correct fact and its source |
| True but beside the point | A correct fact that does not answer the question | A check against the question as well as the facts |

### Why not ask the model to check itself?

The same knowledge that produced the mistake would judge it. Published research found that models often fail to improve their reasoning when they correct themselves without outside feedback [1]. This project met a related effect: when the correction step was shown the wrong claim, it tended to repeat it _(reported)_. The final design hides the claim from that step.

### Why evidence matters

Evidence turns "trust the model" into something a person can inspect. Each label points to a passage, and "insufficient evidence" is an allowed result. It also limits what the system can promise: a claim can only be checked against what the documents contain.

## 3. Project Objectives

These are the goals the repository implements, with the place where each can be verified.

| Objective | What was built | Where |
|---|---|---|
| Check answers claim by claim | Claim extraction, retrieval and three labels | `aegis/pipeline.py` |
| Show evidence | Every decisive label names its passage | `aegis/labeling.py` |
| Change only what failed | Sentences without a corrected claim are copied through | `apply_edits` |
| Avoid bad corrections | A correction must pass the same check as a claim | `Aegis._correct` |
| Improve the claim checker | DeBERTa fine-tuned on pairs made from SQuAD | `training/` |
| Measure honestly | Test articles set aside before training, graded without a model | `evaluation/` |
| Run without a GPU or paid API | 4-bit language model on a processor | `aegis/llm.py` |
| Be usable | Dashboard, HTTP service, optional history | `app.py`, `api.py` |

## 4. System Architecture

Two programs, the dashboard and the HTTP service, use the same verification pipeline. The pipeline has four steps and calls on three shared parts.

![System architecture. File names show where each part lives.](images/architecture.png)

_Figure 1. System architecture. File names show where each part lives._

### Every component and its connections

| Component | What it does | Connects to |
|---|---|---|
| User interface | A Streamlit dashboard with four pages: Verify Answer, Verification History, Evaluation Dashboard and Settings | Calls the pipeline directly, in the same process. It does not go through FastAPI |
| FastAPI backend | Lets other programs check an answer with `POST /verify` | Calls the same pipeline and can save to Supabase |
| Language model | Answers questions, extracts claims and looks up corrections. It returns structured JSON | Used by steps 1 and 4 |
| Claim extraction | Turns an answer into single claims, each with the question it answers and its sentence number | Feeds retrieval |
| Document retrieval | Finds the four passages closest in meaning to each claim | Feeds classification and correction |
| Claim classification | Labels each claim supported, contradicted or insufficient evidence | Sends failed claims to correction |
| Correction engine | Looks up the fact, checks the new statement, then replaces the claim | Uses all three shared parts |
| Supabase history | Stores results if two settings are present. Without them nothing is stored in a database | Written after a check. A failure is logged and the answer still returned |

> **One check at a time**<br>
> A lock called `TURN` in `aegis/pipeline.py` lets one check run at a time in each program. The free server has two processor cores and little memory, so parallel checks would slow each other down. A request that waits longer than 120 seconds is told the server is busy.

## 5. Complete Working Process

![Verification workflow, from question to result.](images/workflow.png)

_Figure 2. Verification workflow, from question to result._

### A real example, step by step

This run used the built-in documents and the same models as the live app. The question was **"Who was Nikola Tesla?"** and the answer to check was:

> **Answer to check**<br>
> Nikola Tesla was an inventor. Nikola Tesla was born in Germany. Nikola Tesla died in New York City in 1943.

#### Step 1. Extract claims

The answer is split into sentences 0, 1 and 2. The language model returns one claim for each, plus the question that the claim answers.

#### Step 2. Retrieve evidence

The question and claim are turned into a vector and compared with 2,067 passage vectors. For the birthplace claim, the closest passages had similarity scores of 0.733, 0.706, 0.680 and 0.663.

#### Step 3. Label the claims

| Claim | Label | Confidence | Evidence |
|---|---|---:|---|
| Nikola Tesla was an inventor. | Supported | 0.983 | `Nikola_Tesla#0` |
| Nikola Tesla was born in Germany. | Contradicted | 0.974 | `Nikola_Tesla#4` |
| Nikola Tesla died in New York City in 1943. | Insufficient evidence | 0.532 | None |

#### Step 4. Look up and check corrections

For each failed claim the model gets the claim's question and four passages, but not the claim itself. It answered "born in Smiljan, Austrian Empire (modern-day Croatia)" and "died on 7 January 1943". Both statements passed the check and replaced the old sentences.

> **Final answer**<br>
> Nikola Tesla was an inventor. Nikola Tesla was born in Smiljan, Austrian Empire (modern-day Croatia). Nikola Tesla died on 7 January 1943.

The run made 3 language model calls, using 1,411 input and 142 output tokens, at an API cost of $0 _(measured)_.

> **What this example also shows**<br>
> Tesla did die in New York City. The passages found did not state it clearly enough, so the claim failed and the correction dropped a true detail. "Insufficient evidence" means "not confirmed here", not "false".

![The same check in the dashboard, running on 2 processor cores.](images/screen-verify.png)

_Figure 3. The same check in the dashboard, running on 2 processor cores._

## 6. Technology Stack

Taken from `requirements.txt` and the source code. An asterisk marks a reason stated in the repository. The others are the usual engineering reasons for the choice _(estimate)_.

| Technology | Purpose here | Why it suits the project |
|---|---|---|
| Python 3.11+ | The whole system | The machine learning libraries used are built for it |
| Qwen2.5-1.5B-Instruct | Answers, claim extraction, correction | Free and open, small enough for a processor\* |
| OpenVINO GenAI | Runs the 4-bit version of Qwen | Compressed for ordinary computers\* |
| Transformers, PyTorch | Runs the full-size model, trains the checker | Standard tools for loading and fine-tuning models |
| xgrammar | Forces the local model to write valid JSON | Later code can rely on the fields being present |
| Anthropic SDK | Optional Claude provider | A stronger model through an API. Written but never evaluated\* |
| Sentence Transformers | Text vectors with all-MiniLM-L6-v2 | Compares meaning, not only shared words |
| FAISS | Finds the nearest passage vectors | Exact search is instant at this size |
| DeBERTa-v3-small (NLI) | Claim checker | No language model call, so fast and free\* |
| safetensors | Stores trained weight differences | A weight format that cannot run code when loaded |
| Pydantic | Defines and validates data | One definition serves the model output, pipeline and API |
| FastAPI, Uvicorn | HTTP service | Validates requests and writes API documentation by itself |
| Streamlit | Dashboard and hosting | Web interface in Python, with free hosting |
| Supabase | Optional history | A hosted PostgreSQL database with row level security |
| pytest, httpx | Tests | Test without a model, key or network connection |

## 7. Machine Learning Implementation

Four models work together. Only the last one was trained for this project.

| Model | Job | Trained here? |
|---|---|---|
| Qwen2.5-1.5B-Instruct, 4-bit | Write answers, extract claims, find facts | No |
| all-MiniLM-L6-v2 | Turn text into 384 numbers | No |
| cross-encoder/nli-deberta-v3-small | Judge whether evidence backs a statement | No |
| The same DeBERTa, fine-tuned | Judge whether evidence backs it as an answer to the question | Yes |

### The base language model

Qwen2.5-1.5B-Instruct has about 1.5 billion parameters. The compressed version stores its main weights in 4 bits, which makes it practical on a small server. The code asks for JSON that matches a fixed shape, so a claim always arrives with its text, question and sentence number.

### Embeddings and FAISS retrieval

An **embedding** is a list of numbers that places a text on a map of meaning. Texts with similar meaning land close together. Each passage, 123 words long on average, becomes 384 numbers. **Cosine similarity** measures how closely two of these arrows point the same way.

```text
cos(q, p) = (q · p) / (|q| × |p|) = q₁p₁ + q₂p₂ + … + q₃₈₄p₃₈₄
```

The second form holds because every vector is scaled to length 1. A score of 1 means the same direction, and 0 means unrelated. FAISS `IndexFlatIP` computes this sum for every passage and returns the highest scores.

### Natural language inference

**Natural language inference (NLI)** asks one question about two texts: does the first show that the second is true (entailment), show that it is false (contradiction), or settle nothing (neutral)? The model returns three raw scores, which **softmax** turns into probabilities.

```text
P(k) = e^(zₖ) / (e^(z₁) + e^(z₂) + e^(z₃))
```

z is a raw score. The largest score takes the largest share, and the three shares add up to 1. For "born in Germany" against the passage about his birth, the raw scores 5.84, −3.58 and −2.27 give a contradiction probability of 0.9996.

NLI models are trained on short texts, so each passage is cut into **windows**: single sentences and pairs of neighbours, each with the article title in front. Only the closest passage may contradict a claim, because unrelated text often scores as a contradiction.

### Two checkers, multiplied

The published checker judges whether the statement is true according to the evidence. The trained checker reads the claim's question as well, so it can reject a true statement that does not answer it. A label needs agreement from both.

```text
S = max over windows w of
    P_pub(entailment | w, claim) × P_trained(entailment | w, question + claim)
```

The claim is supported if S is at least 0.5. Otherwise the same product for contradiction, on the closest passage only, must reach 0.5. If neither does, the label is insufficient evidence.

### Fine-tuning

Fine-tuning continues training a finished model on new examples. **Cross-entropy loss** is low when the right label got a high probability, and the weights are nudged to lower it.

```text
Loss = −ln P(correct label)
```

If the model gives the right label a probability of 0.9, the loss is 0.11. At 0.1 it is 2.30, so confident mistakes are punished most.

### Quantization and compressed weights

**Quantization** stores numbers with fewer bits. The project uses it twice: in the 4-bit language model, which was downloaded ready-made, and in its own storage of the trained checker. The checker has 141.9 million parameters. Its word embeddings, 98.4 million of them, were left unchanged, so about 43 million weights differ from the published model. Only those differences are stored.

```text
step = largest |Δ| in the row / 7
n = round(Δ / step)
restored Δ = n × step
```

Δ is trained weight minus published weight. n is a whole number from −7 to 7, so two fit in one byte.

**A small example, run through aegis/weights.py**

```python
row of differences   0.0140   -0.0070    0.0031   -0.0009
step                 0.0020
stored numbers            7        -4         2         0
restored             0.0140   -0.0080    0.0040    0.0000
```

The files take 22 MB instead of 87 MB at 16-bit precision. On 517 claims and corrections, the compressed checker gave the same label as the full-size one 516 times _(reported)_.

### Model limitations

- The small language model knows few facts and sometimes extracts or looks up the wrong thing. If the right passage is not found, no later step can recover.
- The checker accepts some false claims, such as "The Carolina Panthers won Super Bowl 50".
- Confidence scores were not calibrated, so 0.9 does not mean "right 90% of the time".

## 8. Repository Structure

![Repository structure, grouped by purpose.](images/repository.png)

_Figure 4. Repository structure, grouped by purpose._

### Directory tree

```text
aegis-lite/
├── app.py                    starts the dashboard
├── api.py                    HTTP service
├── requirements.txt          Python packages
├── .env.example              settings template, without secrets
├── .streamlit/config.toml    dashboard theme
├── aegis/                    the verification library
│   ├── pipeline.py           the four steps, from answer to correction
│   ├── labeling.py           claim checkers
│   ├── retrieval.py          passages, vectors and FAISS search
│   ├── llm.py                Claude, Transformers and OpenVINO providers
│   ├── weights.py            4-bit storage of trained differences
│   ├── history.py            optional Supabase history
│   ├── schemas.py            shared data types
│   ├── text.py               sentence splitting, change highlighting
│   └── config.py             settings from environment variables
├── dashboard/                pages, shared parts, styles and logo
├── training/                 build_pairs.py, train_checker.py
├── evaluation/               build_dataset.py, run.py, metrics.py
├── models/checker/           trained differences, 7 files, 22 MB
├── data/                     2 document sets, 3 question splits
├── results/                  9 evaluation runs with every answer
├── supabase/migrations/      2 SQL files that create the history table
├── tests/                    74 tests
└── docs/demo.png             screenshot for the README
```

### The files that matter most

| File or folder | Role |
|---|---|
| `aegis/pipeline.py` | The heart of the project. Holds the prompts, the `Aegis` class and the rules for corrections |
| `aegis/labeling.py` | Two interchangeable checkers: one asks the language model, the other uses the two DeBERTa models |
| `aegis/retrieval.py` | Loads documents, cuts long texts, embeds them and searches. Vectors are cached, because embedding is the slow part |
| `aegis/llm.py` | One `complete` method for each provider, so the pipeline does not care which model answers |
| `aegis/schemas.py` | Pydantic classes for claims, passages, edits and results |
| `dashboard/verify.py` | The Verify Answer page: input, progress, both answers, claims and evidence |
| `evaluation/run.py` | Runs a question split, saves each answer as it goes and continues after an interruption |
| `results/<run>/` | `rows.jsonl` has every answer, `metrics.json` the scores and `report.md` a readable summary |
| `data/corpus.jsonl` | 2,067 passages from 48 Wikipedia articles, used by the live app |
| `data/corpus_test.jsonl` | 3,503 passages from 84 articles, used for the test |
| `tests/conftest.py` | Stand-ins for the language model and the embedding model |

## 9. Code Walkthrough

Seven functions explain how the system works, followed by the training loop. The code is copied from the repository with its real line numbers. The outputs come from real runs.

### Python words that appear often

| Word | Meaning |
|---|---|
| `def` | Starts a function: a named block of code that can be called |
| `self` | The object that the function belongs to. `self.llm` is that object's language model |
| `return` | Ends the function and hands back a result |
| `for … in` | Repeats a block for each item |
| `if`, `elif`, `else` | Choose between blocks of code |
| `[x for x in items]` | A list comprehension: builds a list in one line |
| `->` | Says what type of value the function returns. It is documentation, not a rule Python enforces |
| `lambda` | A tiny function without a name |
| `with` | Runs a block inside a helper that sets up before and cleans up after |
| `f"…"` | Text in which `{…}` is replaced by a value |
| `None` | The value for "nothing" |

### 9.1 Aegis.verify: the whole check

This function runs the four steps in order. It is needed so that the dashboard, the HTTP service and the evaluation all check answers in exactly the same way.

**aegis/pipeline.py, inside Aegis.verify**

```python
124          sentences = split_sentences(answer)
125          with timed("extract"):
126              claims = self._extract(question, sentences, usage)
127          with timed("retrieve"):
128              evidence = [self.retriever.search(f"{question} {c.text}", top_k) for c in claims]
129          with timed("label"):
130              checked = self._label(claims, evidence, usage)
131          flagged = [c for c in checked if c.label is not Label.SUPPORTED]
132          edits: list[Edit] = []
133          rejected: list[RejectedEdit] = []
134          if any(c.label is not Label.SUPPORTED for c in checked):
135              with timed("correct"):
136                  edits, rejected = self._correct(question, checked, top_k, usage)
137          final = apply_edits(answer, sentences, checked, edits)
138          return Verification(
139              question=question,
140              original_answer=answer,
141              final_answer=final,
142              claims=checked,
143              edits=edits,
144              rejected_edits=rejected,
145              usage=usage,
146              seconds=seconds,
147          )
```

| Lines | What they do |
|---|---|
| 124 | Split the answer into sentences, so that good ones can be kept word for word. |
| 125–126 | Ask the language model for the claims, and time it. |
| 127–128 | Search with the question and the claim together, once per claim. |
| 129–130 | Label each claim using its passages. |
| 131 | Collect the claims that were not supported. Later code does not use this list, so the line could be removed. |
| 132–133 | Start with no edits and no rejected edits. |
| 134–136 | Look for corrections only if at least one claim failed. |
| 137 | Put the final answer together. |
| 138–147 | Return everything, including evidence, cost and time. |

| Keyword or name | Meaning |
|---|---|
| `timed("extract")` | A helper defined just above. It reports the stage and measures its seconds |
| `is not` | Checks whether two things are different objects. Each label exists once, so this is safe |
| `any(…)` | True if at least one item is true |
| `list[Edit]` | A type hint: a list that holds `Edit` objects |

|   |   |
|---|---|
| Inputs | A question, an answer, and optionally the number of passages |
| Output | A `Verification` object |
| How it runs | Top to bottom. If every claim is supported, the correction step and its language model calls are skipped. |

**Expected output, from a real run**

```text
original_answer : Nikola Tesla was an inventor. Nikola Tesla was born in Germany. Nikola
                  Tesla died in New York City in 1943.
final_answer    : Nikola Tesla was an inventor. Nikola Tesla was born in Smiljan, Austrian
                  Empire (modern-day Croatia). Nikola Tesla died on 7 January 1943.
labels          : supported, contradicted, insufficient_evidence
edits           : 2        usage.calls : 3        usage.cost_usd : 0.0
```

### 9.2 Retriever.search: find evidence

Every label depends on the passages found here. The function turns the query into a vector and asks FAISS for the closest passages.

**aegis/retrieval.py**

```python
 72      def search(self, query: str, k: int) -> list[Passage]:
 73          scores, rows = self.index.search(self._embed([query]), min(k, len(self.passages)))
 74          return [self.passages[r].model_copy(update={"score": float(s)}) for s, r in zip(scores[0], rows[0])]
```

| Lines | What they do |
|---|---|
| 72 | Take a query and the number of passages wanted, `k`. |
| 73 | Embed the query and search. FAISS returns the scores and the row numbers of the passages. `min` avoids asking for more passages than exist. |
| 74 | Match each score with its passage and return copies that carry the score. |

| Keyword or name | Meaning |
|---|---|
| `self.index` | The FAISS index that holds all passage vectors |
| `scores[0]` | Results for the first query. FAISS accepts many queries, but only one is sent |
| `zip(a, b)` | Walks through two lists side by side |
| `model_copy(update=…)` | Pydantic: copy an object with one field changed, so the original stays untouched |
| `float(s)` | Turns a NumPy number into an ordinary Python one |

|   |   |
|---|---|
| Inputs | A query and `k`, normally 4 |
| Output | Up to `k` `Passage` objects, best first |
| How it runs | Embed, search, attach scores. It takes about 0.01 seconds per question on average. |

**Expected output, from a real run**

```text
search("Who was Nikola Tesla? Nikola Tesla was born in Germany.", 4)
Nikola_Tesla#4    0.733     the passage about his birth in Smiljan
Nikola_Tesla#0    0.706
Nikola_Tesla#27   0.680
Nikola_Tesla#28   0.663
```

### 9.3 entail_and_contradict: from scores to probabilities

The checker returns raw scores that are hard to compare. This function turns them into probabilities between 0 and 1.

**aegis/labeling.py**

```python
135  def entail_and_contradict(model, pairs: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
136      logits = np.asarray(model.predict(pairs, batch_size=4, show_progress_bar=False), dtype="float64")
137      exp = np.exp(logits - logits.max(axis=1, keepdims=True))
138      probabilities = exp / exp.sum(axis=1, keepdims=True)
139      column = {name.lower(): int(i) for i, name in model.config.id2label.items()}
140      return probabilities[:, column["entailment"]].copy(), probabilities[:, column["contradiction"]].copy()
```

| Lines | What they do |
|---|---|
| 135 | Take a model and a list of (evidence, statement) pairs. |
| 136 | Get three raw scores per pair, four pairs at a time. |
| 137 | Subtract the largest score, then apply the exponential. The subtraction prevents huge numbers and does not change the result. |
| 138 | Divide by the sum, so each row adds up to 1. This completes softmax. |
| 139 | Find which column holds which label. |
| 140 | Return the entailment and contradiction columns. |

| Keyword or name | Meaning |
|---|---|
| `logits` | The usual name for a model's raw scores |
| `axis=1` | Work across each row, not down the columns |
| `keepdims=True` | Keep the shape, so the subtraction lines up |
| `[:, i]` | NumPy: all rows, column i |
| `.copy()` | A separate array, because the caller changes it |

|   |   |
|---|---|
| Inputs | A checker and a list of text pairs |
| Output | Two arrays with one probability per pair |
| How it runs | All pairs go through the model, then the arithmetic runs on the whole table at once. |

**Expected output, from a real run**

```text
evidence: "Nikola Tesla. Tesla was born on 10 July ... in the village of Smiljan ..."
statement                                 entailment   contradiction
Nikola Tesla was born in Germany.             0.0001          0.9996
Nikola Tesla was born in Smiljan ...          0.9955          0.0013
```

### 9.4 NLILabeler._label_one: decide the label

This is the decision at the centre of the system. It combines two checkers and picks one of three labels.

**aegis/labeling.py**

```python
105      def _label_one(self, claim: Claim, passages: list[Passage]) -> CheckedClaim:
106          premises = [(i, text) for i, passage in enumerate(passages) for text in windows(passage)]
107          support, contradict = entail_and_contradict(self.published, [(text, claim.text) for _, text in premises])
108          # Off-topic text often scores as a contradiction, so only the closest passage may contradict.
109          contradict[[i != 0 for i, _ in premises]] = 0.0
110  
111          if self.trained:
112              # Scores are multiplied, so a window that already fails cannot recover and is skipped.
113              open_ = np.flatnonzero((support >= self.support_threshold) | (contradict >= self.contradict_threshold))
114              if open_.size:
115                  statement = with_question(claim.question, claim.text)
116                  agree = entail_and_contradict(self.trained, [(premises[i][1], statement) for i in open_])
117                  support[open_] *= agree[0]
118                  contradict[open_] *= agree[1]
119  
120          if support.max() >= self.support_threshold:
121              label, best, confidence = Label.SUPPORTED, int(support.argmax()), support.max()
122          elif contradict.max() >= self.contradict_threshold:
123              label, best, confidence = Label.CONTRADICTED, int(contradict.argmax()), contradict.max()
124          else:
125              label, best, confidence = Label.INSUFFICIENT, None, 1 - max(support.max(), contradict.max())
126          return CheckedClaim(
127              **claim.model_dump(),
128              label=label,
129              evidence_id=None if best is None else passages[premises[best][0]].id,
130              confidence=float(confidence),
131              passages=passages,
132          )
```

| Lines | What they do |
|---|---|
| 105 | Take one claim and its passages. |
| 106 | Cut each passage into windows and remember which passage each came from. |
| 107 | Score every window with the published checker. |
| 109 | Set contradiction to zero for all but the closest passage (number 0). |
| 111–114 | If there is a trained checker, find the windows that could still pass. |
| 115–118 | Score those windows with the trained checker, which also sees the question, and multiply. |
| 120–121 | Supported, if the best support score reaches the threshold. |
| 122–123 | Otherwise contradicted, if that score reaches its threshold. |
| 124–125 | Otherwise insufficient evidence. |
| 126–132 | Return the claim with its label, evidence, confidence and passages. |

| Keyword or name | Meaning |
|---|---|
| `enumerate` | Gives each item together with its position |
| `np.flatnonzero` | The positions where a condition is true |
| `\|` | "Or", applied to whole arrays |
| `*=` | Multiply and store the result in place |
| `argmax()` | The position of the largest value |
| `**claim.model_dump()` | Pass all of the claim's fields as named arguments |
| `_label_one` | The leading underscore marks a function for internal use |

|   |   |
|---|---|
| Inputs | One `Claim` and its list of passages |
| Output | One `CheckedClaim` |
| How it runs | The published checker always runs. The trained one runs only on windows that can still pass, which saves time. |

**Expected output, from a real run**

```text
claim       : Nikola Tesla was born in Germany.
label       : contradicted
evidence_id : Nikola_Tesla#4
confidence  : 0.974
```

### 9.5 Aegis._correct: look up the fact

This step produces corrections. Two safeguards matter: the model never sees the failed claim, and each proposal must pass the same check.

**aegis/pipeline.py, inside Aegis.\_correct**

```python
172          edits, rejected = [], []
173          for claim in checked:
174              if claim.label is Label.SUPPORTED:
175                  continue
176              passages = self.retriever.search(f"{question} {claim.question}", top_k)
177              prompt = f"Passages:\n{format_passages(passages)}\n\nQuestion: {claim.question}"
178              finding, used = self.llm.complete(FIND_SYSTEM, prompt, Finding)
179              add_usage(usage, used)
180              statement = (finding.statement or "").strip()
181              if not statement or statement == claim.text:
182                  continue
183              # A correction is itself a claim, so it must pass the same check before it is used.
184              proposal = Claim(text=statement, question=claim.question, sentence=claim.sentence)
185              [verdict] = self._label([proposal], [passages], usage)
186              if verdict.label is Label.SUPPORTED:
187                  edits.append(
188                      Edit(sentence=claim.sentence, before=claim.text, after=statement, evidence_id=verdict.evidence_id)
189                  )
190              else:
191                  rejected.append(RejectedEdit(sentence=claim.sentence, proposed=statement, reason=verdict.label.value))
192          return edits, rejected
```

| Lines | What they do |
|---|---|
| 172 | Start two empty lists. |
| 173–175 | Skip claims that are already supported. |
| 176 | Search with the claim's question. The failed claim is left out. |
| 177–178 | Ask the language model to answer from those passages. |
| 179 | Add its tokens and cost to the total. |
| 180–182 | Skip if nothing was found or the answer repeats the claim. |
| 184 | Treat the new statement as a claim. |
| 185 | Check it with the same labeler. |
| 186–189 | Supported: record the edit. |
| 190–191 | Not supported: record it as rejected, with the reason. |
| 192 | Return both lists. |

| Keyword or name | Meaning |
|---|---|
| `continue` | Go straight to the next claim |
| `finding.statement or ""` | Use empty text if the model returned nothing |
| `.strip()` | Remove spaces at both ends |
| `[verdict] = …` | Unpack a list that holds exactly one item |
| `.append` | Add an item to the end of a list |

|   |   |
|---|---|
| Inputs | The question, checked claims, `top_k` and the running usage total |
| Output | Accepted edits and rejected edits |
| How it runs | One language model call for each failed claim. The checks add no further calls when the NLI checker is used. |

**Expected output, from a real run**

```text
edit 1  before : Nikola Tesla was born in Germany.
        after  : Nikola Tesla was born in Smiljan, Austrian Empire (modern-day Croatia).
        evidence_id : Nikola_Tesla#4
edit 2  before : Nikola Tesla died in New York City in 1943.
        after  : Nikola Tesla died on 7 January 1943.
        evidence_id : Nikola_Tesla#3
rejected : none
```

### 9.6 apply_edits: change only what failed

A corrected answer should not rewrite sentences that were fine. This function rebuilds only the sentences that hold an edited claim.

**aegis/pipeline.py**

```python
 67  def apply_edits(answer: str, sentences: list[str], claims: list[CheckedClaim], edits: list[Edit]) -> str:
 68      """Rebuild only the sentences that hold an edited claim; copy the others through untouched."""
 69      if not edits:
 70          return answer
 71      replaced = {(e.sentence, e.before): e.after for e in edits}
 72      result = []
 73      for i, sentence in enumerate(sentences):
 74          if any(e.sentence == i for e in edits):
 75              parts = [replaced.get((i, c.text), c.text) for c in claims if c.sentence == i]
 76              sentence = " ".join(p if p.endswith((".", "!", "?")) else f"{p}." for p in dict.fromkeys(parts))
 77          result.append(sentence)
 78      return " ".join(result)
```

| Lines | What they do |
|---|---|
| 67–68 | Take the answer, its sentences, claims and edits. |
| 69–70 | No edits: return the original, character for character. |
| 71 | Build a lookup table from (sentence, old claim) to new statement. |
| 72–73 | Go through the sentences with their numbers. |
| 74 | Does this sentence hold an edited claim? |
| 75 | List its claims, using the new text where there is one. |
| 76 | Join them, drop duplicates and add missing full stops. |
| 77 | Add the sentence, changed or not. |
| 78 | Join everything with spaces. |

| Keyword or name | Meaning |
|---|---|
| `{key: value for …}` | A dictionary comprehension: builds a lookup table |
| `.get(key, default)` | Look up a key, or use the default if it is missing |
| `dict.fromkeys(parts)` | Removes duplicates and keeps the order |
| `.endswith((…))` | True if the text ends with any of these |

|   |   |
|---|---|
| Inputs | The answer, its sentences, the checked claims and the edits |
| Output | The final answer as text |
| How it runs | One pass over the sentences. No model is involved. |

**Expected output, from a real run**

```text
sentence 0  kept      Nikola Tesla was an inventor.
sentence 1  replaced  Nikola Tesla was born in Smiljan, Austrian Empire (modern-day Croatia).
sentence 2  replaced  Nikola Tesla died on 7 January 1943.
```

### 9.7 is_correct: grade an answer

All accuracy figures depend on this function. It uses plain text matching, so no model grades itself.

**evaluation/metrics.py**

```python
 24  def is_correct(answer: str, gold: list[str]) -> bool:
 25      """True when the answer contains any accepted gold answer as whole words."""
 26      padded = f" {normalise(answer)} "
 27      return any(normalise(g) and f" {normalise(g)} " in padded for g in gold)
```

| Lines | What they do |
|---|---|
| 24 | Take an answer and the list of accepted answers. |
| 25 | A description of what counts as right. |
| 26 | Normalise the answer and add a space at each end. |
| 27 | True if any accepted answer appears in it as whole words. |

| Keyword or name | Meaning |
|---|---|
| `gold` | The usual name for reference answers |
| `normalise` | Lower case, no accents or punctuation, no "a", "an" or "the", number words up to twelve as digits |
| `in` | Checks whether one text contains another |
| `any(…)` | True as soon as one accepted answer matches |

|   |   |
|---|---|
| Inputs | An answer and its accepted answers |
| Output | `True` or `False` |
| How it runs | The added spaces stop "19" from matching inside "1943". |

**Expected output, from a real run**

```text
is_correct("Nikola Tesla died on 7 January 1943.", ["1943"])   True
is_correct("Tesla died in 1942.", ["1943"])                    False
is_correct("There were twelve.", ["12"])                       True
```

### 9.8 The training loop

This loop is where the claim checker learns. Each turn shows it 16 examples and adjusts its weights slightly.

**training/train\_checker.py, inside main**

```python
 75      for step, batch in enumerate(plan, 1):
 76          inputs, labels = encode(batch)
 77          with torch.autocast("cpu", torch.bfloat16):  # about twice as fast on recent CPUs
 78              logits = model(**inputs).logits
 79          loss = torch.nn.functional.cross_entropy(logits.float(), labels)
 80          loss.backward()
 81          torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
 82          optimizer.step()
 83          schedule.step()
 84          optimizer.zero_grad()
```

| Lines | What they do |
|---|---|
| 75 | Take the batches one by one, counting from 1. |
| 76 | Turn texts and labels into numbers. |
| 77–78 | Run the model in 16-bit arithmetic, which is about twice as fast on recent processors. |
| 79 | Measure how wrong it was with cross-entropy. |
| 80 | Work out how each weight affected the loss. |
| 81 | Limit the size of the change, so that one odd batch cannot do much damage. |
| 82 | Change the weights. |
| 83 | Move the learning rate along its schedule. |
| 84 | Clear the old gradients before the next batch. |

| Keyword or name | Meaning |
|---|---|
| `torch.autocast` | Chooses faster, less precise arithmetic where it is safe |
| `**inputs` | Pass a dictionary as named arguments |
| `backward()` | Computes gradients: how the loss would change with each weight |
| `clip_grad_norm_` | Scales gradients down if their total size exceeds 1.0 |
| `optimizer` | AdamW, the rule that turns gradients into weight changes |

|   |   |
|---|---|
| Inputs | Batches of labelled text pairs |
| Output | A model whose weights have changed |
| How it runs | It ran 1,307 times, once per batch, at about 1.45 seconds each. |

**Expected output, from a real run**

```text
kept-back accuracy: {'contradiction': 0.281, 'entailment': 0.316, 'neutral': 0.759}
step 100/1307 loss 0.682
step 1300/1307 loss 0.271
kept-back accuracy: {'contradiction': 0.872, 'entailment': 0.862, 'neutral': 0.953}
```

## 10. Training Methodology

![Training workflow of the claim checker.](images/training.png)

_Figure 5. Training workflow of the claim checker._

### Where the examples come from

SQuAD 1.1 is a public set of questions about Wikipedia passages, with the answer marked in the text [2]. `training/build_pairs.py` turns each question into pairs of evidence and "question + statement".

| Label | How a pair is made | Training pairs |
|---|---|---:|
| Entailment | The sentence that holds the answer, with the right answer | 4,674 |
| Contradiction | The same evidence with a wrong answer of the same kind, such as another year or name | 4,725 |
| Neutral | Evidence that does not settle it, or a true sentence that does not answer the question | 11,501 |

The last kind is the important one. The first version of the project broke 5 of 37 right answers, each time by replacing them with something true but beside the point _(reported)_. These examples teach the checker to notice that.

### Splits

| Set | Size | Use |
|---|---|---|
| Training pairs | 20,900 pairs from 406 articles | Change the weights |
| Kept-back pairs | 1,100 pairs from the same 406 articles | Measure the checker alone |
| dev | 59 questions, 12 articles | Try ideas |
| heldout | 176 questions, 36 articles | Tested version 1, then used for tuning |
| test | 176 questions, 36 articles | Final results in this report |

_The 36 test articles were set aside by a fixed random seed and never used for training or tuning._

### Configuration

| Setting | Value | Setting | Value |
|---|---|---|---|
| Base model | nli-deberta-v3-small | Batch size | 16 |
| Passes over the data | 1 | Longest input | 160 tokens |
| Optimizer | AdamW, weight decay 0.01 | Learning rate | 3e-5 |
| Schedule | 10% warm-up, then linear decrease | Gradient limit | 1.0 |
| Word embeddings | Frozen | Hardware | CPU, about half an hour |

### How the checker did on its own

![Accuracy per label before and after training.](images/checker.png)

_Figure 6. Accuracy per label before and after training._

Accuracy rose for all three labels _(measured)_. It matches the training log. The kept-back pairs come from the same articles as the training pairs and were made by the same rules, so this chart flatters the checker. The 176-question test is the stronger evidence.

### Reproducing it

```text
python -m training.build_pairs train-v1.1.json pairs.jsonl
python -m training.train_checker pairs.jsonl models/checker --limit 22000
```

- Seeds are fixed: 13 for the question splits, 7 for the pairs, 0 for training order and PyTorch.
- The SQuAD file must be downloaded, and the first command rebuilds the pairs.
- Most packages have no fixed version, so a later install may give slightly different numbers. Training itself was not repeated for this report.

## 11. Experimental Results

### What was tested

The test has 176 questions from 36 Wikipedia articles, searched together with 48 others: 3,503 passages in all. The language model was the 4-bit Qwen2.5-1.5B-Instruct on a 4-core processor without a GPU. An answer counts as right if it contains an accepted reference answer as whole words.

| System | What it does |
|---|---|
| Original model | Answers from memory and is not checked |
| Published checker | The original answer, checked and corrected with the ready-made NLI model |
| Trained checker | The same, adding the checker trained in this project |
| RAG | The model reads the four closest passages, then answers [6]. Not checked |
| Retrieval plus verification | The RAG answer is then checked and corrected, with either checker |

### Accuracy

![Accuracy on the 176 test questions.](images/accuracy.png)

_Figure 7. Accuracy on the 176 test questions._

| System | Right | Accuracy | 95% interval | Change | McNemar p |
|---|---:|---:|---:|---:|---:|
| Original model | 22 | 12.5% | 8.4 to 18.2% |  |  |
| + published checker | 95 | 54.0% | 46.6 to 61.2% | +41.5 points | &lt; 0.001 |
| + trained checker | 101 | 57.4% | 50.0 to 64.5% | +44.9 points | &lt; 0.001 |
| RAG | 141 | 80.1% | 73.6 to 85.3% |  |  |
| RAG + published checker | 145 | 82.4% | 76.1 to 87.3% | +2.3 points | 0.125 |
| RAG + trained checker | 144 | 81.8% | 75.5 to 86.8% | +1.7 points | 0.25 |

_All scores (measured). Each change is measured against the unchecked answers above it._

- **Trained against published checker:** the trained one was right on 15 questions that the published one missed, and wrong on 9 that it got. A gap this small could be chance (p = 0.31).
- **RAG against memory plus trained checker:** RAG alone was right on 44 questions, checking alone on 4. This gap is very unlikely to be chance (p &lt; 0.001).

```text
p = 2 × [C(n,0) + C(n,1) + … + C(n,k)] / 2ⁿ
```

The exact McNemar test looks only at answers that changed between right and wrong. n is the number of changes and k the smaller side. With 3 fixed and 0 broken, p = 2 × 1/8 = 0.25: like asking how surprising three heads or three tails in a row would be.

### False corrections

![False corrections, measured in two ways.](images/false-corrections.png)

_Figure 8. False corrections, measured in two ways._

```text
False correction rate = right answers made wrong / answers that were right before
```

With the trained checker on answers from memory: 1 / 22 = 4.5%.

The one broken answer was about who awards the Legion of Honour. "French government" became "NASA" _(measured)_. Because only 22 answers were right to begin with, the true rate could plausibly lie between 0.8% and 21.8%. For RAG answers, 0 of 141 were broken, and the true rate is probably below 2.7%.

| Measure | Published | Trained | RAG + published | RAG + trained |
|---|---:|---:|---:|---:|
| Wrong answers fixed | 73 of 154 | 80 of 154 | 4 of 35 | 3 of 35 |
| Right answers broken | 0 of 22 | 1 of 22 | 0 of 141 | 0 of 141 |
| Changed answers that ended up right | 77 of 93 | 84 of 93 | 10 of 12 | 11 of 13 |
| Wrong answers flagged | 71.4% | 85.1% |  |  |
| Right answers flagged | 22.7% | 22.7% | 11.3% | 15.6% |

_Fixes and mistakes (measured). Flag rates for wrong RAG answers were left out because they cover only 35 answers._

### Latency

![Time per question, answering and checking together.](images/latency.png)

_Figure 9. Time per question, answering and checking together._

![Average time spent in each checking step.](images/stages.png)

_Figure 10. Average time spent in each checking step._

Extraction and correction take most of the time, because both call the language model. The hosted app has two processor cores and is slower: one live check with two corrections took 22.8 seconds _(reported)_.

### API cost

| System | API cost | Tokens per question |
|---|---|---|
| Original model | $0 _(measured)_ | 100 |
| Checking with the trained checker | $0 _(measured)_ | 1,003 more |
| The same check with a paid model | Roughly 1 US cent _(estimate)_ | Not measured |

_Local models have no API charge. Electricity and hosting were not counted._

The estimate uses the Tesla example's 1,411 input and 142 output tokens and the prices in `aegis/llm.py` for the default Claude model: $4 and $20 per million tokens. A model that also reasons before answering would use more tokens.

### Measured, reported or assumed?

| Statement | Status | Source |
|---|---|---|
| Accuracy, fixes, broken answers, flags, latency and tokens | _(measured)_ | Recalculated from every saved answer in `results/`. All 9 runs match their saved scores. The models were not run again |
| 95% intervals for each system | _(measured)_ | Wilson intervals calculated for this report |
| Checker accuracy before and after training | _(measured)_ | Stored weights run again on the 1,100 kept-back pairs |
| The compressed checker agrees on 516 of 517 | _(reported)_ | Comparison log from the build. The test runs used the full-size weights |
| Earlier version: 21.0% to 60.2% | _(reported)_ | Saved run on questions later used for tuning, so no longer a fair test |
| Live check in 22.8 seconds | _(reported)_ | One screenshot of the live app |
| Paid model cost and quality | _(estimate)_ | The Claude provider has never been evaluated |

## 12. Strengths and Limitations

### What worked

- Checking claims one at a time makes every decision visible, with its evidence.
- Most corrections were good: 84 of 93 changed answers ended up right with the trained checker _(measured)_.
- Hiding the failed claim and re-checking each correction kept most bad replacements out.
- Training on "true but beside the point" examples taught the checker to consider the question.
- Everything runs on a processor with free models.

### What failed

After checking with the trained checker, 75 of the 176 answers were still wrong _(measured)_:

| Why the answer stayed wrong | Answers |
|---|---:|
| It was flagged, but no acceptable correction was found | 43 |
| Every claim was wrongly labelled supported | 23 |
| It was changed to another wrong answer | 9 |

- **False corrections** happen when a passage mentions the right subject and the checker mistakes it for an answer.
- **True details can be lost** when a passage does not back them clearly, as in the Tesla example.
- **Confidence can mislead.** A "supported" label comes from a small model that makes mistakes.

### Why RAG may beat checking afterwards

The measurements show that RAG won. These reasons are an interpretation _(estimate)_:

- With RAG, the model sees the evidence before it commits to an answer. Checking has to repair a wrong answer afterwards.
- Checking is a chain. Extraction, search, labeling, lookup and re-checking must all succeed.
- A wrong claim is part of the search text and can pull the search towards the wrong passages.
- The test suits RAG: every question has its answer in the documents, and the right passage was among the four retrieved for 92.0% of questions _(measured)_.

Checking still has a use when the answer already exists, when the reader needs evidence for each claim, or as a second look at a RAG answer.

### Weaknesses of the evaluation

- **One small model.** A stronger model would know more and leave less to fix.
- **One kind of question.** Short facts from Wikipedia. Long answers and opinions were not tested.
- **Every question can be answered from the documents.** Real use will include questions that cannot.
- **Text matching is imperfect.** It can credit a lucky mention. One was found: the half-life of uranium, given as the age of the Earth. It can also miss a right answer in other words.
- **Checked answers are longer** (13.3 words against 10.6), which gives matching slightly more chances.
- **The test set has now been seen.** Another round of changes needs new questions.

### Statistical uncertainty

With 176 questions, one answer is worth 0.57 points, and an accuracy near 57% is known only to within about 7 points. The large gains are clear. The differences between the two checkers, and the small gains on top of RAG, are not.

## 13. Case Study: Why Wikipedia Was Left Out

The live app covers 48 articles, so it cannot check most everyday questions. An obvious idea is to connect all of Wikipedia. It was built and tried, and the result was not good enough to publish.

### What was tried

Wikipedia's online service limits requests from shared servers, so the trial searched a stored copy of Simple English Wikipedia: 241,787 articles in 466,920 passages. It used the same small language model and claim checker as the app. The test was 60 real search questions from the Natural Questions dataset.

![The Wikipedia trial. The counts overlap and do not add up to 60.](images/wikipedia.png)

_Figure 11. The Wikipedia trial. The counts overlap and do not add up to 60._

- **Few answers improved.** Right answers went from 4 to 6 of 60, and one right answer was broken _(measured)_.
- **Its approval could not be trusted.** It showed 28 answers as confirmed or corrected, and only 4 of those were right _(measured)_.
- **Reading first did not help either.** RAG with the same copy also got 6 right _(measured)_.

One example: asked about the 2018 Super Bowl half-time show, it approved "Coldplay performed the halftime show for Super Bowl 50." That is a true sentence about 2016, not an answer to the question.

### Would all of Wikipedia fix it?

Not by itself. A right answer needs two things:

1. **Find the right passage.** The accepted answer appeared in the fetched passages for only 20 of 60 questions _(measured)_. In the other 40, no answer was right, yet 17 were still shown as confirmed or corrected. A fuller Wikipedia and better search could help here.
2. **Understand that passage.** Even in the 20 questions where the answer was fetched, only 6 ended up right _(measured)_. More articles do not make the model or the checker better at reading.

> **A library and a student**<br>
> Giving the app all of Wikipedia is like giving a student a whole library. The student still has to find the right book, and can still misread the page.

The full English edition also has millions of articles, far more than the free server could hold in memory with the present design. Searching online for each question would avoid storing it, but not the reading problem.

### What might work

Better search over a fuller Wikipedia, together with a stronger language model and checker, is the most promising next trial _(estimate)_. It has not been tested. Replacing only the checker with a larger ready-made one was tried and did not solve it: on 58 of the questions, 4 to 7 were right after checking, depending on the settings _(measured)_.

> **The decision**<br>
> A verification tool that approves wrong answers is worse than one that says "not confirmed". The published app therefore keeps the 48 articles that its results were measured on.

**Limits of this trial.** It is small, the grading is strict, and some questions depend on the date they were asked. At least one answer marked wrong was reasonable in other words. The trial code and answers are not in the public repository.

## 14. Testing and Deployment

### Automated tests

The 74 tests run without a model, key or network connection. Stand-ins play the parts of the language model and embeddings, so the tests check the program's logic, not the quality of the models. That is the evaluation's job.

| Area | Examples of what is tested |
|---|---|
| Pipeline | Only the flagged sentence changes. The correction step never sees the wrong claim. A failed correction is dropped |
| Labeling | Support needs both checkers. Windows carry the article title |
| Evaluation | Splits share no articles. Scoring and statistics give known values |
| API and dashboard | Busy server, missing answer, text from visitors is escaped |
| History | Visitors get only their own checks. A database failure does not stop an answer |
| Weights and training | Stored differences survive a round trip. Pairs get the right labels |

### Local setup

**Python 3.11 or later**

```text
git clone https://github.com/Mridul-0052/aegis-lite
cd aegis-lite
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
pytest                             # run the tests
streamlit run app.py               # open the dashboard
```

The first start downloads about 2 GB of models.

### Using the API

**Start the service, then send a check**

```text
uvicorn api:app

curl -X POST http://localhost:8000/verify \
  -H "Content-Type: application/json" \
  -d '{"question": "Who was Nikola Tesla?", "answer": "Nikola Tesla was born in Germany."}'
```

| Response | Meaning |
|---|---|
| 200 | The result: both answers, claims, edits, rejected edits, usage and seconds |
| 422 | The request is not valid, for example an empty question |
| 502 | The language model failed |
| 503 | Other checks are running and the wait was too long |

Leave out `answer` and the model answers first. FastAPI also serves interactive documentation at `/docs`.

### Deployment on Streamlit Community Cloud

1. Connect the GitHub repository and choose `app.py` as the main file.
2. Choose Python 3.12. An early deployment on Python 3.14 installed a test release of the Supabase package and failed. The version is now limited in `requirements.txt`.
3. Put the settings in the app's private Secrets, not in the repository.
4. Deploy. The first start downloads the models and embeds the documents. Later pushes to GitHub update the app automatically.

### Optional Supabase history

1. Create a Supabase project and run the two files in `supabase/migrations/` in order.
2. Set `SUPABASE_URL` and `SUPABASE_SECRET_KEY` in `.env` or in Secrets.
3. Restart. Checks are saved, and the dashboard shows visitors their own. Without a database, checks are kept only until the page is closed.

### Security considerations

| Topic | What the project does | What is still open |
|---|---|---|
| Secret key | Kept in Secrets or `.env`, which Git ignores | The key can bypass row level security, so a leak would expose the table |
| Database access | Row level security with no policies. Browsers' keys can neither read nor write | The server must filter by visitor correctly. A test covers this |
| Privacy | A random visitor number, no account. Saving can be turned off in Settings | Questions and answers are stored as plain text and have no automatic deletion |
| Text from visitors and models | Escaped before display |  |
| Instructions hidden in documents | Prompts tell the model to treat passages as data | This lowers the risk but does not remove it |
| Overload | One check at a time, length limits | The API has no login or request limit. Add both before making it public |
| Paid models | Visitors can use only the providers that the owner enables | Every visitor's Claude check is charged to the owner |

## 15. Future Improvements

Ranked by expected impact, then effort. The ratings are judgements _(estimate)_.

| Rank | Improvement | Impact | Effort | Reason |
|---:|---|---|---|---|
| 1 | Offer RAG with checking in the dashboard | High | Low | It was the most accurate setup measured, and the code exists |
| 2 | Evaluate a stronger language model | High | Low | The Claude provider is written. It needs a key and a budget |
| 3 | Build a larger test, with questions the documents cannot answer | High | Medium | Gives narrower intervals and shows false approvals |
| 4 | Try fuller Wikipedia search with a stronger model and checker | High | High | Would cover everyday questions (section 13) |
| 5 | Add a login and request limits to the API | Medium | Low | Needed before the API is public |
| 6 | Fix package versions, save training logs, run tests on every push | Medium | Low | Makes results easier to repeat |
| 7 | Calibrate the confidence scores | Medium | Medium | So that 0.9 means about 90% right |
| 8 | Let users upload documents | Medium | Medium | The library already reads folders of text files |
| 9 | Use an approximate FAISS index | Low | Low | Only useful with far more passages |

## 16. Interview Preparation

Twenty-five questions an interviewer could ask, with short answers based on this repository. Practise explaining them in your own words.

**1. What does AEGIS Lite do, in one minute?**

It checks an AI answer against documents, one factual claim at a time. Each claim is labelled supported, contradicted or insufficient evidence. Only failed claims are rewritten, and each rewrite must pass the same check. On 176 test questions it raised a small model's accuracy from 12.5% to 57.4%, but simple RAG reached 80.1%.

**2. Why split an answer into claims?**

One answer can mix right and wrong facts. Checking claims separately finds the exact part that fails, gives each part its own evidence and leaves the rest alone.

**3. How are claims extracted?**

The language model gets numbered sentences and returns JSON. Each claim has its text, the question it answers and its sentence number. Claims with an invalid sentence number are ignored.

**4. Why does each claim carry a question?**

The correction step can search and ask using that question without seeing the wrong claim. The trained checker also uses it to judge whether a statement answers the question.

**5. What is the difference between "contradicted" and "insufficient evidence"?**

Contradicted means a passage says something that conflicts with the claim. Insufficient evidence means the passages settle nothing. The claim may still be true.

**6. How does retrieval work?**

all-MiniLM-L6-v2 turns the question plus claim into 384 numbers. FAISS compares them with every passage vector and returns the four closest.

**7. Why use IndexFlatIP and not an approximate index?**

There are only 2,067 passages in the app, and retrieval takes about 0.01 seconds per question. Exact search is fast enough and never misses a closest vector. Because vectors have length 1, inner product equals cosine similarity.

**8. What is NLI, and why does it fit this task?**

Natural language inference decides whether one text entails, contradicts or is neutral towards another. Those three outcomes match supported, contradicted and insufficient evidence.

**9. Why not ask the language model to label the claims?**

The code supports it, through `LLMLabeler`. The evaluated setup uses NLI models because they need no language model call and do not generate text that must be parsed.

**10. Why split passages into sentences and pairs?**

NLI models are trained on short evidence. On the development questions they missed a third of the true statements when given whole passages, according to a note in the code.

**11. Why can only the closest passage contradict a claim?**

Unrelated text often gets a high contradiction score. Limiting contradiction to the closest passage lowers false alarms. The price is that a real contradiction in passage two is missed.

**12. Why multiply two checkers' scores?**

They catch different mistakes. The published one judges truth and the trained one judges whether the question is answered. A product is high only when both agree. It is a simple rule, not a calibrated probability.

**13. How was the training data made?**

From SQuAD. The right answer with its sentence gives entailment. A wrong answer of the same kind gives contradiction. Unrelated evidence, or a true but off-topic sentence, gives neutral. There were 20,900 training pairs.

**14. Why freeze the word embeddings?**

They are 98.4 of 141.9 million parameters. Freezing them makes training several times faster on a processor, lets both checkers share them in memory and keeps the stored differences small.

**15. How do 87 MB of weights become 22 MB?**

Only differences from the published model are stored. In each matrix row they are rounded to 15 levels, which takes 4 bits, and two numbers are packed in a byte. 516 of 517 labels stayed the same.

**16. How did you prevent data leakage?**

The 36 test articles were chosen by a fixed seed before training and left out of the pairs. A test confirms that the question splits share no articles. The published models may have seen Wikipedia text in their own training, which I cannot rule out.

**17. Did training help?**

On its own test, clearly: contradictions recognised rose from 28.1% to 87.2%. In the full system, wrong changes fell from 16 to 9 of 93. Overall accuracy rose 3.4 points, which could be chance (p = 0.31).

**18. Why does RAG beat checking afterwards?**

RAG lets the model read the evidence before answering. Checking must succeed at five steps to repair a mistake. RAG scored 80.1% against 57.4%, and was faster. I report that openly because it is the most useful finding.

**19. Then why build the checker?**

It shows evidence claim by claim, can check text from any source and rarely broke a right answer. The project was also a test of whether checking helps. The answer: yes for answers from memory, little on top of RAG.

**20. What is a false correction, and how often does it happen?**

A right answer made wrong. It happened to 1 of 22 right answers with the trained checker, and 0 of 141 when starting from RAG. With only 22 cases the first rate is very uncertain: 0.8% to 21.8%.

**21. Why use McNemar's test?**

Both systems answered the same questions, so the results are paired. McNemar's test looks only at questions where the two disagree, which is where the information is.

**22. What are the weaknesses of text matching as a metric?**

It can credit a lucky mention or miss a right answer in other words. Its advantages are that it is simple, repeatable and does not let one model grade another. Reading all 93 changed answers found one clear lucky mention.

**23. What happens when two people use the app at once?**

A lock runs one check at a time, and others wait up to 120 seconds. That suits a small free server. To serve more people I would add a job queue and more model processes.

**24. How is the database secured?**

Row level security is on without any policies, so public keys have no access. Only the server's secret key can read or insert. Each query is filtered by a random visitor number.

**25. Why not connect all of Wikipedia?**

I tried a copy of Simple English Wikipedia. Of 28 answers shown as confirmed or corrected, only 4 were right. The answer was in the fetched passages for just 20 of 60 questions, and the small models often misread the rest. A tool that approves wrong answers is worse than one that says "not confirmed", so I left it out.

## 17. Conclusion

**Contribution.** AEGIS Lite is a complete, working system that checks AI answers against evidence and changes only what fails. It includes a trained claim checker, a way to store that training in 22 MB, a live app and an evaluation whose answers can all be inspected. The idea of checking generated text against evidence is not new: related work includes RARR [3], Chain-of-Verification [4] and FActScore [5]. The contribution is a small version that runs without a GPU and is measured openly.

**Results.** Checking raised a small model from 12.5% to 57.4% on 176 questions. Reading the documents first gave 80.1%, and checking on top of that added little.

### Lessons learned

- **Compare with the simple method.** Without the RAG baseline, a gain of 44.9 points would have looked like the whole story.
- **A true statement can still be a wrong correction.** That failure in version 1 shaped the training data.
- **Do not show a model its own mistake** when asking for the right answer.
- **Set test data aside early.** Once a set has guided a choice, it is no longer a test.
- **More data is not more understanding.** The Wikipedia trial failed at both finding and reading.
- **Saying "not confirmed" is a feature.**

### References

1. Huang et al. (2023). [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798).
2. Rajpurkar et al. (2016). [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250). Data licensed CC BY-SA 4.0.
3. Gao et al. (2022). [RARR: Researching and Revising What Language Models Say, Using Language Models](https://arxiv.org/abs/2210.08726).
4. Dhuliawala et al. (2023). [Chain-of-Verification Reduces Hallucination in Large Language Models](https://arxiv.org/abs/2309.11495).
5. Min et al. (2023). [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251).
6. Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).

Source code: [github.com/Mridul-0052/aegis-lite](https://github.com/Mridul-0052/aegis-lite). Live app: [aegis-lite-mridul.streamlit.app](https://aegis-lite-mridul.streamlit.app).
