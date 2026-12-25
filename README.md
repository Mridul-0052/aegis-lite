# AEGIS Lite

Checks an AI answer against documents, one factual claim at a time, and corrects only the claims that fail. An evaluation on held-out questions measures whether that makes the answers better.

![The demo page correcting a wrong answer](docs/demo.png)

## How it works

1. **Answer.** A language model answers the question from memory (or you supply an answer).
2. **Extract.** The answer is split into single factual claims, each tied to the sentence it came from.
3. **Retrieve.** Sentence Transformers and FAISS find the closest passages for each claim.
4. **Label.** Each claim is `supported`, `contradicted` or `insufficient_evidence`.
5. **Correct.** For each flagged claim, the model looks up what the documents say. It is not shown the wrong claim, because on the practice questions it then repeated the mistake. The new statement must pass the same check as step 4, or it is dropped.

Sentences without a corrected claim are copied through unchanged.

## Results

Held-out test: 176 questions, using Qwen2.5-1.5B-Instruct, a small open model, on a 4-core CPU.

| | Before checking | After checking | Wrong answers fixed | Right answers broken |
|---|---|---|---|---|
| Model answers from memory | 21.0% | 60.2% | 74 of 139 | 5 of 37 (13.5%) |
| Model answers with the documents in front of it | 79.5% | 81.8% | 4 of 36 | 0 of 140 |

- **Verification clearly improves answers given from memory:** +39.2 points (95% interval +31.2 to +47.2).
- **Giving the model the documents first is better than checking afterwards:** 79.5% against 60.2%, and about four times faster (median 4 seconds, against 3 to answer plus 16 to check).
- **Checking on top of that adds little.** The gain of 2.3 points is four answers, too few to be sure of (McNemar p = 0.125). It took a median of 9 more seconds and broke no right answers.
- API cost was $0 because the model ran locally. Checking an answer given from memory used about 990 tokens on average.

Full reports: [`results/heldout`](results/heldout/report.md) and [`results/heldout-grounded`](results/heldout-grounded/report.md).

## Set up

Python 3.11 or later. Run these inside the project folder.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Settings are read from `.env`. As copied, it uses a free open model on your own machine (3 GB download), with the settings behind the results above. To use Claude instead, set `AEGIS_PROVIDER=anthropic`, then run `ant auth login` or set `ANTHROPIC_API_KEY` ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)).

## Keep a history in Supabase (optional)

Every check made in the demo page or the API can be saved to a Supabase database. The demo page then lists the 20 most recent under **History**.

1. Create a project at [supabase.com](https://supabase.com/dashboard).
2. Open its **SQL Editor**, paste in [`supabase/migrations/20261225142000_create_checks.sql`](supabase/migrations/20261225142000_create_checks.sql) and run it.
3. In `.env`, set `SUPABASE_URL` to the project's address, and `SUPABASE_SECRET_KEY` to the secret key (`sb_secret_...`) from **Settings > API Keys**.

The secret key gives full access to the database. It belongs only in `.env`, which git ignores. The table has row level security on and no policies, so the publishable key cannot read or write it. Anyone who can open the demo page can see its history, so add a sign-in before sharing the page.

If Supabase cannot be reached, checks still work but are not saved.

## Run

```bash
streamlit run app.py            # demo page
uvicorn api:app                 # API, with docs at http://localhost:8000/docs
pytest                          # tests, no model or key needed
```

```bash
curl localhost:8000/verify -H 'content-type: application/json' \
  -d '{"question": "What was the name of Bohemond'"'"'s nephew?", "answer": "Hannibal"}'
```

The first start embeds the documents, which takes a minute or two. Later starts reuse the saved vectors.

The API has no sign-in or rate limit. Add both before putting it on the internet.

## Use your own documents

Point `AEGIS_CORPUS` at a folder of `.txt` and `.md` files, or at a `.jsonl` file with `id`, `title` and `text` on each line.

## Settings

Set these in `.env` or as environment variables. Defaults are in `aegis/config.py`.

| Variable | Meaning |
|---|---|
| `AEGIS_PROVIDER` | `anthropic` or `local` |
| `AEGIS_MODEL`, `AEGIS_LOCAL_MODEL` | Model name for each provider |
| `AEGIS_EFFORT` | Claude effort level |
| `AEGIS_LABELER` | `llm` asks the language model for labels. `nli` uses a small inference model: free, and no extra model call |
| `AEGIS_SUPPORT_THRESHOLD`, `AEGIS_CONTRADICT_THRESHOLD` | Confidence the `nli` labeler needs |
| `AEGIS_TOP_K` | Passages retrieved per claim |

## Repeat the evaluation

```bash
python -m evaluation.run --split heldout --name my-run
python -m evaluation.run --split heldout --name my-run-grounded --check grounded --answers-from my-run
```

Each run writes `report.md`, `metrics.json` and one row per question to `results/<name>/`. An interrupted run continues where it stopped.

With Claude, the evaluation makes paid API calls. Try `--limit 10` first and read the cost per answer in the report.

### How it is measured

- **Data.** 2,067 Wikipedia passages from the SQuAD 1.1 development set, with 59 questions from 12 articles for tuning and 176 questions from the other 36 articles held out. Questions that only make sense next to their paragraph, or whose reference answer is longer than four words, are filtered out by rule. All 48 articles are in the search index.
- **Accuracy.** An answer is right if it contains an accepted reference answer as whole words. No model does the grading.
- **False correction rate.** Of the answers that were right before verification, the share that became wrong.
- **Cost.** API charges only, from the token counts and the prices in `aegis/llm.py`.
- **Latency.** Wall-clock seconds, one question at a time.

### Limits

- One small model was tested. A stronger one knows more answers already, so expect a smaller gain. The Claude provider is written, and its requests were checked against a stand-in server, but it has not been evaluated.
- The main weakness is a correction that is true but beside the point. The check asks whether the documents support a statement, not whether it answers the question. All five broken answers were replaced this way.
- Matching on reference answers can credit a lucky mention. Reading the 74 fixed answers found one clear case (Duisburg named without answering the question). It can also miss a right answer that is worded differently.
- Checked answers are longer (14.7 words on average, against 9.7), which gives matching slightly more chances.
- Every question has its answer somewhere in the documents. Real use will include questions that do not.
- The false correction rate for answers from memory rests on only 37 right answers.

## Layout

```
aegis/        pipeline, retrieval, labeling, model providers
evaluation/   data preparation, runner, scoring
data/         documents and question splits
supabase/     database table for the history
results/      saved runs
api.py        FastAPI service
app.py        Streamlit page
```

## Data licence

`data/` is derived from [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., 2016), which is licensed CC BY-SA 4.0. Its passages come from Wikipedia.
