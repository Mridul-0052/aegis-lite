# AEGIS Lite

Checks an AI answer against documents, one factual claim at a time, and corrects only the claims that fail. An evaluation on held-out questions measures whether that makes the answers better.

**[Try the live app](https://aegis-lite-mridul.streamlit.app)**. It sleeps when nobody has used it for a while, so the first check can take a few minutes.

![The dashboard correcting two claims in an answer about Nikola Tesla](docs/demo.png)

The dashboard shows the original and corrected answers side by side, a status for every claim with the passages behind it, a history of your checks, and the test results below.

**Project report:** [read it here](docs/report/PROJECT_REPORT.md), download the [PDF](docs/report/AEGIS-Lite-Project-Report.pdf), or start with the [one-page summary](docs/report/AEGIS-Lite-Executive-Summary.pdf).

## How it works

1. **Answer.** A language model answers the question from memory (or you supply an answer).
2. **Extract.** The answer is split into single factual claims, each tied to the sentence it came from.
3. **Retrieve.** Sentence Transformers and FAISS find the closest passages for each claim.
4. **Label.** Each claim is `supported`, `contradicted` or `insufficient_evidence`.
5. **Correct.** For each flagged claim, the model looks up what the documents say. It is not shown the wrong claim, because on the practice questions it then repeated the mistake. The new statement must pass the same check as step 4, or it is dropped.

Sentences without a corrected claim are copied through unchanged.

## Results

176 test questions, from 36 articles that were not used for training or tuning. The model is Qwen2.5-1.5B-Instruct, a small open model compressed to 4 bits, on a 4-core CPU. "Published checker" is a ready-made claim checker. "Trained checker" adds the one fine-tuned for this project.

**Answers from memory** (12.5% right before checking)

| | Right after checking | Wrong answers fixed | Right answers broken | Changed answers that ended up right |
|---|---|---|---|---|
| Published checker | 54.0% | 73 of 154 | 0 of 22 | 77 of 93 (82.8%) |
| Trained checker | **57.4%** | 80 of 154 | 1 of 22 | 84 of 93 (**90.3%**) |

**Answers given with the documents in front of the model** (80.1% right before checking)

| | Right after checking | Wrong answers fixed | Right answers broken |
|---|---|---|---|
| Published checker | 82.4% | 4 of 35 | 0 of 141 |
| Trained checker | 81.8% | 3 of 35 | 0 of 141 |

- **Checking clearly improves answers given from memory:** +44.9 points with the trained checker (95% interval +37.5 to +52.3).
- **Training cut bad corrections from 16 to 9** and flagged more wrong answers (85%, up from 71%). The gain in accuracy, 3.4 points, is too small to be sure of on 176 questions (p = 0.31).
- **Giving the model the documents first is still better than checking afterwards:** 80.1% against 57.4%, and faster (median 4 seconds, against 1 to answer plus 8 to check).
- **Checking on top of that adds little.** The gain is three or four answers, also too few to be sure of.
- API cost was $0 because the model ran locally.

Full reports: [`test-trained`](results/test-trained/report.md), [`test-published`](results/test-published/report.md), [`test-grounded-trained`](results/test-grounded-trained/report.md), [`test-grounded-published`](results/test-grounded-published/report.md).

### Earlier version

The first version used the published checker with the uncompressed model, on a different set of 176 questions. It went from 21.0% to 60.2% right and broke 5 of 37 right answers, all by replacing them with something true but beside the point ([report](results/heldout/report.md)). That is why the checker was trained. Those questions were then used for tuning, so they no longer count as a test.

### How the checker was trained

[`training/`](training) turns SQuAD questions into pairs of evidence and "question + statement", with three labels: the evidence backs the answer, contradicts it, or does not settle it. The last group includes true statements that do not answer the question. Fine-tuning used 20,900 pairs from 406 articles and took about half an hour on a CPU. On 1,100 pairs kept back, accuracy per label rose from 28%, 32% and 76% to 87%, 86% and 95% (contradicts, backs, does not settle).

The trained weights are stored as 4-bit differences from the published model, 22 MB instead of 87 MB. The test results above used the full-size weights. On all 517 claims and corrections from those runs, the small version gave the same label in 516.

The published checker judges truth and the trained one judges whether the question is answered. A label needs both, which worked better on earlier claims than either alone.

## Set up

Python 3.11 or later. Run these inside the project folder.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Settings are read from `.env`. As copied, it uses a free open model on your own machine (about 2 GB of downloads), with the settings behind the results above. To use Claude instead, set `AEGIS_PROVIDER=anthropic`, then run `ant auth login` or set `ANTHROPIC_API_KEY` ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)).

## Keep a history in Supabase (optional)

Every check made in the demo page or the API can be saved to a Supabase database. The page lists a visitor's own checks under **Verification History**. Without a database, it keeps them until the page is closed.

1. Create a project at [supabase.com](https://supabase.com/dashboard).
2. Open its **SQL Editor** and run the files in [`supabase/migrations`](supabase/migrations) in order of their names.
3. In `.env`, set `SUPABASE_URL` to the project's address, and `SUPABASE_SECRET_KEY` to the secret key (`sb_secret_...`) from **Settings > API Keys**.

The secret key gives full access to the database. It belongs only in `.env`, which git ignores. The table has row level security on and no policies, so the publishable key cannot read or write it. The demo page shows visitors only the checks from their own visit. You can see all of them in the Supabase dashboard.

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

The sidebar can switch between models. By default only `AEGIS_PROVIDER` is enabled. To offer more, list them in `AEGIS_PROVIDERS`, for example `openvino,anthropic`. Checks with Claude are charged to your API key, whoever makes them.

The first start embeds the documents, which takes a minute or two. Later starts reuse the saved vectors.

The page and the API run one check at a time and limit how long a question and an answer may be. The API has no sign-in or rate limit. Add both before putting it on the internet.

## Put it online

The demo page can run free on [Streamlit Community Cloud](https://share.streamlit.io).

1. Sign in with the GitHub account that holds this repository, and choose **Create app**.
2. Pick the repository, the branch `main` and the file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and paste this into **Secrets**. Leave out the last two lines to run without a history.

   ```toml
   AEGIS_PROVIDER = "openvino"
   AEGIS_LABELER = "nli"
   SUPABASE_URL = "https://your-project.supabase.co"
   SUPABASE_SECRET_KEY = "sb_secret_..."
   ```

4. Deploy. The first start downloads the models and embeds the documents, which takes several minutes.

## Use your own documents

Point `AEGIS_CORPUS` at a folder of `.txt` and `.md` files, or at a `.jsonl` file with `id`, `title` and `text` on each line.

## Settings

Set these in `.env` or as environment variables. Defaults are in `aegis/config.py`.

| Variable | Meaning |
|---|---|
| `AEGIS_PROVIDER` | `openvino`, `local` or `anthropic` |
| `AEGIS_MODEL`, `AEGIS_LOCAL_MODEL`, `AEGIS_OPENVINO_MODEL` | Model name for each provider |
| `AEGIS_EFFORT` | Claude effort level |
| `AEGIS_LABELER` | `llm` asks the language model for labels. `nli` uses a small inference model: free, and no extra model call |
| `AEGIS_CHECKER_WEIGHTS` | Folder with the trained changes for the `nli` labeler. Set it to nothing to use the published model alone, with both thresholds at 0.9 |
| `AEGIS_SUPPORT_THRESHOLD`, `AEGIS_CONTRADICT_THRESHOLD` | Confidence the `nli` labeler needs |
| `AEGIS_TOP_K` | Passages retrieved per claim |

## Repeat the evaluation

```bash
python -m evaluation.run --split test --name my-run
python -m evaluation.run --split test --name my-run-grounded --check grounded --answers-from my-run
```

To train the checker again, download the [SQuAD 1.1 training file](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json), then:

```bash
python -m training.build_pairs train-v1.1.json pairs.jsonl
python -m training.train_checker pairs.jsonl models/checker --limit 22000
```

Each run writes `report.md`, `metrics.json` and one row per question to `results/<name>/`. An interrupted run continues where it stopped.

With Claude, the evaluation makes paid API calls. Try `--limit 10` first and read the cost per answer in the report.

### How it is measured

- **Data.** Wikipedia passages and questions from SQuAD 1.1. The test questions come from 36 training-file articles that were set aside before training. They are searched together with the 48 development-file articles, 3,503 passages in all. Questions that only make sense next to their paragraph, or whose reference answer is longer than four words, are filtered out by rule.
- **Accuracy.** An answer is right if it contains an accepted reference answer as whole words. No model does the grading.
- **False correction rate.** Of the answers that were right before verification, the share that became wrong.
- **Cost.** API charges only, from the token counts and the prices in `aegis/llm.py`.
- **Latency.** Wall-clock seconds, one question at a time.

### Limits

- One small model was tested. A stronger one knows more answers already, so expect a smaller gain. The Claude provider is written, and its requests were checked against a stand-in server, but it has not been evaluated.
- Some corrections are still wrong: 9 of the 93 changed answers. One right answer was broken outright, with "NASA" as the awarder of the French Legion of Honour.
- Matching on reference answers can credit a lucky mention. Reading all 93 changed answers found one clear case: the half-life of uranium given as the age of the Earth. It can also miss a right answer that is worded differently.
- Checked answers are longer than the originals, which gives matching slightly more chances.
- Every question has its answer somewhere in the documents. Real use will include questions that do not.
- The model knew only 22 of the test answers from memory, so the share of right answers broken is a rough figure.

## Layout

```
aegis/        pipeline, retrieval, labeling, model providers
training/     training data and fine-tuning for the claim checker
models/       the trained changes to the claim checker
evaluation/   data preparation, runner, scoring
data/         documents and question splits
supabase/     database table for the history
docs/         screenshot and project report
results/      saved runs
api.py        FastAPI service
app.py        Streamlit app: sidebar and navigation
dashboard/    its pages: verify, history, evaluation, settings
```

## Data licence

`data/` and `models/checker/` are derived from [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., 2016), which is licensed CC BY-SA 4.0. Its passages come from Wikipedia.
