# Learned AST Pruning for Token-Budgeted Code Context

Course project for CSCI-GA 3033-091 (Introduction to LLM Based Generative AI Systems), NYU, Fall 2026.
Anant Kumar (ak10760) and Marcellanous Ellonye (mbe7982).

When a coding agent works on a bug it usually opens whole files, and most of what it reads has nothing to do with the bug. This project trains a small ranker that looks at the issue text and decides, function by function, what the agent should see under a fixed token budget. Functions that look relevant are kept whole, the next ones are kept as signatures, the rest is dropped. Nothing is ever cut in the middle of a function, so the result is still valid Python. The pruner runs as an MCP server, so any MCP client can call it.

The question we set out to answer: does a ranker trained on real bug fixes keep the right functions more often than training-free ranking on the same functions, and does pruning whole functions beat pruning lines or text chunks?

## Results in short

Main test set: SWE-bench Lite, candidate files are the files the gold patch touches plus the files they import. A gold function counts as kept only if every line of it survives. Recall is computed per issue (the share of that issue's gold functions kept in full) and then averaged over issues. Line recall works the same way with the lines the fix edits. Brackets are 95% bootstrap intervals over issues. Budgets are a share of the candidate files' tokens.

<!-- table:lite_oracle_imports_main -->
Gold-function recall with 95% bootstrap intervals and other metrics, in percent. lite, gold files + direct imports, 274 issues with a gold function.

| Method | Recall @10% | Recall @25% | Recall @50% | Line recall @25% | All-gold @25% | Sig. recall @25% | Precision @25% | Parses @25% |
|---|---|---|---|---|---|---|---|---|
| Line window | 4.8 [2.6, 7.4] | 17.2 [13.0, 21.7] | 43.1 [37.4, 48.8] | 25.0 | 16.1 | 26.6 | 2.1 | 39.4 |
| Chunk RAG (BM25) | 36.5 [30.9, 42.3] | 55.5 [49.7, 61.2] | 80.3 [75.5, 84.9] | 77.7 | 54.0 | 74.3 | 6.0 | 12.4 |
| Chunk RAG (UniXcoder, zero-shot) | 22.4 [17.7, 27.4] | 46.8 [41.1, 52.5] | 69.8 [64.4, 75.0] | 69.6 | 44.9 | 65.3 | 5.1 | 13.1 |
| Skeleton (Agentless-style) | 1.1 [0.0, 2.6] | 6.8 [4.0, 9.9] | 35.9 [30.3, 41.6] | 9.7 | 6.6 | 97.8 | 0.9 | 100.0 |
| SWE-Pruner (released checkpoint) | 32.0 [26.6, 37.7] | 54.6 [48.7, 60.3] | 81.0 [76.3, 85.6] | 87.6 | 53.3 | 80.3 | 6.7 | 14.7 |
| AST + random order | 9.3 [6.0, 12.8] | 20.7 [16.2, 25.3] | 44.5 [38.9, 50.1] | 21.1 | 18.2 | 23.2 | 1.2 | 100.0 |
| AST + BM25 | 60.9 [55.2, 66.5] | 77.1 [72.2, 81.8] | 90.7 [87.2, 94.0] | 76.2 | 74.5 | 81.5 | 6.5 | 100.0 |
| AST + UniXcoder, zero-shot | 46.6 [40.9, 52.4] | 64.0 [58.3, 69.5] | 83.5 [79.0, 87.6] | 66.2 | 61.7 | 68.8 | 4.8 | 100.0 |
| AST + LLM perplexity | 70.3 [64.9, 75.5] | 82.1 [77.6, 86.5] | 90.0 [86.3, 93.2] | 78.9 | 81.4 | 83.6 | 5.6 | 100.0 |
| AST + SweRankEmbed-Small (post hoc) | 75.5 [70.6, 80.5] | 90.1 [86.7, 93.4] | 94.9 [92.3, 97.3] | 90.5 | 89.4 | 91.8 | 7.1 | 100.0 |
| AST + trained ranker (ours) | 81.8 [77.2, 86.1] | 94.3 [91.6, 96.9] | 98.0 [96.4, 99.3] | 87.8 | 93.8 | 95.4 | 7.1 | 100.0 |
| AST + trained ranker + BM25 (ours) | 79.6 [74.8, 84.3] | 92.9 [89.8, 95.8] | 97.6 [95.6, 99.3] | 87.0 | 92.3 | 93.6 | 7.0 | 100.0 |
<!-- /table -->

![Recall against budget on SWE-bench Lite](results/figures/lite_recall_vs_budget.png)

What we take from this:

- **Training helps.** Same nodes, same selector, same encoder architecture. Only the weights differ between "UniXcoder, zero-shot" and "trained ranker". The trained ranker also beats BM25 on the same nodes at every budget. Paired differences with intervals are in [results/tables/lite_oracle_imports_paired.md](results/tables/lite_oracle_imports_paired.md).
- **A small trained encoder beats a bigger model used without training.** AST + LLM perplexity ranks the same nodes by LongCodeZip's criterion with Qwen2.5-Coder-1.5B, about twelve times the size of our encoder. It is the best training-free ranker here at the 10% and 25% budgets, and still about 12 points behind the trained ranker at 25%. It is also slower. The seconds per file in the table below are amortised over the evaluation run: our encoder caches node embeddings by content across issues, and the perplexity scorer cannot, since its cache key includes the issue. With cold caches ours needs 129.5 to 165.4 ms per file on the laptop GPU ([results/scaling/lite.json](results/scaling/lite.json)). Perplexity ranking on gold files only, where nothing is reused, needs about 4,260 ms per file, so it is about 26 to 33 times slower.
- **Training on this task beats a ranker trained for localization.** SweRank's released encoder (SweRankEmbed-Small, trained with the same label rule on other repositories to rank functions over whole repos) is the strongest ranker we did not train. Used inside our pipeline it keeps 90.1% at 25% with gold files + imports, and ours is ahead by +4.2 [+1.1, +7.5] points there and by +10.0 [+5.2, +15.0] with gold files only. On gold-line recall at the 50% budget it keeps more edited lines than ours (94.8% against 91.2%), and about half of that gap (1.7 of 3.7 points) comes from the 12 issues whose fix touches no function at all. This row was added after the test runs, so treat it as exploratory ([docs/baselines.md](docs/baselines.md)).
- **It is not a lucky seed.** Two more training runs with other seeds land within a point of the main run on Lite and on dev, and training without the filter on patch size changes nothing measurable ([results/tables/lite_seeds.md](results/tables/lite_seeds.md)).
- **The gap shrinks as the budget grows, in the main setting.** With budgets given as a share of the files, and with gold files + imports or BM25-retrieved files, the trained ranker's lead over BM25 is largest at the 10% budget and smallest at the 50% budget (+20.8, +17.2 and +7.3 points on Lite with gold files + imports). That is what we expected: with enough room almost any ranking keeps the right function. It does not hold everywhere. With gold files only the lead peaks at 25%, and with fixed budgets of 1,000 to 4,000 tokens it is smallest at 1,000 tokens and mostly grows with the budget. A likely reason is that at the tightest budgets the gold function often does not fit at all, whatever the ranker. On Lite, the lead on gold-line recall at the 50% budget is within noise with gold files only, with gold files + imports and with BM25 top-20 files. On Verified it is not. On gold-function recall the trained ranker beats BM25 in every setting and at every budget.
- **Whole functions beat lines and chunks on function recall.** On gold-line recall, which does not care about function boundaries, chunk retrieval with BM25 is about level with BM25 on AST nodes when the candidates are the gold files + imports (77.7% and 76.2% at 25%), and keeps more edited lines with BM25-retrieved files (74.4% against 67.0% with the top 20). So part of the advantage of AST nodes is that they keep functions intact, not that they find the edited lines more often. The chunk view parses as Python in about one case out of eight.
- **Something we expected to help did not.** Fusing BM25 ranks with the trained ranker's ranks scores a little below the trained ranker alone.

Against released systems, each on exactly the issues it ran on (recall cells are theirs / ours):

<!-- table:lite_external -->
Third-party baselines on lite, LongCodeZip's ranking criterion on our units (AST + LLM perplexity), and SweRank's released encoder as the scorer on our units (AST + SweRankEmbed-Small, added post hoc), each next to our trained ranker on exactly the issues it ran on. Recall cells are theirs / ours, in percent. The difference is paired over the same issues, with a 95% bootstrap interval. Seconds per file include model scoring, on our laptop GPU. For the two bi-encoders (ours and SweRankEmbed-Small) they are amortised over the evaluation run, since both cache unit embeddings across issues; cold-cache times for ours are in results/scaling/.

| Method | Files | Issues | Recall @10% | Recall @25% | Recall @50% | Ours minus them @25% (pp) | Line recall @25% | Parses @25% | Seconds per file |
|---|---|---|---|---|---|---|---|---|---|
| SWE-Pruner (released checkpoint) | Gold files only | 274 | 15.1 / 49.5 | 26.3 / 74.9 | 43.6 / 88.0 | +48.6 [+42.7, +54.6] | 73.0 / 69.3 | 0.0 | 6.81 |
| LongCodeZip (coarse stage) | Gold files only | 95 | 32.2 / 50.7 | 52.5 / 71.1 | 69.1 / 86.8 | +18.6 [+7.0, +30.0] | 65.8 / 67.8 | 17.0 | 7.69 |
| LongCodeZip (full) | Gold files only | 40 | 28.1 / 57.5 | 41.2 / 78.8 | 56.7 / 91.2 | +37.5 [+21.2, +53.8] | 58.1 / 74.7 | 4.8 | 40.79 |
| AST + LLM perplexity | Gold files only | 274 | 43.6 / 49.5 | 63.0 / 74.9 | 81.0 / 88.0 | +11.9 [+6.3, +17.5] | 59.6 / 69.3 | 100.0 | 4.27 |
| AST + SweRankEmbed-Small (post hoc) | Gold files only | 274 | 43.5 / 49.5 | 64.9 / 74.9 | 81.9 / 88.0 | +10.0 [+5.2, +15.0] | 63.8 / 69.3 | 100.0 | 0.24 |
| AST + trained ranker (ours) | Gold files only | 274 |  |  |  |  |  | 100.0 | 0.16 |
| SWE-Pruner (released checkpoint) | Gold files + direct imports | 274 | 32.0 / 81.8 | 54.6 / 94.3 | 81.0 / 98.0 | +39.8 [+33.9, +45.7] | 87.6 / 87.8 | 14.7 | 4.29 |
| AST + LLM perplexity | Gold files + direct imports | 274 | 70.3 / 81.8 | 82.1 / 94.3 | 90.0 / 98.0 | +12.2 [+7.7, +16.8] | 78.9 / 87.8 | 100.0 | 1.76 |
| AST + SweRankEmbed-Small (post hoc) | Gold files + direct imports | 274 | 75.5 / 81.8 | 90.1 / 94.3 | 94.9 / 98.0 | +4.2 [+1.1, +7.5] | 90.5 / 87.8 | 100.0 | 0.07 |
| AST + trained ranker (ours) | Gold files + direct imports | 274 |  |  |  |  |  | 100.0 | 0.03 |
<!-- /table -->

SWE-Pruner prunes lines. It finds the edited lines about as well as our ranker (the line recall column), but it keeps whole functions much less often (54.6% against 94.3% at 25% with imports, 26.3% against 74.9% with gold files only), and its views parse as Python in 14.7% and 0.0% of cases. LongCodeZip ran with a 1.5B scorer instead of the 7B one from its paper, and on a 100-issue sample because it is slow (95 of them have a gold function; the full variant stopped at its 3-hour cap after 42, 40 with a gold function). What exactly was run, and why, is in [docs/baselines.md](docs/baselines.md).

The same tables for SWE-bench Verified (500 issues), for gold files only, and for files retrieved with BM25 are in [results/tables/](results/tables/). The second test set agrees with the first:

<!-- table:verified_settings -->
Gold-function recall (%) at a 25% budget under each candidate-file setting, verified.

| Method | Gold files only | Gold files + direct imports | BM25 top-5 files | BM25 top-10 files | BM25 top-20 files |
|---|---|---|---|---|---|
| Line window | 16.7 | 17.0 | 13.1 | 14.5 | 15.6 |
| Chunk RAG (BM25) | 27.9 | 54.2 | 33.4 | 43.2 | 55.8 |
| Chunk RAG (UniXcoder, zero-shot) | 22.8 | 44.5 | 30.9 | n/a | n/a |
| Skeleton (Agentless-style) | 13.3 | 8.7 | 29.9 | 41.2 | 50.7 |
| AST + random order | 21.5 | 21.6 | 15.6 | 18.9 | 21.1 |
| AST + BM25 | 53.7 | 73.7 | 49.3 | 59.0 | 67.3 |
| AST + UniXcoder, zero-shot | 48.1 | 66.9 | 46.1 | 52.7 | 61.9 |
| AST + trained ranker (ours) | 73.2 | 92.8 | 63.7 | 74.9 | 83.7 |
| AST + trained ranker + BM25 (ours) | 69.1 | 91.4 | 61.4 | 73.1 | 82.6 |
<!-- /table -->

All tuning was done on the SWE-bench dev split. The test sets were run once, after the choices were written down ([docs/PROGRESS.md](docs/PROGRESS.md), "Choices frozen on dev").

### Does it change what a model writes?

A small static check, not a bug-fixing benchmark. A local model (Qwen2.5-Coder-7B-Instruct in 4-bit) reads the issue and one view of the gold files and writes SEARCH/REPLACE edits. We count how often an edit lands in a function the real fix changed. No tests are run.

<!-- table:lite_downstream_qwen7b_4bit -->
Downstream check on lite: Qwen2.5-Coder-7B-Instruct in 4-bit reads the issue and one view of the gold files and writes SEARCH/REPLACE edits. Budget 25% of the file tokens, at most 4,000 tokens. Greedy decoding, no tests run. In percent of issues, except "edits that apply", the share of edits whose SEARCH text is found in the file. Intervals are 95% bootstrap intervals, and the difference is paired over the same issues. Whole files were only given when they were short enough, on 64 issues; there the trained ranker's prompts average 1,561 tokens.

| Context | Issues | Prompt tokens | Edits that apply | Edits a gold function | Ours minus this (pp) | Calls an undefined name |
|---|---|---|---|---|---|---|
| Whole gold files, no pruning | 64 | 4,676 | 62.5 | 45.3 [32.8, 57.8] | -9.4 [-21.9, +3.1] | 1.6 |
| AST + trained ranker (ours) | 100 | 2,587 | 50.0 | 35.0 [26.0, 44.0] |  | 1.0 |
| AST + BM25 | 100 | 2,586 | 48.0 | 29.0 [20.0, 38.0] | +6.0 [-3.0, +15.0] | 0.0 |
| Chunk RAG (BM25) | 100 | 2,582 | 55.5 | 31.0 [22.0, 40.0] | +4.0 [-6.0, +14.0] | 0.0 |
| Line window | 100 | 2,580 | 41.0 | 23.0 [15.0, 31.0] | +12.0 [+1.0, +23.0] | 3.0 |
<!-- /table -->

Our view leads to the most edits in the right function among the pruned views, but with 100 issues only the gap to the line window has an interval that excludes zero, and only just. Whole files do better where they fit, with three times the prompt. So the direction matches the recall numbers, and the check is too small to say more. The script is [experiments/downstream.py](experiments/downstream.py) and every answer the model wrote is in [results/downstream/](results/downstream/).

## Quick start

You need Python 3.11 or newer and git. A GPU is optional for the demo.

```bash
git clone https://github.com/Anantk2908/astprune.git && cd astprune
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run the demo with BM25 ranking. This needs no GPU and no checkpoint. The first run fetches a 1.7 MB tokenizer file (tiktoken's `cl100k_base`) and keeps it in `.cache/tiktoken/`, so later runs work offline:

```bash
python demo/app.py --scorer bm25
```

Run it with the trained ranker (needs the checkpoint, see the next section):

```bash
python demo/app.py                         # first sample, 25% budget
python demo/app.py --sample 2 --budget 0.1
python demo/app.py --list
```

For the live presentation there is a wrapper that runs the steps of [docs/demo_script.md](docs/demo_script.md) one at a time, with a cue line for each and Enter in between:

```bash
demo/present.sh check      # before the slot: GPU, checkpoint, tokenizer, warm run
demo/present.sh            # the demo itself
demo/present.sh --bm25     # same without a GPU or checkpoint
demo/present.sh --step 4   # pick up from step 4 after a problem
```

If a step fails it offers to retry, retry with BM25, or skip, so the session keeps going.

Run it on your own code:

```bash
python demo/app.py --root ~/code/myrepo --files pkg/a.py pkg/b.py --issue "crash when x is None"
```

The demo script is an MCP client. It starts `python -m astprune.server` as a subprocess and talks to it over MCP, the same way an agent would. We ran the whole demo path 20 times on CPU (start the server, prune, prune again, send a bad request, prune once more) and all 20 runs worked, see `results/demo_reliability.json`. The same 20 runs on the laptop GPU also all worked, with the server ready in about 6.4 s and the first prune taking about 0.6 s (medians, `results/demo_reliability_gpu.json`). A full walk-through with expected output and troubleshooting is in [docs/tutorial.md](docs/tutorial.md).

### The trained checkpoint

The checkpoint is 484 MB, which is too large for a git repository. Two ways to get it:

1. Download `ranker_best.zip` (about 450 MB) from the [v1.0 release](https://github.com/Anantk2908/astprune/releases/tag/v1.0) and unzip it in the repository root. It unpacks to `checkpoints/ranker/best/`:

   ```bash
   curl -L -o ranker_best.zip https://github.com/Anantk2908/astprune/releases/download/v1.0/ranker_best.zip
   unzip ranker_best.zip        # or: python -m zipfile -e ranker_best.zip .
   ```

   With the GitHub CLI: `gh release download v1.0 -R Anantk2908/astprune -p ranker_best.zip && unzip ranker_best.zip`.
2. Train it yourself, see "Reproduce the experiments". It takes about 80 minutes on an RTX 4060.

Without a checkpoint everything still runs: the server falls back to BM25 ranking and says so in its output.

### Use it from an agent

The repository has a `.mcp.json`. Start Claude Code (or another MCP client) in the repository root and the `astprune` server shows up with one tool:

```
get_budgeted_context(issue: str, files: list[str], budget: float = 0.25)
```

`budget` up to 1 is a share of the files' tokens. Above 1 it is a token count. A prompt to try is in [demo/agent_prompt.md](demo/agent_prompt.md). To point the server at another repository, set `ASTPRUNE_ROOT` (see [.env.example](.env.example)).

## How it works

```
issue + files + budget
   -> parse      tree-sitter splits each file into functions, methods, class headers, blocks
   -> score      UniXcoder-base (126M), fine-tuned with a contrastive loss, one score per node
   -> select     fill the budget in score order: full body, signature only, or dropped
   -> render     valid Python, with "# ... N lines omitted" where code was left out
```

Training labels come from real fixes: a node is a positive if the gold patch changed it. Negatives are other nodes of the same file (half of them picked by BM25, so they look like the answer) and nodes from files it imports. Training data is SWE-bench train plus SWE-Gym: 17,325 labelled issues from 44 repositories, of which the shipped model was trained on 14,534 after dropping patches that change more than five functions. None of those repositories is in the dev or test sets, and the code checks that before it builds examples.

The label rule is not new. SweRank (Reddy et al., ICLR 2026, arXiv:2505.07849) uses the same rule to train a function ranker over whole repositories. It has no token budget, no signature tier and does not render its output as code. What we add is the pruner around the ranker (whole functions or signatures chosen to fit a token budget, rendered as code that always parses), the controlled comparison of the same encoder with and without training, and the MCP tool.

More in [docs/architecture.md](docs/architecture.md).

## Reproduce the experiments

Everything needed to check our numbers without a GPU is committed: per-issue results are in `results/runs/`, and this rebuilds every table and figure from them in about a minute:

```bash
python notebooks/build_notebook.py     # or read the committed notebooks/analysis.ipynb, GitHub shows its outputs
```

To rerun from scratch:

| Step | Command | Time on our laptop | Needs |
|---|---|---|---|
| Labelled dev and test data | `python experiments/build_data.py --split dev` (then `lite`, `verified`) | 5 min, 2 GB of clones | network |
| Training data | `python experiments/build_data.py --split gym`, `--split train`, then `python experiments/build_train_examples.py` | 45 min, 13 GB of clones | network |
| Train the ranker | `scripts/train_main.sh` | 80 min | GPU with 6 GB |
| Pick the checkpoint | `python experiments/train_ranker.py --run-name main --promote` | seconds | |
| Evaluate on Lite | `python experiments/evaluate.py --split lite --methods untrained trained --workers 2` | 40 min | GPU with 4 GB |
| Dev, Verified, the dev ablations and SweRankEmbed-Small (post hoc, Lite, 22 min) | the `evaluate.py` lines in [docs/tutorial.md](docs/tutorial.md), section 7 | about 2.5 hours | GPU with 4 GB |
| The rest, one job at a time: encoder ablations on Lite and Verified, SWE-Pruner and LongCodeZip on Lite, scaling, error analysis, the perplexity baseline, the downstream check, three extra training runs, CPU timing | `scripts/run_queue.sh` | about 20 hours from scratch | GPU with 8 GB |
| Tables and figures, after all runs | `python notebooks/build_notebook.py`, then `python experiments/make_report_numbers.py` (report numbers) and `python scripts/fill_docs.py` (tables in the docs) | 3 min | |

Most of the queue's time goes to SWE-Pruner (4.5 hours), LongCodeZip's full variant (stopped by a 3-hour cap), the downstream check (about 4 hours), the three extra training runs (about 4 hours together) and the perplexity baseline (about 2 hours). With the committed results in place the queue skips every finished evaluation, training run and analysis step, so it only does what is missing.

Our laptop: RTX 4060 Laptop GPU (8 GB), 16 CPU threads, 12 GB RAM, WSL2. No paid API is used anywhere. Settings that affect a number are in [experiments/config.yaml](experiments/config.yaml). Data sources and label rules are in [data/README.md](data/README.md).

How fast the pruner itself is: with 20 candidate files the trained ranker needs about 130 ms per file on the GPU and about 7 s per file on the CPU, almost all of it in the encoder. BM25 ranking needs about 29 ms per file in the GPU run and about 34 ms in the CPU run. So on a machine without a GPU, use the trained ranker for a few files at a time, or BM25. The numbers are in [results/scaling/](results/scaling/).

Evaluation runs are skipped when their result file already exists, and an interrupted training run continues from its last checkpoint, so every command above is safe to run again after an interruption.

## Tests

```bash
pytest
```

About 150 tests, a bit over two minutes, no GPU needed. They cover the parser, the selector (never over budget, output always parses, 100% budget returns the file), label building from patches, the baselines, metrics and bootstrap, the MCP server over a real stdio connection including bad requests, and the demo script on the bundled samples.

## What is in the repository

```
src/astprune/        the library: parser, selector, scorers, baselines, metrics, training, MCP server
demo/                MCP client demo, sample inputs, sample files
experiments/         scripts that produce everything under results/
results/             per-issue results, summaries, tables, figures, training logs
notebooks/           analysis.ipynb, rebuilds tables and figures from results/
docs/                tutorial, architecture, error analysis, TA feedback, plan and progress log
tests/               unit, integration and demo smoke tests
report/              final report (LaTeX and PDF)
slides/              presentation
scripts/             training and queue wrappers, docs filler
data/README.md       where the data comes from and how to rebuild it
```

## Limits

- Python only.
- The evaluation asks whether the right code survives pruning. It does not run tests, so it does not show that an agent fixes more bugs with the pruned view. The downstream check above is a static proxy with a 7B model on 100 issues and should be read as that.
- Issues whose fix only adds new functions have nothing to keep and are not in the recall numbers. The counts are in `results/data/`.
- The ranker reads the first 256 tokens of a function and the first 512 tokens of an issue. A long function is judged by its head.
- If a function is larger than the whole budget it cannot be kept. It comes back as a signature, and the caller has to ask again with a larger budget. The most common miss is a different one though: a function the issue never names, ranked below what fits. See [docs/error_analysis.md](docs/error_analysis.md).
- Results are for 12 well-known Python projects. Code that looks very different may behave differently.
- Third-party baselines: what was run, with which model and on how many issues, is stated in [docs/baselines.md](docs/baselines.md).

## Troubleshooting

| Problem | What to do |
|---|---|
| `No trained checkpoint` or the output says "Using BM25 ranking" | Put the checkpoint in `checkpoints/ranker/best/`, or pass `--scorer bm25` to make the choice explicit |
| The demo says it could not talk to the MCP server | Run `pip install -e .` inside the active environment |
| CUDA out of memory during evaluation | Use `--workers 1`. Each worker loads its own copy of the model |
| CUDA out of memory or very slow training | Close other GPU programs. Training needs about 4.2 GB. On Windows and WSL an overfull GPU does not fail, it gets about ten times slower |
| A clone hangs in `build_data.py` | Stop it and run the same command again. Finished clones are reused |
| `data/processed/<split>.jsonl not found` | Run `python experiments/build_data.py --split <split>` first |
| Training was interrupted | Run `scripts/train_main.sh` again, it resumes |

## Credits

Datasets: SWE-bench (Jimenez et al., 2024), SWE-bench Verified, SWE-Gym (Pan et al., 2024). Encoder: UniXcoder (Guo et al., 2022). Parsing: tree-sitter. Baselines and ideas we compare against: Agentless, LongCodeZip, SWE-Pruner, SweRank, LLMLingua, RepoCoder. Full references are in the report. The files under `demo/sample_repo/` belong to their projects, see the note in that folder.
