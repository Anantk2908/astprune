# Demo script (about 4 minutes)

Rehearse this once on the machine you will present from. Everything runs locally. The first run on a machine fetches a 1.7 MB tokenizer file (tiktoken's `cl100k_base`) into `.cache/tiktoken`, so do the warm run below with the network on. After that no network is needed.

`demo/present.sh` runs everything below for you. `demo/present.sh check` does the "Before the slot" checks and the warm run in one go and ends with READY or a list of warnings. `demo/present.sh` then runs steps 1 to 6: it prints the cue for each step, runs the command, and waits for Enter. Step 5 copies the agent prompt to the clipboard. Useful flags: `--bm25` (no GPU needed), `--step N` (start from step N), `--no-pause` (run straight through, for a rehearsal). If a command fails it asks whether to retry, retry with BM25, or skip. The manual commands are below in case the script itself is the problem.

## Before the slot

```bash
source .venv/bin/activate
python demo/app.py --list          # samples are there
python demo/app.py --sample 1      # warm run: caches the tokenizer, checks the GPU and checkpoint
nvidia-smi                         # nothing else is using the GPU
```

The warm run should print `ranking: trained on cuda` just above the pruned code. If it says `on cpu`, see "If something breaks".

Widen the terminal to about 140 columns, or the "kept in full" names get cut off.

Have two terminals open: one for `demo/app.py`, one with Claude Code started in this folder (it picks up `.mcp.json` and shows the `astprune` server as connected).

## Sequence

1. **Say who it is for (20 s).** "A coding agent opens a 2,000-line file to fix one function. It pays for all 2,000 lines. Our tool gives it the functions that matter for this issue, within a token budget." Then say what is live: "Everything next runs live on this laptop: parsing, the trained ranker on the GPU, and the MCP call. Training and the benchmark numbers were computed earlier and are in `results/`."
2. **Scripted run (60 s).** `python demo/app.py --sample 1`. Point at: tokens before and after, the "kept in full" column, the line that says the function the real fix changed was kept. Say where that line comes from: "That is the function the real SWE-bench fix changed. It is stored with the sample and the tool never sees it. We only use it to check the output."
3. **Tighter budget (40 s).** `python demo/app.py --sample 1 --budget 0.1`. Same issue, a tenth of the tokens, and the function the fix changed is still there in full.
4. **A case where it falls short (40 s).** `python demo/app.py --sample 2 --budget 0.1`. The function that needs the fix is about 700 tokens and the whole budget is about 450, so it cannot fit and comes back as a signature only. Say: "At a 10% budget this is about one miss in five (11 of 56). In 10 of those 11 the ranker had the function first or second, so it is the budget, not the ranking." (Sources: `results/error_analysis/categories_r0.10.json` and `results/summary/report_extras.json`.) Then run `python demo/app.py --sample 2 --budget 0.25`: the function is kept in full. This is the recovery path an agent has, ask again with a larger budget.
5. **Live agent (60 s).** In Claude Code, paste the prompt from `demo/agent_prompt.md`. The agent calls `get_budgeted_context` instead of reading the files. Point at the tool call and the token counts in its result.
6. **Bad input (20 s).** `python demo/app.py --root demo/sample_repo --files does_not_exist.py --issue "x"`. The server answers with a clear error instead of crashing. Each command here starts its own server, so this does not show the server staying up. The reliability check does: it sends a bad request in the middle of a session and the same server answers the next one, 20 of 20 runs (on the CPU, `results/demo_reliability.json`).

## If something breaks

- No checkpoint: the server falls back to BM25 by itself and says so in a note.
- No GPU: the server still uses the trained ranker, on the CPU and without a note. The first call on a new server took about 18 s in our CPU check (`results/demo_reliability.json`), and every `demo/app.py` command starts a new server. Add `--scorer bm25` to every command, and set `ASTPRUNE_SCORER` to `bm25` in `.mcp.json` before you start Claude Code.
- Every command fails with a long traceback that names `openaipublic.blob.core.windows.net`: the tokenizer file is not in `.cache/tiktoken` yet. Get on a network and do the warm run once.
- The server does not start: `pip install -e .` in the active environment, then retry.
- Claude Code does not show the server: restart it from the repository root so it reads `.mcp.json`.
- Anything else: play the backup recording and say that it is a recording.

## Backup recording

Record steps 2 to 6 once with a screen recorder after the final rehearsal and keep the file next to the slides. A live demo is graded higher than a recording, so only use it if the live run fails.

## What is live and what is not

- Live: parsing, ranking with the trained model, selection, the MCP round trip, the agent's tool call.
- Not worked out by the tool: the "Function the real fix changed" line. It is the SWE-bench label stored in `demo/sample_inputs.json`, used only to check the output.
- Not shown live: training (78 minutes on the RTX 4060) and the benchmark runs. Their outputs are in `results/`.
- Reliability numbers quoted in the talk: 20 of 20 runs on the GPU (`results/demo_reliability_gpu.json`, server ready in about 6.4 s, first prune about 0.6 s, medians) and 20 of 20 on the CPU (`results/demo_reliability.json`).
