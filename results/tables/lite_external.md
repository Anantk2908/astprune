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
