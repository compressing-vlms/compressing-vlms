# compressing-vlms

The evidence and analyses behind a survey of compression for vision-language models (VLMs):
quantization, low-rank decomposition, pruning, distillation, and the reduction of visual tokens and of
the key-value (KV) cache. Everything here can be rebuilt from public sources on a laptop, without a GPU:

- **a logged literature search**: seven arXiv queries, one per family of compression, crossed with
  terms for vision-language models (2,490 papers submitted from January 2023 to December 2026);
- **numbers extracted from published papers**: the result tables of 238 papers, parsed from their
  arXiv HTML, and two settings that many papers share: token reduction on LLaVA-1.5-7B at 192, 128
  and 64 of its 576 visual tokens (73 papers, 6,203 scores), and post-training quantization in the
  protocol of MBQ (8 papers, 1,096 scores);
- **a coding of what papers evaluate**: which benchmarks, whether time is measured on hardware,
  whether recent models, hallucination, safety or confidence are tested (194 method papers);
- **an analytical cost model** of public VLMs (LLaVA-1.5-7B, Qwen2.5-VL-7B, Qwen3-VL-8B, Qwen2.5-VL-3B):
  memory, prefill operations and bytes read per decoding step, checked against the parameter counts
  of the released checkpoints;
- the scripts that build every figure and table of the paper from these data.

## Install

```bash
uv sync                      # or: pip install "matplotlib>=3.9" "numpy>=1.26"
python3 -m unittest discover -s tests
```

The search, extraction, analysis and cost scripts use the Python standard library only; matplotlib is
needed for the figures.

## A first look

```bash
python3 survey/cost/cost_model.py
```

prints, for each model, how its weight matrices compare with the checkpoint, the size of its KV cache
per token, and the largest prefill speedup that removing visual tokens after the vision encoder can
bring. For instance:

```
Qwen2.5-VL-7B: LM matrices 6.525B (checkpoint 6.526B), encoder 630M run (checkpoint 632M)
   Q, K, V hold 7.1% of the LM matrices, the FFN 87.4%; halving Q, K, V removes 3.5% of the LM, rank/head size 48.3%
   KV per token 56 KiB; image 1369 tokens, 79 MB; encoder share of the prefill 28.4%; keeping 1 in 9: at most 2.57x, none: 3.18x
```

## What builds what

| output | built by | from |
|---|---|---|
| where compression acts, and how many papers each family has (figure) | `paper/figures/src/pipeline.tex` (pdflatex); counts by `survey/search/effort.py` | `survey/search/records.csv` |
| where the cost lies in three models (figure) and what one setting of each family changes (table) | `survey/plots/cost.py` | `survey/cost/cost_model.py`, `survey/cost/shapes.json` |
| what the published results show (figure) | `survey/plots/evidence.py` | `survey/evidence/tokens.csv`, `tokens_summary.json`, `quant.csv` |
| what the method papers evaluate (figure) | `survey/plots/evidence.py` | `survey/evidence/audit.csv` |
| every number quoted in the text, as LaTeX macros | `survey/plots/quoted_numbers.py` | all of the above |

Outputs go to `paper/figures/` and `paper/tables/` (set `PAPER_DIR` to write elsewhere):

```bash
python3 survey/evidence/analyze_tokens.py      # tokens.csv and tokens_summary.json, from tokens_raw.csv
uv run python survey/plots/cost.py
uv run python survey/plots/evidence.py
python3 survey/plots/quoted_numbers.py
```

## Rerunning from scratch

1. `python3 survey/search/arxiv_search.py --until YYYYMMDD` queries the arXiv API (three seconds
   between requests) and writes `survey/search/records.csv` and `counts.csv`; `effort.py` counts the
   papers of each family. Searches run on another day return more papers.
2. `python3 survey/evidence/select_papers.py` writes the reading list, `papers.csv`: the core papers
   listed in the script, and the published papers on image tokens that the search returned.
3. `python3 survey/evidence/fetch_fulltext.py <cache>` downloads their arXiv HTML (PDF when there is
   none), one request every 15 seconds as arXiv's robots.txt asks: about one to four hours. The cache
   is not distributed, since the papers' licenses differ.
4. `extract_tokens.py <cache>`, `extract_quant.py <cache>` and `audit.py <cache>` parse the tables
   into `tokens_raw.csv`, `quant.csv` and `audit.csv`, which overwrites the shipped files: compare
   them with `git diff`. Papers revised on arXiv since the extraction may change a few rows.
5. `python3 survey/cost/fetch_shapes.py` reads the tensor shapes of the checkpoints from their
   safetensors headers on the Hugging Face Hub (no weights are downloaded) into `shapes.json`.
6. Rebuild the outputs as above.

Everything ran on one laptop; the full-text download is the only step that takes long.

## Data and licenses

- `survey/search/records.csv`: arXiv metadata (titles, authors, abstracts, comments), which arXiv
  distributes under CC0.
- `survey/evidence/*.csv`: numbers as the cited papers report them, each row with the arXiv
  identifier of its source paper and the index of its table. The papers themselves are not included.
- `survey/cost/shapes.json`: parameter counts of public checkpoints, read from their safetensors
  headers; the models are under their own licenses on the Hugging Face Hub.
- Code: MIT license (`LICENSE`).

## Limits of the extraction

Tables are parsed automatically from the HTML that arXiv generates from each paper's LaTeX. Methods
are matched by name (`survey/evidence/analyze_tokens.py`, `CANON`), budgets by the section rows or
columns that announce them, and only results whose uncompressed model scores within the range of the
standard evaluation are kept. The coding of `audit.py` reads benchmark names and measurements from
table headers, first columns and captions; it was checked by hand on a random sample of 14 papers.
Both are approximations, and the scripts are the exact definition of what was counted.
