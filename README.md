# Word2Vec from scratch

A small, readable **NumPy** implementation of **Word2Vec** with **negative sampling**: **skip-gram** and **CBOW**, plus data loading, vocabulary, and a minimal **nearest-neighbor** inspection loop. Configuration is handled with **[Hydra](https://hydra.cc/)** so you can override hyperparameters and checkpoint paths from the command line.

## What’s included

- **Models:** skip-gram and CBOW forward/backward in `core/word2vec_core.py`
- **Training loop:** `train.py` (SGD on mini-batches)
- **Data:** Brown (NLTK), AG News (Hugging Face `datasets`), or a simple line-per-“sentence” text file
- **Checkpoints:** `W_in` / `W_out` as compressed NumPy `.npz`, vocabulary + training config as `.meta.json` (`checkpoint.py`)
- **Exploration:** cosine nearest neighbors and a tiny REPL (`evaluate.py`)

## Setup

**Python:** 3.12 or 3.13 (`requires-python` in **`pyproject.toml`** is `>=3.12,<=3.13`).

From the project root:

```bash
uv sync
```

### Optional: Brown corpus

If you use `train.dataset_name=brown`:

```bash
uv run -m nltk.downloader brown
```

### AG News

The first run may download the dataset via Hugging Face; no extra script is required.

## Training

Defaults live in **`conf/config.yaml`**. A few important defaults (override with `train.<key>=...`):

| Setting | Default |
|--------|---------|
| `model_type` | `cbow` |
| `dataset_name` | `ag_news` |
| `window_size` | `2` |
| `embedding_dim` | `50` |
| `num_negatives` | `5` |
| `batch_size` | `256` |
| `epochs` | `2` |
| `learning_rate` | `0.05` |
| `min_count` | `5` |
| `seed` | `42` |

Run:

```bash
uv run train.py
```

Override anything under `train.` with Hydra’s `key=value` syntax:

```bash
uv run train.py train.epochs=5 train.model_type=skipgram train.dataset_name=brown
uv run train.py train.dataset_name=local train.local_text_path=data/my_corpus.txt
```

**Context windows:** skip-gram can use partial windows at sentence edges (`train.skipgram_full_window_only=false`, default) or restrict to full symmetric windows (`true`). CBOW always uses full windows only so batches stay fixed-size without padding.

Useful Hydra commands:

```bash
uv run train.py --help              # app + config help
uv run train.py --cfg job           # print resolved job config and exit
```

Hydra writes run metadata under **`outputs/`** by default. This repo sets **`hydra.job.chdir: false`** so your process stays in the directory you launched from (important for relative paths like `train.local_text_path`).

## Checkpoints

Path **stem** only—no `.npz` or `.meta.json` suffix.

**Save** after training:

```bash
uv run train.py checkpoint.save=checkpoints/my_run
```

Produces:

- `checkpoints/my_run.npz` — embedding matrices `W_in`, `W_out`
- `checkpoints/my_run.meta.json` — vocabulary and serialized `TrainConfig`

**Load** (skips training, opens the same inspection flow):

```bash
uv run train.py checkpoint.load=checkpoints/my_run
```

Do not set **`checkpoint.load`** and **`checkpoint.save`** in the same run.

**Load in code:**

```python
from checkpoint import load_word2vec

bundle = load_word2vec("checkpoints/my_run")
vocab, W_in, W_out = bundle["vocab"], bundle["W_in"], bundle["W_out"]
```

## Inspecting embeddings

After training or loading, **`train.py`** prints a few probe words and starts an interactive prompt (`query>`). Type words from the vocabulary; use `:quit` to exit. That flow uses **`input`** embeddings only (`W_in` rows).

Neighbor search also supports **`output`** and **`sum`** (`W_in + W_out`) via **`evaluate.py`**.

## Project layout

| Path | Role |
|------|------|
| `train.py` | Hydra entrypoint, training loop, inspection driver |
| `config.py` | `TrainConfig` dataclass (also stored in checkpoints) |
| `conf/config.yaml` | Default Hydra configuration |
| `checkpoint.py` | Save / load `.npz` + `.meta.json` |
| `core/word2vec_core.py` | Skip-gram & CBOW + negative sampling math |
| `data/` | Datasets, vocab, example iterators, negative sampler |
| `evaluate.py` | Cosine neighbors, printing, small REPL |

