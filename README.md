# Trend-Conditioned Fashion Recommendation

KTH DD2430 (Project Course in Data Science), Autumn 2026 Project 4 (H&M).

## Team

| Name | KTH email | GitHub |
|---|---|---|
| | | |
| | | |
| | | |
| | | |


## Project

Modern recommenders capture general user preferences but struggle to
adapt to a specific intent or fashion trend. Inspired by Pinterest's
Conditional Retrieval (CR) framework, which conditions retrieval on
explicit user interests and supports multiple user embeddings, this
project extends CR with a multi-interest user representation learned
from purchase history to build **trend-conditioned** retrieval over the
H&M catalog: given a user and a fashion trend, condition the user's
latent interests to construct a trend-specific retrieval query, then
retrieve compatible products.

Reference: Fan et al., *Synergizing Implicit and Explicit User
Interests: A Multi-Embedding Retrieval Framework at Pinterest* (KDD
2025). https://arxiv.org/abs/2506.23060


## Repository structure

```
src/                Source code (models, data loading, training, eval)
notebooks/          Exploratory / analysis notebooks
data/raw/           Raw, unmodified data (gitignored)
data/processed/     Processed/derived data (gitignored)
configs/            Config files (yaml/json) for experiments
reports/            Final report drafts
reports/progress/   Weekly progress reports (see template)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

- Work on feature branches (`git checkout -b yourname/short-description`),
  open a pull request into `main`, and get at least one teammate's review
  before merging.
- Keep `main` in a working state at all times.
- Large or private data (H&M catalog, purchase history) does not belong
  in the repo, see `.gitignore`. Document where to get it / how to
  regenerate it instead of committing it.


## License

