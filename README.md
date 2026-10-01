# Trend-Conditioned Fashion Recommendation
KTH DD2430 (Project Course in Data Science), Autumn 2026, Project 4 (H&M).

## Team
| Name | KTH email | GitHub |
|---|---|---|
| Erik Smit | esmit@kth.se | [erikgsmit](https://github.com/erikgsmit) |
| Amanda Zakir | amandaz@kth.se | [amanda-zakir](https://github.com/amanda-zakir) |
| Yabing Cai | yabing@kth.se | [caiyab](https://github.com/caiyab) |
| Joachim Olsson | joaco@kth.se | [tipptapp](https://github.com/tipptapp) |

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

## Data
- **H&M Personalized Fashion Recommendations** (Kaggle) - purchase
  history and product catalog. [Link](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) <!-- confirm this is the right dataset/link -->
- Fashion trend annotations - constructed as part of this project (see `data/`).

Raw and processed data are gitignored (see below); see `data/README.md`
(or add one) for instructions on downloading/regenerating them locally.

## Repository structure
```
src/                Source code (models, data loading, training, eval)
notebooks/          Exploratory / analysis notebooks
data/raw/           Raw, unmodified data (gitignored)
data/processed/     Processed/derived data (gitignored)
configs/            Config files (yaml/json) for experiments
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Communication
We coordinate on Slack, workspace `H&M Project (DD2430, Group 15)`, channel `#development`.
Ask a teammate for an invite if you're not in it yet.

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) for how we work: issues, branch
naming, commit messages, pull requests, reviews, and rules for data and
GCP. In short:
- Every piece of work starts as an issue.
- Branch from `main` as `<type>/<issue>-<short-description>`
  (e.g. `feat/12-gcp-data-storage`).
- Open a pull request into `main` with `Closes #<issue>`, and get one
  teammate's approval before merging.
- Keep `main` in a working state at all times. Never commit data or
  credentials.

## License
