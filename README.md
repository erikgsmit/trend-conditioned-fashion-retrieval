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

## Data Pipeline & Trend Annotations 
The raw H&M transaction data contains purchase history but lacks explicit trend annotations. As part of this project, we constructed a **Trend Conditioned Dataset Pipeline** that maps editorial fashion trends to the H&M product catalog and transation logs. 

## Pipeline Workflow 
1. **Trend Definition**: 10 editorial fashion trend summaries (700 characters each) collected in `data/raw/trends_master.csv`.
2. **Catalog Contactentation**: Combine H&M text attributes (`prod_name`, `product_type_name`, `product_group_name`, `colour_group_name`, `garment_group_name`, `detail_desc`) into a unified payload string per item. 
3. **Dense Vector Encodings**: Vectorize trend summaries and catalog items into 384-dimensional dense embeddings `all-MiniLM-L6-v2` (`trend_embeddings.npy` and `article_embeddings.npy`).
4. **Similarity Mapping**: Compute Cosine Similarity between all catalog products ($N=105,542$) and trend vectors ($K=10$).
5. **Trend Annotation**: Assign primary trend labels and multi-label boolean flags based on similarity threshold ($\ge 0.40$). Low-confidence items are labeled as `Baseline`.
6. **Transaction Conditioning**: Perform a `LEFT JOIN` linking transaction records (`transactions_train.csv`) with trend annotations to track temporal demain and train trend conditioned retrieval models.

## Generated Deliverables (stored in `data/processed/`)
* `trend_embeddings.npy`: $(10 \times 384)$ matrix of trend vector representations.
* `article_embeddings.npy`: $(105,542 \times 384)$ matrix of H&M catalog vector representations.
* `article_trend_annotations.csv` (**Deliverable 1**): Annotated H&M catalog containing primary trend matches, similarity scores, and multi-label boolean flags.
* `trend_article_transactions.csv` (**Deliverable 2**): Full H&M transaction logs enriched with trend metadata for model training and backtesting.

## How to Generate Data Locally 
Ensure raw files (`articles.csv`, `trends_master.csv`, `transactions_train.csv`) are present in `data/raw/`, then run:

```bash
# Generate vector embeddings for trends and catalog
python src/embeddings/trends_embeddings.py
python src/embeddings/embeddings.py

# Generate Deliverable 1 (Article Annotations)
python src/generate/generate_trend_article_annotations.py

# Generate Deliverable 2 (Enriched Transactions)
python src/generate/generate_trend_article_transactions.py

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
