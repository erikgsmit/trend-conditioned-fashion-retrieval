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

## Generated Deliverables (on GCP)
All inputs and outputs live in our GCP project (see `configs/gcp.yaml`), not in the repo.

* `gs://kth-group1-2026/data/processed/embeddings/`: `trend_embeddings.npy` $(10 \times 384)$ and `article_embeddings.npy` $(105,542 \times 384)$, each with an ids file (`trend_ids.npy`, `article_ids.npy`) saying which trend or article each row belongs to.
* BigQuery table `article_trend_annotations`: the H&M catalog with each article's primary trend, similarity score and multi-label trend flags.
* BigQuery table `transactions_labeled`: every purchase (one row per customer, date and article) with its trend condition (`NO_TREND` if none) and its `train` / `val` / `test` split. All models train and evaluate on this table.

## How to Generate Data
Requires access to the GCP project. On a laptop, run `gcloud auth application-default login` once; on the VM on the other hand, the service account is used. Check access with `python -m src.gcp`. Then, from the repo root:

```bash
# Embed trend summaries (bucket) and catalog items 
python -m src.embeddings.embeddings

# article annotations -> BigQuery table 
python -m src.annotation.annotate_articles_with_trends

# labelled transactions -> BigQuery table 
python -m src.build_transactions_labeled

# Optional analysis -> gs://kth-group1-2026/results/
python -m src.annotation.evaluate_threshold
python -m src.preprocessing.annotation_analysis
```

## Repository structure

```
src/                Source code (models, data loading, training, eval)
notebooks/          Exploratory / analysis notebooks
data/raw/           Raw, unmodified data (gitignored)
data/processed/     Processed/derived data (gitignored)
configs/            Config files (yaml/json) for experiments
sql/                BigQuery SQL that builds our tables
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
