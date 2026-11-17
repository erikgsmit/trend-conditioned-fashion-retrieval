# Evaluation protocol

This document defines how every model and baseline in this project is scored. The evaluation script (`src/evaluate.py`) and the report should both follow it, so every method answers the same questions and every number means the same thing.

All data comes from the BigQuery table `transactions_labeled`, which splits purchases by date.

- **Test window**: the last 14 days, 2020-09-09 to 2020-09-22.
- **Validation window**:  is the 14 days before that, 2020-08-26 to 2020-09-08.
- **Train window**: everything else.

Each purchase has a `condition` i.e., the trend of the purchased article (`TRD_001` to `TRD_010`, see `trends_master.csv`), or `NO_TREND` if the article matched no trend.

## Test cases

A **test case** is essentially one recommendation request where we already know the right answer. It consists of two things:

- **A customer and a trend** $(u, t)$. For example (Joachim, `TRD_001` Denim on denim). The method (system/model) receives the customer's purchase history and the trend, and returns its top 12 articles;
- **The correct answers**: the articles that customer actually bought with that trend during our test window.

It is logical that a method scores well on a test case if the articles the customer really bought appear among its 12 recommendations.

### How test cases are built.
Below we explain briefly how test cases are built.

**Start with the purchases in the test window.** 

For example, Joachim and Erik bought these articles between 9 and 22 September:

| # | Customer | Date | Article | condition |
|---|---|---|---|---|
| 1 | Joachim | Sep 10 | jeans | TRD_001 Denim on denim |
| 2 | Joachim | Sep 10 | socks | NO_TREND |
| 3 | Joachim | Sep 15 | denim jacket | TRD_001 Denim on denim |
| 4 | Joachim | Sep 20 | funnel neck jacket | TRD_007 Funnel neck jacket |
| 5 | Erik | Sep 12 | hiking jacket | TRD_005 Gorpcore |
| 6 | Erik | Sep 12 | plain T-shirt | NO_TREND |

**Drop the purchases without a trend.** 

A test case needs a trend to ask about, so rows 2 and 6 (`NO_TREND`) are removed:

| # | Customer | Article | condition |
|---|---|---|---|
| 1 | Joachim | jeans | TRD_001 Denim on denim |
| 3 | Joachim | denim jacket | TRD_001 Denim on denim |
| 4 | Joachim | funnel neck jacket | TRD_007 Funnel neck jacket |
| 5 | Erik | hiking jacket | TRD_005 Gorpcore |

**Group by (customer, trend).** 

Rows with the same customer and the same trend form one test case. Rows 1 and 3 are both Joachim + Denim on denim, so they become one test case with two correct answers:

| Test case | Correct answers |
|---|---|
| (Joachim, TRD_001 Denim on denim) | jeans, denim jacket |
| (Joachim, TRD_007 Funnel neck jacket) | funnel neck jacket |
| (Erik, TRD_005 Gorpcore) | hiking jacket |

The 6 individual purchases have become 3 test cases. 

**Ask each method/model the question.** 

For example, with the test case (Joachim, TRD_001 Denim on denim), the method receives:

1. **Joachim's history** $(u)$: his last 50 purchases from before 9 September (i.e., the last 50 purchases in the val or train window). The jeans, the denim jacket and the funnel neck jacket are not in it, because they are the answers;
2. **Trend** $(t)$: `TRD_001` = Denim on denim.

It returns its 12 best articles, for example:

| Rank | Recommended article | Correct? |
|---|---|---|
| 1 | denim jacket | yes |
| 2 | denim shirt | no |
| 3 | straight-leg jeans (other model) | no |
| 4 | jeans | yes |
| 5–12 | … | no |

**Score** 

The recommendations are then scored with the metrics described later on. Here the method found both correct answers, so Recall@12 = 2/2 = 1.0. NDCG@12 is below 1, because the jeans were ranked 4th rather than 2nd. The same is done for every test case, and each metric is averaged over all of them.



### Size

So on the real data, the 447,772 test-window purchases become 211,375 test cases. Below are some statistics:

| Split | Test cases | Customers | Avg. correct answers per case | Max correct answers per case |
|---|---|---|---|---|
| test | 211,375 | 117,186 | 1.64 | 31 |
| val | 234,115 | 129,027 | 1.65 | 28 |

For the cases with more than 12 correct answers, Recall@12 cannot reach 1, even for a perfect method, because only 12 articles are recommended. NDCG@12 is normalised by $\min(\lvert R \rvert, 12)$ and can still reach 1. Since no case has more than 31 correct answers, Recall@100 and Recall@1000 are not affected so these are still suitable choices.

## History

Each test case uses only the customer's purchases from **before the test window starts**, i.e. their train and val purchases, of which the last 50 are kept. All of a customer's test cases use the same history.

A customer with no purchases before the test window still gets their test cases, with an empty history.

## Which articles can be recommended

All 105,542 articles in the catalog can be recommended for every method.

## Metrics

Every method returns a ranked list of articles per test case. As in the Pinterest paper (Fan et al., 2025), which evaluates retrieval with hit rate at 100 and 1000, our main metrics look at the top 100 and top 1000, because a retrieval model's job is to get the right articles into a candidate set that a later ranking stage would order. We also report metrics on the top 12, the size of a final recommendation list (as in the H&M Kaggle competition).

For a test case, let $R$ be the set of correct answers and $\text{rel}_i = 1$ if the article at rank $i$ is in $R$, else $0$. Each metric is computed per test case and then averaged over all test cases.

| Metric | Meaning | Formula |
|---|---|---|
| **Recall@k**, k ∈ {12, 100, 1000} | Share of the correct answers that appear in the top k. With one correct answer this equals the paper's hit rate HR@k | $\dfrac{\sum_{i=1}^{k} \text{rel}_i}{\lvert R \rvert}$ |
| **NDCG@12** | Like Recall@12, but correct answers ranked higher count more | $\dfrac{\sum_{i=1}^{12} \text{rel}_i / \log_2(i+1)}{\sum_{i=1}^{\min(\lvert R \rvert, 12)} 1 / \log_2(i+1)}$ |
| **Trend adherence@k**, k ∈ {12, 100} | Share of the top k that carry the requested trend | $\dfrac{1}{k} \sum_{i=1}^{k} \mathbb{1}[\text{article } i \text{ has the requested trend}]$ |

Recall@100 and Recall@1000 are the main metrics.

For models with several user embeddings (the extended model), an article's score is the maximum over the user's embeddings, as in the paper.

Results are reported overall and per trend.

### Uncertainty

To address noise, each reported metric comes with a 95% confidence interval from 1,000 bootstrap samples, drawn by resampling customers. A method then should only be said to beat another if the confidence interval of their difference excludes 0.

## Validation

The same definitions can be applied to the **val** window for choosing training settings. There, the history is the customer's train purchases only (so before the val window).

## Methods

All methods are scored on exactly the same test cases with the same correct answers. Each method returns a ranked list of $k$ articles per test case ($k = 1000$, from which the top 12 and top 100 are also taken). They differ only in which part of the test case they may use.

Just to be clear, when we say "The requested trend" we mean the test case's trend. An article carries a trend if its `is_<trend>` flag in `article_trend_annotations` is true, so an article can carry several trends. The same rule is used for trend adherence. 

### Simple baselines (no learning)

**Popularity.** 

Rank all articles by how many times they were bought in the 7 days before the evaluated window: 2020-09-02 to 2020-09-08 for the test window, 2020-08-19 to 2020-08-25 for the validation window. Every test case gets the same list. Articles not bought in those 7 days follow, ranked by their purchases in the whole train split.

This uses neither the customer nor the trend, and shows what doing nothing clever achieves.

**Trend popularity.** 

Similar to the method above. Take the popularity ranking and keep only the articles that carry the requested trend, in the same order. Every customer asking for the same trend gets the same list. If fewer than k articles carry the trend, the list is completed with the remaining articles in popularity order.

This uses only the trend, and shows how far the trend alone gets without knowing the customer.

**User-only + trend filter.**

Rank all articles with the trained `user_only` model, then move the articles that carry the requested trend to the front, keeping their order. If fewer than k articles carry the trend, the rest of the list is `user_only`'s ranking of the other articles. This uses the customer and the trend, but combines them by filtering instead of learning. This resembles the "filtered HR" evaluation in the Pinterest paper.

### Trained models

All three use the same two-tower architecture, training data and settings. They differ only in what the user tower receives:

| Model | User tower input |
|---|---|
| `user_only` | the customer's purchase history |
| `trend_only` | the requested trend |
| `cr_baseline` | the purchase history and the requested trend |

Each scores all 105,542 articles by the dot product between the query vector and the article vectors, and returns the k highest.

### Overview

| Method | Use history | Use trend | Result |
|---|---|---|---|
| Popularity | no | no | One list for every test case |
| Trend popularity | no | yes | One list per trend, the same for every customer |
| `trend_only` | no | yes | One learned list per trend, the same for every customer |
| `user_only` | yes | no | One list per customer, the same for all of their test cases |
| User-only + trend filter | yes | as a filter | `user_only`'s list, with articles carrying the requested trend first |
| `cr_baseline` | yes | yes | One list per (customer, trend) |
| `extended_cr` | yes | yes | One list per (customer, trend), scored over K query vectors |

The reason why we do user-only + trend filter is because we want to distinguish between two possibilities.

If `cr_baseline` beats `user_only`, it could be for one of two reasons:

1. **CR learned something**: what Joachim’s kind of denim looks like.
2. **CR just knows the trend**: being told “Denim on denim” already narrows things down to denim articles. Any method given the trend would improve.

The filter baseline also knows the trend, but only filters on it without learning anything. So:

- If CR beats the filter, the reason is 1: CR learned something.
- If it doesn’t, the reason is 2, and simply filtering would be enough.
