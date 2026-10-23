-- Builds the BigQuery table transactions_labeled: every H&M purchase with its
-- trend condition and its train/val/test split (Deliverable 2).
--
-- Run with:  python -m src.build_transactions_labeled

CREATE OR REPLACE TABLE `{transactions_labeled}` AS

WITH purchases AS (
  -- Delete duplicates
  SELECT DISTINCT t_dat, customer_id, article_id
  FROM `{transactions_train}`
),

last_day AS (
  SELECT MAX(t_dat) AS d
  FROM purchases
)

SELECT
  p.t_dat,
  p.customer_id,
  p.article_id,
  IF(a.is_trend_match, a.primary_trend_id, 'NO_TREND') AS condition,
  -- the last 14 days are test, the 14 days before that val, the rest train.
  CASE
    WHEN p.t_dat > DATE_SUB(l.d, INTERVAL 14 DAY) THEN 'test'
    WHEN p.t_dat > DATE_SUB(l.d, INTERVAL 28 DAY) THEN 'val'
    ELSE 'train'
  END AS split
FROM purchases AS p
CROSS JOIN last_day AS l
LEFT JOIN `{article_trend_annotations}` AS a
  USING (article_id)
