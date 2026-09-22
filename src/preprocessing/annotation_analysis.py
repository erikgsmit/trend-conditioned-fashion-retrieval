import pandas as pd
import os

os.makedirs("data/reports", exist_ok=True)

ANNOTATIONS_PATH = "data/processed/article_trend_annotations.csv"

df = pd.read_csv(ANNOTATIONS_PATH)

df["primary_trend_name"] = df["primary_trend_name"].fillna("Baseline")

overall_dist = df["primary_trend_name"].apply(lambda x: "Baseline" if x == "Baseline" else "Trend mapped").value_counts().reset_index()
overall_dist.columns = ["Mapping Status", "Article Count"]
overall_dist["Percentage %"] = (overall_dist["Article Count"] / len(df) * 100).round(2)

df["mapping_status"] = df["primary_trend_name"].apply(
    lambda x: "Baseline" if x == "Baseline" else "Trend Mapped"
)

overall_csv_path = "data/reports/overall_annotation_distribution.csv"
overall_dist.to_csv(overall_csv_path, index=False)
print(f"Saved macro summary to: {overall_csv_path}")

cat_summary = (
    df.groupby("product_type_name")["mapping_status"]
    .value_counts()
    .unstack(fill_value=0)
)

cat_breakdown = (
    df.groupby("product_type_name")["mapping_status"]
    .value_counts()
    .unstack(fill_value=0)
    .reset_index()
)

if "Baseline" not in cat_breakdown.columns:
    cat_breakdown["Baseline"] = 0
if "Trend Mapped" not in cat_breakdown.columns:
    cat_breakdown["Trend Mapped"] = 0

cat_breakdown["Total"] = (
    cat_breakdown["Baseline"] + cat_breakdown["Trend Mapped"]
)
cat_breakdown["Baseline %"] = (
    cat_breakdown["Baseline"] / cat_breakdown["Total"] * 100
).round(2)
cat_breakdown["Trend Mapped %"] = (
    cat_breakdown["Trend Mapped"] / cat_breakdown["Total"] * 100
).round(2)

cat_breakdown = cat_breakdown.sort_values(by="Total", ascending=False)

cat_csv_path = "data/reports/product_type_baseline_breakdown.csv"
cat_breakdown.to_csv(cat_csv_path, index=False)
print(f"Saved detailed category breakdown to: {cat_csv_path}")

