import pandas as pd
import os

os.makedirs("data/reports", exist_ok=True)

REPORTS_DIR = "data/reports"
ANNOTATIONS_PATH = "data/processed/article_trend_annotations.csv"


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    df = pd.read_csv(ANNOTATIONS_PATH)
    df["mapping_status"] = df["is_trend_match"].map({True: "Trend Mapped", False: "Baseline"})

    overall = df["mapping_status"].value_counts().rename_axis("Mapping Status").reset_index(name="Article Count")
    overall["Percentage %"] = (overall["Article Count"] / len(df) * 100).round(2)
    overall.to_csv(f"{REPORTS_DIR}/overall_annotation_distribution.csv", index=False)

    by_type = pd.crosstab(df["product_type_name"], df["mapping_status"])
    by_type = by_type.reindex(columns=["Baseline", "Trend Mapped"], fill_value=0)
    by_type["Total"] = by_type.sum(axis=1)
    for col in ["Baseline", "Trend Mapped"]:
        by_type[f"{col} %"] = (by_type[col] / by_type["Total"] * 100).round(2)
    by_type.sort_values("Total", ascending=False).reset_index().to_csv(
        f"{REPORTS_DIR}/product_type_baseline_breakdown.csv", index=False
    )

if __name__ == "__main__":
    main()
