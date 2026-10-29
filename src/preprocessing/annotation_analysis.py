"""
Summarise the trend annotation: how many articles got a trend label, overall
and per product type.

Reads the BigQuery table `article_trend_annotations` and writes two CSVs to
gs://<our_bucket>/results/annotation_analysis/. Run from the repo root:

    python -m src.preprocessing.annotation_analysis
"""

import pandas as pd

from src.gcp import GCPConfig

ANNOTATIONS_TABLE = "article_trend_annotations"
RESULTS_FOLDER = "annotation_analysis"


def main():
    cfg = GCPConfig.from_yaml()
    df = cfg.read_table(
        ANNOTATIONS_TABLE, columns=["article_id", "product_type_name", "is_trend_match"]
    )
    df["mapping_status"] = df["is_trend_match"].map(
        {True: "Trend Mapped", False: "Baseline"}
    )

    overall = (
        df["mapping_status"]
        .value_counts()
        .rename_axis("Mapping Status")
        .reset_index(name="Article Count")
    )
    overall["Percentage %"] = (overall["Article Count"] / len(df) * 100).round(2)

    by_type = pd.crosstab(df["product_type_name"], df["mapping_status"])
    by_type = by_type.reindex(columns=["Baseline", "Trend Mapped"], fill_value=0)
    by_type["Total"] = by_type.sum(axis=1)
    for col in ["Baseline", "Trend Mapped"]:
        by_type[f"{col} %"] = (by_type[col] / by_type["Total"] * 100).round(2)
    by_type = by_type.sort_values("Total", ascending=False).reset_index()

    print(overall.to_string(index=False))
    print("\nSaved:")
    for name, report in [
        ("overall_annotation_distribution", overall),
        ("product_type_baseline_breakdown", by_type),
    ]:
        uri = cfg.uri("results", RESULTS_FOLDER, f"{name}.csv")
        with cfg.open(uri, "w") as f:
            report.to_csv(f, index=False)
        print(f"  - {uri}")


if __name__ == "__main__":
    main()
