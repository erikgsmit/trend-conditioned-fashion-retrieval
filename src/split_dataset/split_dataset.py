import csv
import json
import os

import pandas as pd


def load_transactions(path):
    columns = [
        "t_dat", "customer_id", "article_id",
        "primary_trend_id", "is_trend_match",
    ]
    df = pd.read_csv(
        path,
        usecols=columns,
        parse_dates=["t_dat"],
        dtype={
            "customer_id": "string",
            "article_id": "string",
            "primary_trend_id": "string",
            "is_trend_match": bool,
        },
    )
    df["t_dat"] = df["t_dat"].dt.normalize()
    return df.sort_values(["customer_id", "t_dat"], kind="stable")


def get_split_dates(df, validation_days=14, test_days=14):
    """Use calendar windows ending at the last observed purchase date."""
    test_start = df["t_dat"].max() - pd.Timedelta(days=test_days - 1)
    validation_start = test_start - pd.Timedelta(days=validation_days)
    if df["t_dat"].min() >= validation_start:
        raise ValueError("Not enough dates; shorten the validation/test windows.")
    return validation_start, test_start


def write_targets(writer, targets, history):
    """Keep matched targets, including customers with empty histories."""
    encoded_history = json.dumps(history)
    count = 0
    for row in targets.itertuples(index=False):
        if row.is_trend_match:
            writer.writerow([
                row.customer_id,
                row.t_dat.strftime("%Y-%m-%d"),
                encoded_history,
                row.primary_trend_id,
                row.article_id,
            ])
            count += 1
    return count


def prepare_training_data(input_path, output_dir, max_history=20,
                          validation_days=14, test_days=14):
    if min(max_history, validation_days, test_days) < 1:
        raise ValueError("History length and evaluation windows must be positive.")
    df = load_transactions(input_path)
    validation_start, test_start = get_split_dates(
        df, validation_days, test_days
    )
    os.makedirs(output_dir, exist_ok=True)
    counts = {"train": 0, "validation": 0, "test": 0}
    header = ["customer_id", "target_date", "history_article_ids",
              "trend_id", "target_article_id"]

    train_path = os.path.join(output_dir, "train_examples.csv")
    validation_path = os.path.join(output_dir, "validation_examples.csv")
    test_path = os.path.join(output_dir, "test_examples.csv")

    # Open all three output files; the with block closes them automatically.
    with open(train_path, "w", newline="", encoding="utf-8") as train_file, \
         open(validation_path, "w", newline="", encoding="utf-8") as validation_file, \
         open(test_path, "w", newline="", encoding="utf-8") as test_file:

        train_writer = csv.writer(train_file)
        validation_writer = csv.writer(validation_file)
        test_writer = csv.writer(test_file)

        train_writer.writerow(header)
        validation_writer.writerow(header)
        test_writer.writerow(header)

        # Work customer by customer; do not build all example histories in RAM.
        for _, purchases in df.groupby("customer_id", sort=False):
            train = purchases[purchases["t_dat"] < validation_start]
            validation = purchases[
                (purchases["t_dat"] >= validation_start)
                & (purchases["t_dat"] < test_start)
            ]
            test = purchases[purchases["t_dat"] >= test_start]

            history = []
            for _, same_day in train.groupby("t_dat", sort=True):
                # Write targets BEFORE adding any purchases from this day.
                counts["train"] += write_targets(
                    train_writer, same_day, history
                )
                # Include unmatched purchases too: they still reveal preferences.
                history.extend(same_day["article_id"].tolist())
                # Slicing keeps only the most recent max_history purchases.
                history = history[-max_history:]

            # Every validation target sees the same pre-validation history.
            counts["validation"] += write_targets(
                validation_writer, validation, history
            )

            # Validation purchases are past events at the beginning of testing.
            history.extend(validation["article_id"].tolist())
            history = history[-max_history:]
            counts["test"] += write_targets(test_writer, test, history)

    metadata = {
        "validation_start": validation_start.strftime("%Y-%m-%d"),
        "test_start": test_start.strftime("%Y-%m-%d"),
        "last_date": df["t_dat"].max().strftime("%Y-%m-%d"),
        "max_history": max_history,
        "example_counts": counts,
        "target_policy": "Matched primary trends only; positive examples only.",
        "history_policy": "All purchases, including unmatched; last N events.",
        "training_history": "Strictly before each target date.",
        "validation_history": "Frozen before validation_start.",
        "test_history": "Frozen before test_start.",
        "empty_histories": "Retained; training code must support an empty history.",
        "same_day_order": "CSV order retained within a day; not a known time order.",
    }
    metadata_path = os.path.join(output_dir, "split_info.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print(json.dumps(metadata, indent=2))
    for split, count in counts.items():
        if count == 0:
            print(f"Warning: {split} contains no matched target examples.")
    return metadata


def main():
    # Change your paths and settings here before running the script.
    INPUT_PATH = "data/processed/trend_conditioned_transactions.csv"
    OUTPUT_DIR = "data/processed/training"
    MAX_HISTORY = 20
    VALIDATION_DAYS = 14
    TEST_DAYS = 14

    prepare_training_data(
        INPUT_PATH,
        OUTPUT_DIR,
        max_history=MAX_HISTORY,
        validation_days=VALIDATION_DAYS,
        test_days=TEST_DAYS,
    )


if __name__ == "__main__":
    main()
