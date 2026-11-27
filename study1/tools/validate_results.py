from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[MISSING] {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    df = df.dropna(how="all")
    return df


def print_section(title: str):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def validate_real_experiments():
    path = RESULTS / "experiments_summary.csv"
    df = read_csv(path)

    if df.empty:
        return

    df = df.drop_duplicates(
        subset=["dataset", "preprocessor", "model"],
        keep="last",
    )

    print_section("REAL EXPERIMENT BASELINES")

    baselines = df[df["preprocessor"] == "none"].copy()
    baselines = baselines.sort_values(["dataset", "model"])

    print(
        baselines[
            ["dataset", "model", "precision", "recall", "map50", "map50_95"]
        ].to_string(index=False)
    )

    print_section("BEST PREPROCESSOR PER DATASET / MODEL")

    rows = []

    for (dataset, model), group in df.groupby(["dataset", "model"]):
        best = group.sort_values("map50", ascending=False).iloc[0]
        baseline = group[group["preprocessor"] == "none"]

        base_map50 = None
        delta = None

        if not baseline.empty:
            base_map50 = baseline.iloc[0]["map50"]
            delta = best["map50"] - base_map50

        rows.append({
            "dataset": dataset,
            "model": model,
            "best_preprocessor": best["preprocessor"],
            "best_map50": best["map50"],
            "baseline_map50": base_map50,
            "delta_vs_baseline": delta,
        })

    best_df = pd.DataFrame(rows)
    best_df = best_df.sort_values(["dataset", "model"])

    print(best_df.to_string(index=False))

    print_section("SUSPICIOUS REAL EXPERIMENTS")

    suspicious = df[
        (df["map50"] < 0.20)
        | (df["map50_95"] < 0.10)
        | (df["precision"] < 0.20)
        | (df["recall"] < 0.10)
    ].copy()

    if suspicious.empty:
        print("No suspicious rows found.")
    else:
        print(
            suspicious[
                [
                    "dataset",
                    "preprocessor",
                    "model",
                    "precision",
                    "recall",
                    "map50",
                    "map50_95",
                    "run_dir",
                ]
            ].to_string(index=False)
        )

    print_section("DUPLICATES IN REAL EXPERIMENTS")

    duplicates = read_csv(path)
    duplicates = duplicates[
        duplicates.duplicated(
            subset=["dataset", "preprocessor", "model"],
            keep=False,
        )
    ]

    if duplicates.empty:
        print("No duplicates found.")
    else:
        print(
            duplicates[
                ["dataset", "preprocessor", "model", "map50", "map50_95", "run_dir"]
            ].sort_values(["dataset", "model", "preprocessor"]).to_string(index=False)
        )


def validate_generated_corruptions(filename: str):
    path = RESULTS / filename
    df = read_csv(path)

    if df.empty:
        return

    df = df.drop_duplicates(
        subset=["dataset", "corruption", "severity", "model"],
        keep="last",
    )

    print_section(f"GENERATED CORRUPTIONS: {filename}")

    print(
        df[
            ["dataset", "corruption", "severity", "model", "map50", "map50_95"]
        ].sort_values(["dataset", "corruption", "severity"]).to_string(index=False)
    )

    print_section(f"SUSPICIOUS GENERATED CORRUPTIONS: {filename}")

    suspicious = df[
        (df["map50"] < 0.05)
        | (df["map50_95"] < 0.02)
    ]

    if suspicious.empty:
        print("No suspicious rows found.")
    else:
        print(
            suspicious[
                ["dataset", "corruption", "severity", "model", "map50", "map50_95", "run_dir"]
            ].to_string(index=False)
        )


def validate_external_corruptions():
    path = RESULTS / "external_corruptions_summary.csv"
    df = read_csv(path)

    if df.empty:
        return

    df = df.drop_duplicates(
        subset=["dataset", "corruption", "level", "model"],
        keep="last",
    )

    print_section("EXTERNAL CORRUPTIONS")

    print(
        df[
            ["dataset", "corruption", "level", "model", "map50", "map50_95"]
        ].sort_values(["dataset", "corruption", "level"]).to_string(index=False)
    )

    print_section("SUSPICIOUS EXTERNAL CORRUPTIONS")

    suspicious = df[
        (df["map50"] < 0.05)
        | (df["map50_95"] < 0.02)
    ]

    if suspicious.empty:
        print("No suspicious rows found.")
    else:
        print(
            suspicious[
                ["dataset", "corruption", "level", "model", "map50", "map50_95", "run_dir"]
            ].to_string(index=False)
        )

    print_section("DUPLICATES IN EXTERNAL CORRUPTIONS")

    raw = read_csv(path)
    duplicates = raw[
        raw.duplicated(
            subset=["dataset", "corruption", "level", "model"],
            keep=False,
        )
    ]

    if duplicates.empty:
        print("No duplicates found.")
    else:
        print(
            duplicates[
                ["dataset", "corruption", "level", "model", "map50", "map50_95", "run_dir"]
            ].sort_values(["dataset", "corruption", "level"]).to_string(index=False)
        )


def main():
    validate_real_experiments()

    validate_generated_corruptions("coco_corruptions_yolo26s.csv")
    validate_generated_corruptions("acdc_corruptions_yolo26s.csv")

    validate_external_corruptions()


if __name__ == "__main__":
    main()