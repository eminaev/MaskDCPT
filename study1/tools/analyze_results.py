from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "analyzed"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"[SKIP] not found: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    df = df.dropna(how="all")
    return df


def save(df: pd.DataFrame, name: str) -> None:
    path = OUT / name
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def analyze_real_experiments():
    df = read_csv(RESULTS / "experiments_summary.csv")

    if df.empty:
        return

    df = df.drop_duplicates(
        subset=["dataset", "preprocessor", "model"],
        keep="last",
    )

    df = df.sort_values(["dataset", "model", "preprocessor"])

    save(df, "real_experiments_clean.csv")

    rows = []

    for (dataset, model), group in df.groupby(["dataset", "model"]):
        baseline = group[group["preprocessor"] == "none"]

        if baseline.empty:
            continue

        base = baseline.iloc[0]

        for _, row in group.iterrows():
            item = row.to_dict()
            item["delta_map50"] = row["map50"] - base["map50"]
            item["delta_map50_95"] = row["map50_95"] - base["map50_95"]
            item["relative_delta_map50_percent"] = (
                item["delta_map50"] / base["map50"] * 100
                if base["map50"] != 0 else 0
            )
            rows.append(item)

    analyzed = pd.DataFrame(rows)
    analyzed = analyzed.sort_values(
        ["dataset", "model", "map50"],
        ascending=[True, True, False],
    )

    save(analyzed, "real_experiments_analyzed.csv")


def analyze_generated_corruptions(filename: str, clean_baseline: dict, out_name: str):
    df = read_csv(RESULTS / filename)

    if df.empty:
        return

    df = df.drop_duplicates(
        subset=["dataset", "corruption", "severity", "model"],
        keep="last",
    )

    rows = []

    for _, row in df.iterrows():
        dataset = row["dataset"]
        base_map50 = clean_baseline.get(dataset)

        item = row.to_dict()

        if base_map50 is not None:
            item["delta_map50"] = row["map50"] - base_map50
            item["relative_drop_map50_percent"] = (
                (base_map50 - row["map50"]) / base_map50 * 100
                if base_map50 != 0 else 0
            )
        else:
            item["delta_map50"] = None
            item["relative_drop_map50_percent"] = None

        rows.append(item)

    analyzed = pd.DataFrame(rows)
    analyzed = analyzed.sort_values(["dataset", "corruption", "severity"])

    save(analyzed, out_name)


def analyze_external_corruptions(clean_baseline: dict):
    df = read_csv(RESULTS / "external_corruptions_summary.csv")

    if df.empty:
        return

    df = df.drop_duplicates(
        subset=["dataset", "corruption", "level", "model"],
        keep="last",
    )

    rows = []

    for _, row in df.iterrows():
        dataset = row["dataset"]

        if dataset == "coco_c":
            base_key = "coco"
        elif dataset == "bdd100k_c":
            base_key = "bdd100k"
        else:
            base_key = dataset

        base_map50 = clean_baseline.get(base_key)

        item = row.to_dict()

        if base_map50 is not None:
            item["delta_map50"] = row["map50"] - base_map50
            item["relative_drop_map50_percent"] = (
                (base_map50 - row["map50"]) / base_map50 * 100
                if base_map50 != 0 else 0
            )
        else:
            item["delta_map50"] = None
            item["relative_drop_map50_percent"] = None

        rows.append(item)

    analyzed = pd.DataFrame(rows)
    analyzed = analyzed.sort_values(["dataset", "corruption", "level"])

    save(analyzed, "external_corruptions_analyzed.csv")


def get_clean_baselines() -> dict:
    df = read_csv(RESULTS / "experiments_summary.csv")

    if df.empty:
        return {}

    df = df.drop_duplicates(
        subset=["dataset", "preprocessor", "model"],
        keep="last",
    )

    baselines = {}

    for _, row in df.iterrows():
        if row["preprocessor"] == "none" and row["model"] == "yolo26s.pt":
            baselines[row["dataset"]] = row["map50"]

    return baselines


def main():
    analyze_real_experiments()

    clean_baseline = get_clean_baselines()

    print("\nClean baselines:")
    for dataset, value in clean_baseline.items():
        print(f"{dataset}: {value:.4f}")

    analyze_generated_corruptions(
        filename="coco_corruptions_yolo26s.csv",
        clean_baseline=clean_baseline,
        out_name="coco_generated_corruptions_analyzed.csv",
    )

    analyze_generated_corruptions(
        filename="acdc_corruptions_yolo26s.csv",
        clean_baseline=clean_baseline,
        out_name="acdc_generated_corruptions_analyzed.csv",
    )

    analyze_external_corruptions(clean_baseline)


if __name__ == "__main__":
    main()