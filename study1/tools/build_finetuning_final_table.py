from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "experiments_summary.csv"
OUT_DIR = ROOT / "results" / "finetuning_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FT_MODEL = str(Path(__file__).resolve().parents[1] / "weights" / "yolo11s_bdd100k_mixed.pt")

df = pd.read_csv(INPUT)

datasets = ["bdd100k", "rtts", "dawn", "acdc", "coco_road8"]

# --------------------------------------------------
# Pretrained baseline
# --------------------------------------------------

pre = df[
    (df["model"] == "yolo11s.pt")
    & (df["preprocessor"] == "none")
    & (df["dataset"].isin(datasets))
].copy()

# Убираем старые дубли
pre = pre.drop_duplicates(
    subset=["dataset", "model", "preprocessor"],
    keep="last"
)

pre = pre[
    ["dataset", "precision", "recall", "map50", "map50_95"]
].rename(columns={
    "precision": "pretrained_precision",
    "recall": "pretrained_recall",
    "map50": "pretrained_map50",
    "map50_95": "pretrained_map50_95",
})

# --------------------------------------------------
# Fine-tuned, NONE
# --------------------------------------------------

ft_none = df[
    (df["model"] == FT_MODEL)
    & (df["preprocessor"] == "none")
    & (df["dataset"].isin(datasets))
].copy()

ft_none = ft_none.drop_duplicates(
    subset=["dataset", "model", "preprocessor"],
    keep="last"
)

ft_none = ft_none[
    ["dataset", "precision", "recall", "map50", "map50_95"]
].rename(columns={
    "precision": "finetuned_precision",
    "recall": "finetuned_recall",
    "map50": "finetuned_map50",
    "map50_95": "finetuned_map50_95",
})

# --------------------------------------------------
# Fine-tuned + CLAHE
# --------------------------------------------------

ft_clahe = df[
    (df["model"] == FT_MODEL)
    & (df["preprocessor"] == "clahe")
    & (df["dataset"].isin(datasets))
].copy()

ft_clahe = ft_clahe.drop_duplicates(
    subset=["dataset", "model", "preprocessor"],
    keep="last"
)

ft_clahe = ft_clahe[
    ["dataset", "precision", "recall", "map50", "map50_95"]
].rename(columns={
    "precision": "clahe_precision",
    "recall": "clahe_recall",
    "map50": "clahe_map50",
    "map50_95": "clahe_map50_95",
})

# --------------------------------------------------
# Merge
# --------------------------------------------------

result = (
    pre
    .merge(ft_none, on="dataset", how="outer")
    .merge(ft_clahe, on="dataset", how="outer")
)

order = {
    "bdd100k": 0,
    "rtts": 1,
    "dawn": 2,
    "acdc": 3,
    "coco_road8": 4,
}

result["_order"] = result["dataset"].map(order)
result = result.sort_values("_order").drop(columns="_order")

# --------------------------------------------------
# Fine-tuning effect
# --------------------------------------------------

result["ft_delta_map50"] = (
    result["finetuned_map50"]
    - result["pretrained_map50"]
)

result["ft_relative_map50_percent"] = (
    result["ft_delta_map50"]
    / result["pretrained_map50"]
    * 100
)

result["ft_delta_map50_95"] = (
    result["finetuned_map50_95"]
    - result["pretrained_map50_95"]
)

result["ft_relative_map50_95_percent"] = (
    result["ft_delta_map50_95"]
    / result["pretrained_map50_95"]
    * 100
)

# --------------------------------------------------
# CLAHE effect over fine-tuned
# --------------------------------------------------

result["clahe_delta_map50"] = (
    result["clahe_map50"]
    - result["finetuned_map50"]
)

result["clahe_delta_map50_95"] = (
    result["clahe_map50_95"]
    - result["finetuned_map50_95"]
)

# --------------------------------------------------
# Final comparison against original pretrained
# --------------------------------------------------

result["final_delta_map50"] = (
    result["clahe_map50"]
    - result["pretrained_map50"]
)

result["final_relative_map50_percent"] = (
    result["final_delta_map50"]
    / result["pretrained_map50"]
    * 100
)

result["final_delta_map50_95"] = (
    result["clahe_map50_95"]
    - result["pretrained_map50_95"]
)

result["final_relative_map50_95_percent"] = (
    result["final_delta_map50_95"]
    / result["pretrained_map50_95"]
    * 100
)

# --------------------------------------------------
# Article table
# --------------------------------------------------

article = result[[
    "dataset",

    "pretrained_map50",
    "finetuned_map50",
    "clahe_map50",

    "ft_delta_map50",
    "clahe_delta_map50",
    "final_delta_map50",

    "pretrained_map50_95",
    "finetuned_map50_95",
    "clahe_map50_95",

    "ft_delta_map50_95",
    "clahe_delta_map50_95",
    "final_delta_map50_95",
]]

result.to_csv(
    OUT_DIR / "finetuning_final_full.csv",
    index=False
)

article.to_csv(
    OUT_DIR / "finetuning_final_article.csv",
    index=False
)

print("\n" + "=" * 120)
print("FINAL FINE-TUNING COMPARISON")
print("=" * 120)

print(article.round(4).to_string(index=False))

print("\n" + "=" * 120)
print("RELATIVE EFFECT OF FINE-TUNING")
print("=" * 120)

print(
    result[[
        "dataset",
        "ft_relative_map50_percent",
        "ft_relative_map50_95_percent",
        "final_relative_map50_percent",
        "final_relative_map50_95_percent",
    ]]
    .round(2)
    .to_string(index=False)
)

print("\nSaved:")
print(OUT_DIR / "finetuning_final_full.csv")
print(OUT_DIR / "finetuning_final_article.csv")