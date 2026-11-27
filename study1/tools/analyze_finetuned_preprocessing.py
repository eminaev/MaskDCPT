from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "experiments_summary.csv"
OUTPUT_DIR = ROOT / "results" / "finetuning_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = str(Path(__file__).resolve().parents[1] / "weights" / "yolo11s_bdd100k_mixed.pt")

df = pd.read_csv(INPUT)

# Оставляем только fine-tuned YOLO11s
df = df[df["model"] == MODEL].copy()

# Только интересующие нас датасеты и режимы
datasets = ["bdd100k", "rtts", "dawn", "acdc", "coco_road8"]
df = df[
    df["dataset"].isin(datasets)
    & df["preprocessor"].isin(["none", "clahe"])
].copy()

# Если случайно есть дубли старых запусков —
# оставляем последнюю строку.
df = df.drop_duplicates(
    subset=["dataset", "preprocessor", "model"],
    keep="last",
)

needed = [
    "dataset",
    "preprocessor",
    "precision",
    "recall",
    "map50",
    "map50_95",
]

df = df[needed]

# Проверяем полноту матрицы
counts = df.groupby(["dataset", "preprocessor"]).size()

print("\nEXPERIMENT MATRIX")
print(counts.to_string())

expected = len(datasets) * 2
print(f"\nExpected: {expected}")
print(f"Found:    {len(df)}")

if len(df) != expected:
    print("\nWARNING: matrix is incomplete!")
else:
    print("\nAll experiments are present.")

# Превращаем none/clahe в столбцы
wide = df.pivot(
    index="dataset",
    columns="preprocessor",
    values=["precision", "recall", "map50", "map50_95"],
)

wide.columns = [
    f"{metric}_{prep}"
    for metric, prep in wide.columns
]

wide = wide.reset_index()

# Эффект CLAHE относительно NONE
for metric in ["precision", "recall", "map50", "map50_95"]:
    wide[f"delta_{metric}"] = (
        wide[f"{metric}_clahe"]
        - wide[f"{metric}_none"]
    )

    wide[f"relative_{metric}_percent"] = (
        wide[f"delta_{metric}"]
        / wide[f"{metric}_none"]
        * 100
    )

# Более удобный порядок
order = {
    "bdd100k": 0,
    "rtts": 1,
    "dawn": 2,
    "acdc": 3,
    "coco_road8": 4,
}

wide["_order"] = wide["dataset"].map(order)
wide = wide.sort_values("_order").drop(columns="_order")

# Сохраняем полную таблицу
out_full = OUTPUT_DIR / "finetuned_clahe_comparison.csv"
wide.to_csv(out_full, index=False)

# Короткая таблица для статьи
article = wide[
    [
        "dataset",
        "map50_none",
        "map50_clahe",
        "delta_map50",
        "relative_map50_percent",
        "map50_95_none",
        "map50_95_clahe",
        "delta_map50_95",
        "relative_map50_95_percent",
    ]
].copy()

out_article = OUTPUT_DIR / "finetuned_clahe_article.csv"
article.to_csv(out_article, index=False)

print("\n" + "=" * 100)
print("CLAHE EFFECT ON FINE-TUNED YOLO11S")
print("=" * 100)

print(
    article.round(4).to_string(index=False)
)

print("\nAVERAGE EFFECT")
print(
    f"mAP50:    {article['delta_map50'].mean():+.4f} "
    f"({article['relative_map50_percent'].mean():+.2f}%)"
)

print(
    f"mAP50-95: {article['delta_map50_95'].mean():+.4f} "
    f"({article['relative_map50_95_percent'].mean():+.2f}%)"
)

print("\nCLAHE wins:")
print(
    f"mAP50:    {(article['delta_map50'] > 0).sum()}/{len(article)}"
)
print(
    f"mAP50-95: {(article['delta_map50_95'] > 0).sum()}/{len(article)}"
)

print(f"\nSaved:\n{out_full}\n{out_article}")