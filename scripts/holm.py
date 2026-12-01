import argparse
import glob
import json
import math
import os


def pvalue(mean, low, high):
    error = (high - low) / (2 * 1.959963984540054)
    return math.erfc(abs(mean) / error / math.sqrt(2)) if error > 0 else 1.0


def holm(raw):
    order = sorted(raw, key=raw.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * raw[name]))
        adjusted[name] = running
    return adjusted


def family(paths):
    records = {os.path.splitext(os.path.basename(path))[0]: json.load(open(path)) for path in paths}
    raw = {name: pvalue(record["gap"]["all"]["mean"], record["gap"]["all"]["low"], record["gap"]["all"]["high"]) for name, record in records.items()}
    adjusted = holm(raw)
    return {name: {"mean": record["gap"]["all"]["mean"], "low": record["gap"]["all"]["low"], "high": record["gap"]["all"]["high"], "p": raw[name], "p_empirical": 2 * min(record["gap"]["all"]["share_not_positive"], 1 - record["gap"]["all"]["share_not_positive"]), "p_holm": adjusted[name], "significant": adjusted[name] < 0.05} for name, record in records.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/yolo")
    parser.add_argument("--out", default="results/yolo/holm.json")
    args = parser.parse_args()
    families = {
        "restoration": sorted(glob.glob(os.path.join(args.results, "rtts10k_bootstrap_*.json")) or glob.glob(os.path.join(args.results, "bootstrap*.json"))) + sorted(glob.glob(os.path.join(args.results, "bdd_bootstrap_*.json"))),
        "enhancement": sorted(glob.glob(os.path.join(args.results, "bdd_enhance_*.json"))),
    }
    json.dump({name: family(paths) for name, paths in families.items()}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
