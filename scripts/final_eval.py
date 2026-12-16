"""Final step: score one frozen setup on a held-out test sample that no earlier choice has seen.

The category and level heads (helper.py) are trained on the pooled reference labels of the training
samples (a code labelled in several samples keeps the label of the first file given) and predict
the held-out codes. The script stops if a test code is also a training code.

Scores, each with a 95% interval from 1,000 bootstrap draws of HS4 headings:
    AI F1               AI-related (any label other than 7-None) vs not
    core-AI F1          Major or Dedicated vs the rest
    category macro F1   over the 7 categories
    exact label         share of codes with the same category and level as Opus
"unweighted" treats the test codes as they were drawn; "weighted" uses the sample weights, so it
estimates the scores on all codes the test sample was drawn from (the codes not labelled before).

Output folder (default outputs/final_eval/<embeddings>__<test folder>/): scores.csv, predictions.csv, run.json

Usage (from the repository root):
    python scripts/final_eval.py --embeddings outputs/embeddings/bge-base-en-v1.5_tokdefault \\
        --train-labels outputs/labels/*_n1000_seed2026__codebook_v5/labels.csv \\
        --test-labels outputs/labels/holdout_n900_seed2026__codebook_v5/labels.csv
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from helper import CATEGORIES, N_BOOT, SEED, combine, fit_heads, head_probs, load_references, set_seed  # noqa: E402
from train_logistic import load_embeddings  # noqa: E402

CORE = ["Major", "Dedicated"]


def scores(ev: pd.DataFrame, w) -> dict:
    return {
        "AI F1": f1_score(ev.label != "7-None", ev.q_label != "7-None", sample_weight=w, zero_division=0),
        "core-AI F1": f1_score(ev.level.isin(CORE), ev.q_level.isin(CORE), sample_weight=w, zero_division=0),
        "category macro F1": f1_score(ev.category, ev.q_category, labels=list(CATEGORIES), average="macro",
                                      sample_weight=w, zero_division=0),
        "exact label": float(np.average(ev.label == ev.q_label, weights=w)),
    }


def with_intervals(ev: pd.DataFrame, weighted: bool) -> pd.DataFrame:
    w = lambda d: d.weight.values if weighted else None  # noqa: E731
    point = scores(ev, w(ev))
    rng = np.random.default_rng(SEED)
    groups = [g for _, g in ev.groupby("hs4")]
    draws = []
    for _ in range(N_BOOT):
        b = pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        draws.append(scores(b, w(b)))
    draws = pd.DataFrame(draws)
    return pd.DataFrame({"score": point, "interval low": draws.quantile(0.025), "interval high": draws.quantile(0.975)})


def main() -> None:
    p = argparse.ArgumentParser(description="Train on pooled reference labels and score a held-out test sample once.")
    p.add_argument("--embeddings", type=Path, required=True, help="folder written by embed_codes.py")
    p.add_argument("--train-labels", type=Path, nargs="+", required=True, help="labels.csv files to train on (pooled)")
    p.add_argument("--test-labels", type=Path, required=True, help="labels.csv of the held-out test sample")
    p.add_argument("--out", type=Path, default=None, help="output folder (default outputs/final_eval/<embeddings>__<test>)")
    args = p.parse_args()

    set_seed(0)
    X, codes, emb = load_embeddings(args.embeddings)
    row_of = pd.Series(np.arange(len(codes)), index=codes.cn8)
    train = pd.concat([load_references(f, codes)[0] for f in args.train_labels]).drop_duplicates("cn8").reset_index(drop=True)
    test, test_sha = load_references(args.test_labels, codes)
    overlap = set(train.cn8) & set(test.cn8)
    if overlap:
        sys.exit(f"error: {len(overlap)} test codes are also training codes, e.g. {sorted(overlap)[:5]}")
    print(f"train: {len(train):,} codes from {len(args.train_labels)} files; test: {len(test):,} codes")

    heads = fit_heads(X[row_of[train.cn8].values], train)
    pred = combine(*head_probs(heads, X[row_of[test.cn8].values]))
    ev = test[["cn8", "description", "hs4", "weight", "label", "category", "level"]].join(
        pred[["label", "category", "level", "confidence", "p_core"]].add_prefix("q_"))
    ev["weight"] = ev.weight.astype(float)
    ev["q_category"] = ev.q_category.astype(int)

    table = pd.concat({"unweighted": with_intervals(ev, False), "weighted": with_intervals(ev, True)})
    print(f"test codes AI-related: {(ev.label != '7-None').sum()}, core AI: {ev.level.isin(CORE).sum()}")
    print(table.round(3).to_string())

    out = args.out or REPO / "outputs" / "final_eval" / f"{args.embeddings.name}__{args.test_labels.parent.name}"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "scores.csv")
    ev.to_csv(out / "predictions.csv", index=False)
    (out / "run.json").write_text(json.dumps({
        "embeddings": str(args.embeddings), "model": emb["model"], "train_labels": [str(f) for f in args.train_labels],
        "train_codes": len(train), "test_labels": str(args.test_labels), "test_sha256": test_sha, "test_codes": len(test),
        "C": {"category": float(heads["category"].C), "level": float(heads["level"].C)},
        "date": datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
