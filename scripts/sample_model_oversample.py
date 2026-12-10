"""Step 1c of the pipeline: draw a sample that oversamples the codes a trained classifier calls AI.

Same design as sample_waugh_oversample.py, but the 40% stratum comes from our own predictions
(labels_all_codes.csv from train_logistic.py --mode predict) instead of Waugh's ratings:

    M_model_flagged     40%  --target ai:   codes predicted AI-related (level other than None)
                             --target core: the --top-k codes with the highest predicted
                             probability of core AI (Major or Dedicated)
    H_ch84_85_90_other  30%  the other codes of chapters 84, 85 and 90
    R_rest              30%  everything else

Codes already in earlier samples may be drawn again. The output has the same columns as the
other samplers (cn8, stratum, weight; weight = codes in stratum / codes drawn from it).

Usage (from the repository root):
    python scripts/sample_model_oversample.py --target ai \\
        --predictions outputs/predictions/<run>/labels_all_codes.csv --out outputs/samples/<name>.csv
    python scripts/sample_model_oversample.py --target core --top-k 800 --predictions ... --out ...
"""
import argparse
from pathlib import Path

import pandas as pd

from sample_random import DEFAULT_OUT_DIR

CHAPTERS_H = {"84", "85", "90"}
SHARES = {"M_model_flagged": 0.4, "H_ch84_85_90_other": 0.3, "R_rest": 0.3}   # order fixes the draw


def split_n(n: int) -> dict[str, int]:
    """Codes per stratum, rounded by largest remainder so the counts add up to n."""
    exact = {s: n * share for s, share in SHARES.items()}
    counts = {s: int(x) for s, x in exact.items()}
    for s in sorted(SHARES, key=lambda s: exact[s] - counts[s], reverse=True)[: n - sum(counts.values())]:
        counts[s] += 1
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description="Draw a sample of CN8 codes that oversamples model-predicted AI codes.")
    p.add_argument("--predictions", type=Path, required=True, help="labels_all_codes.csv from train_logistic.py --mode predict")
    p.add_argument("--target", choices=["ai", "core"], required=True,
                   help="ai: flag codes predicted AI-related; core: flag the --top-k codes by p_core")
    p.add_argument("--top-k", type=int, default=800, help="--target core: size of the flagged stratum (default 800)")
    p.add_argument("--n", type=int, default=1000, help="number of codes to draw (default 1000)")
    p.add_argument("--seed", type=int, default=2026, help="random seed (default 2026)")
    p.add_argument("--out", type=Path, required=True, help="output CSV")
    args = p.parse_args()

    codes = pd.read_csv(args.predictions, dtype={"cn8": str, "level": str}, keep_default_na=False)
    codes["p_core"] = codes.p_core.astype(float)
    if args.target == "ai":
        flagged = codes.level != "None"
    else:
        top = codes.sort_values(["p_core", "cn8"], ascending=[False, True]).head(args.top_k)
        flagged = codes.cn8.isin(top.cn8)
        print(f"top {args.top_k} by p_core: p_core >= {top.p_core.min():.4f}")
    codes["stratum"] = "R_rest"
    codes.loc[codes.cn8.str[:2].isin(CHAPTERS_H), "stratum"] = "H_ch84_85_90_other"
    codes.loc[flagged, "stratum"] = "M_model_flagged"
    in_stratum = codes.stratum.value_counts()

    wanted = split_n(args.n)
    for s, k in wanted.items():
        if k > in_stratum.get(s, 0):
            p.error(f"{s} needs {k} codes but has {in_stratum.get(s, 0)}")
    parts = [codes[codes.stratum == s].sample(n=k, random_state=args.seed) for s, k in wanted.items()]
    sample = pd.concat(parts).sort_values("cn8", ignore_index=True)
    sample["weight"] = sample.stratum.map(lambda s: in_stratum[s] / wanted[s])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample[["cn8", "stratum", "weight"]].to_csv(args.out, index=False)
    print(f"{len(codes):,} codes; predictions from {args.predictions.parent.name}")
    print(f"{'stratum':<20} {'codes':>6} {'drawn':>6} {'weight':>8}")
    for s in SHARES:
        print(f"{s:<20} {in_stratum.get(s, 0):>6} {wanted[s]:>6} {in_stratum.get(s, 0) / wanted[s]:>8.3f}")
    print(f"wrote {args.out} ({len(sample)} codes, seed {args.seed})")


if __name__ == "__main__":
    main()
