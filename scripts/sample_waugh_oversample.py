"""Step 1b of the pipeline: draw a sample of EU product codes (CN8) that oversamples likely AI products.

Most CN8 codes are not AI-related, so a simple random sample holds very few chips or chip-making
machines. This script splits the codes into three strata and draws a fixed share from each:

    W_waugh_flagged     40%  codes whose HS6 (first 6 digits) holds at least one US code that
                             Waugh (2026) rated High
    H_ch84_85_90_other  30%  the other codes of chapters 84, 85 and 90 (machinery, electrical
                             equipment, instruments): near misses and AI products Waugh missed
    R_rest              30%  everything else, so that non-AI products are well represented

US 10-digit codes and EU 8-digit codes share the international HS6, which is how Waugh's labels
are carried over. Waugh's labels only decide how likely a code is to be drawn; they are not
labels for our pipeline. The design is the one used for the reference sample of notebook 01:
with the defaults (n=1000, seed 2026) it draws the same 1,000 codes as its main round.

The output is a CSV with one row per sampled code:

    cn8      the 8-digit code, as text (keeps leading zeros: read it with dtype=str)
    stratum  the stratum it was drawn from
    weight   how many codes of the full list it stands for (codes in stratum / codes drawn
             from the stratum); use it to scale counts and scores back to the full list

Usage (from the repository root):
    python scripts/sample_waugh_oversample.py                  # 1000 codes
    python scripts/sample_waugh_oversample.py --n 500 --seed 7
    python scripts/sample_waugh_oversample.py --exclude outputs/samples/*.csv --out outputs/samples/holdout.csv
                                           # held-out test sample: only codes in none of the listed samples
"""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from sample_random import DEFAULT_CN_FILE, DEFAULT_OUT_DIR, REPO, load_cn8

DEFAULT_WAUGH_FILES = [REPO / "data" / "waugh" / "hs10_classification_final_v3.csv",       # US import codes
                       REPO / "data" / "waugh" / "hs10_classification_exports_final.csv"]  # US export codes
WAUGH_FLAG = "High"
CHAPTERS_H = {"84", "85", "90"}
SHARES = {"W_waugh_flagged": 0.4, "H_ch84_85_90_other": 0.3, "R_rest": 0.3}   # order fixes the draw


def flagged_hs6(waugh_files: list[Path]) -> set[str]:
    """HS6 groups in which at least one US code is rated High by Waugh."""
    frames = [pd.read_csv(f, dtype=str, usecols=["relevance", "hs10_code"]) for f in waugh_files]
    waugh = pd.concat(frames, ignore_index=True).dropna()
    hs10 = waugh.hs10_code.str.strip().str.zfill(10)   # codes of chapters 01-09 lost their leading zero
    if not hs10.str.fullmatch(r"\d{10}").all():
        raise ValueError("Waugh files contain codes that are not 10 digits after padding")
    return set(hs10[waugh.relevance.str.strip() == WAUGH_FLAG].str[:6])


def split_n(n: int, shares: dict[str, float] = SHARES) -> dict[str, int]:
    """Codes per stratum: n times each share, rounded so that the counts add up to n
    (largest remainder; ties go to the stratum listed first)."""
    exact = {s: n * share for s, share in shares.items()}
    counts = {s: int(x) for s, x in exact.items()}
    by_remainder = sorted(shares, key=lambda s: exact[s] - counts[s], reverse=True)
    for s in by_remainder[: n - sum(counts.values())]:
        counts[s] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a sample of CN8 codes that oversamples Waugh-flagged codes.")
    parser.add_argument("--n", type=int, default=1000, help="number of codes to draw (default 1000)")
    parser.add_argument("--seed", type=int, default=2026, help="random seed (default 2026)")
    parser.add_argument("--valid-on", type=date.fromisoformat, default=date(2026, 1, 1),
                        help="sample the codes valid on this date, YYYY-MM-DD (default 2026-01-01)")
    parser.add_argument("--cn-file", type=Path, default=DEFAULT_CN_FILE, help="Eurostat CN.txt")
    parser.add_argument("--waugh-files", type=Path, nargs="+", default=DEFAULT_WAUGH_FILES,
                        help="Waugh's classification CSVs (default: the import and export files in data/waugh)")
    parser.add_argument("--exclude", type=Path, nargs="+", default=[],
                        help="CSV files with a cn8 column (e.g. earlier samples); their codes are never drawn")
    parser.add_argument("--take-all-flagged", action="store_true",
                        help="draw every code of W_waugh_flagged and split the rest of --n over the other strata "
                             "in their usual proportions (for when W is smaller than its 40%% share)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output CSV (default outputs/samples/waugh_oversample_n<N>_seed<SEED>.csv)")
    args = parser.parse_args()

    codes = load_cn8(args.cn_file, args.valid_on)
    if args.exclude:
        excluded = set().union(*(set(pd.read_csv(f, dtype=str).cn8.str.zfill(8)) for f in args.exclude))
        codes = codes[~codes.cn8.isin(excluded)].reset_index(drop=True)
        print(f"excluded {len(excluded):,} codes listed in {len(args.exclude)} files; {len(codes):,} codes left")
    flagged = flagged_hs6(args.waugh_files)
    codes["stratum"] = "R_rest"
    codes.loc[codes.cn8.str[:2].isin(CHAPTERS_H), "stratum"] = "H_ch84_85_90_other"
    codes.loc[codes.cn8.str[:6].isin(flagged), "stratum"] = "W_waugh_flagged"
    in_stratum = codes.stratum.value_counts()

    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.take_all_flagged:
        n_w = int(in_stratum.get("W_waugh_flagged", 0))
        others = {k: v for k, v in SHARES.items() if k != "W_waugh_flagged"}
        rest = split_n(args.n - n_w, {k: v / sum(others.values()) for k, v in others.items()})
        wanted = {"W_waugh_flagged": n_w, **rest}
    else:
        wanted = split_n(args.n)
    too_small = {s: (k, int(in_stratum.get(s, 0))) for s, k in wanted.items() if k > in_stratum.get(s, 0)}
    if too_small:
        detail = ", ".join(f"{s} needs {k} but has {have}" for s, (k, have) in too_small.items())
        largest = min(int(in_stratum.get(s, 0) / share) for s, share in SHARES.items())
        parser.error(f"--n {args.n} is too large for the fixed shares ({detail}); use at most about {largest}")

    parts = [codes[codes.stratum == s].sample(n=k, random_state=args.seed) for s, k in wanted.items()]
    sample = pd.concat(parts).sort_values("cn8", ignore_index=True)
    sample["weight"] = sample.stratum.map(lambda s: in_stratum[s] / wanted[s])

    out = args.out or DEFAULT_OUT_DIR / f"waugh_oversample_n{args.n}_seed{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sample[["cn8", "stratum", "weight"]].to_csv(out, index=False)

    print(f"{len(codes):,} CN8 codes valid on {args.valid_on}; {len(flagged)} HS6 groups have a Waugh {WAUGH_FLAG} code")
    print(f"{'stratum':<20} {'codes':>6} {'drawn':>6} {'weight':>8}")
    for s in SHARES:
        print(f"{s:<20} {in_stratum.get(s, 0):>6} {wanted[s]:>6} {in_stratum.get(s, 0) / wanted[s] if wanted[s] else float('nan'):>8.3f}")
    print(f"wrote {out} ({len(sample)} codes, seed {args.seed})")


if __name__ == "__main__":
    main()
