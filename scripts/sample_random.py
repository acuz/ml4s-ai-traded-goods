"""Step 1a of the pipeline: draw a simple random sample of EU product codes (CN8).

Every CN8 code valid on --valid-on has the same chance of being drawn. The output is a CSV
with one row per sampled code:

    cn8     the 8-digit code, as text (keeps leading zeros: read it with dtype=str)
    weight  how many codes of the full list each sampled code stands for (codes in list / n)

Usage (from the repository root):
    python scripts/sample_random.py                  # 1000 codes
    python scripts/sample_random.py --n 500 --seed 7
"""
import argparse
from datetime import date, datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CN_FILE = REPO / "data" / "eurostat" / "CN.txt"
DEFAULT_OUT_DIR = REPO / "outputs" / "samples"


def load_cn8(cn_file: Path, valid_on: date) -> pd.DataFrame:
    """CN8 codes valid on a date, sorted by code.

    CN.txt is tab-separated without a header: code, valid_from, valid_to, description, with
    dates as DD/MM/YYYY. Codes with letters (e.g. ending in XX or SS) hold confidential or
    unallocated trade, not products, and are left out.
    """
    codes = []
    with open(cn_file, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            code, valid_from, valid_to = parts[0], parts[1], parts[2]
            if len(code) != 8 or not code.isdigit():
                continue
            start = datetime.strptime(valid_from, "%d/%m/%Y").date()
            end = datetime.strptime(valid_to, "%d/%m/%Y").date()
            if start <= valid_on <= end:
                codes.append(code)
    if len(codes) != len(set(codes)):
        raise ValueError(f"{cn_file} lists some CN8 codes twice for {valid_on}")
    return pd.DataFrame({"cn8": sorted(codes)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a simple random sample of CN8 codes.")
    parser.add_argument("--n", type=int, default=1000, help="number of codes to draw (default 1000)")
    parser.add_argument("--seed", type=int, default=2026, help="random seed (default 2026)")
    parser.add_argument("--valid-on", type=date.fromisoformat, default=date(2026, 1, 1),
                        help="sample the codes valid on this date, YYYY-MM-DD (default 2026-01-01)")
    parser.add_argument("--cn-file", type=Path, default=DEFAULT_CN_FILE, help="Eurostat CN.txt")
    parser.add_argument("--out", type=Path, default=None,
                        help="output CSV (default outputs/samples/random_n<N>_seed<SEED>.csv)")
    args = parser.parse_args()

    codes = load_cn8(args.cn_file, args.valid_on)
    if not 1 <= args.n <= len(codes):
        parser.error(f"--n must be between 1 and {len(codes)} (the number of CN8 codes valid on {args.valid_on})")

    sample = codes.sample(n=args.n, random_state=args.seed).sort_values("cn8", ignore_index=True)
    sample["weight"] = len(codes) / args.n

    out = args.out or DEFAULT_OUT_DIR / f"random_n{args.n}_seed{args.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    print(f"{len(codes):,} CN8 codes valid on {args.valid_on}; drew {args.n} at random (seed {args.seed})")
    print(f"each code stands for {len(codes) / args.n:.4f} codes of the full list")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
