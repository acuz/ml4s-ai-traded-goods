import argparse
import pandas as pd
from pathlib import Path
from helper import paired_diff

p = argparse.ArgumentParser()
p.add_argument("a", type=Path, help="oof_predictions.csv of the baseline model (e.g. MiniLM)")
p.add_argument("b", type=Path, help="oof_predictions.csv of the model to test (e.g. bge-base)")
p.add_argument("--n", type=int, default=1000)
args = p.parse_args()

read = lambda f: pd.read_csv(f, dtype={"cn8": str, "hs4": str}, keep_default_na=False, na_values=[""])
ev_a, ev_b = read(args.a), read(args.b)
assert (ev_a.cn8.values == ev_b.cn8.values).all(), "the two files do not cover the same codes in the same order"

print(paired_diff(ev_a, ev_b, n=args.n).round(3).to_string()) 