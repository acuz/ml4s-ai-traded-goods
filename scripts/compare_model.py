"""
Paired Bootstrap Comparison of Two Embedding Models

Compares the performance of two embedding models to determine
whether the observed differences are statistically significant
or could be due to sampling variability.

This script:
- Compares two models using a paired bootstrap test.
- Resamples HS4 headings to estimate performance differences.
- Calculates 95% confidence intervals and statistical significance.

Output:
Prints the comparison results directly in the terminal.
No files are generated or saved.

Interpretation:
Differences are calculated as Model B - Model A.
A positive difference advantage Model B; a negative difference
advantage Model A. A confidence interval excluding zero indicates
a statistically significant difference.

Usage (from the repository root):  
    python scripts/compare_model.py outputs/logistic/bge-ai-corpus_tokdefault_seed0_random_n1000_seed2026__codebook_v3/oof_predictions.csv outputs/logistic/all-MiniLM-L6-v2_tokdefault_seed0_random_n1000_seed2026__codebook_v3/oof_predictions.csv 

    To specify the number of bootstrap resamples (default: 1000):
        python scripts/compare_model.py outputs/logistic/bge-ai-corpus_tokdefault_seed0_random_n1000_seed2026__codebook_v3/oof_predictions.csv outputs/logistic/all-MiniLM-L6-v2_tokdefault_seed0_random_n1000_seed2026__codebook_v3/oof_predictions.csv --n 10

"""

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