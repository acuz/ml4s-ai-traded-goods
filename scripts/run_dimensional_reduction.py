"""
PCA Dimensionality Reduction Evaluation

Purpose:
Evaluates the effect of PCA dimensionality reduction on the
performance of MiniLM and BGE embeddings by comparing the
original embeddings with different numbers of retained components.

The script:
    - Aligns embeddings with labelled CN8 codes and creates HS4-grouped CV folds.
    - Calculates PCA explained variance.
    - Evaluates each dimensionality using cross-validation.
    - Compares PCA configurations against their original baselines
        using paired bootstrap tests.

Output:
Creates an output directory containing:
- pca_minilm_256.csv, pca_bge_256.csv and pca_bge_512.csv:
  Evaluation metrics for each PCA configuration.
- bootstrap_*.csv: Paired bootstrap comparison results,
  including performance differences and confidence intervals.
- pca_comparison.csv: Combined evaluation results across models.

Results are also printed directly in the terminal.

Usage (from the repository root):
    To specify PCA components, cross-validation folds and bootstrap
    resamples:

    python scripts/run_dimensional_reduction.py      --labels outputs/labels/waugh_oversample_n1000_seed2026__codebook_v5/labels.csv --codes src/outputs/embeddings/waugh_oversample_codebook_v5/embedding_codes.csv \
    --minilm src/outputs/embeddings/waugh_oversample_codebook_v5/minilm_256.npy \
    --bge256 src/outputs/embeddings/waugh_oversample_codebook_v5/bge_256.npy --bge512 src/outputs/embeddings/waugh_oversample_codebook_v5/bge_512.npy \
    --dimensions 128 64 32 16 \
    --folds 5 \
    --seed 0 \
    --bootstrap 300 \
    --output src/outputs/pca/waugh_oversample_codebook_v5
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

from dimensionality_reduction import (
    evaluate_dimensionality,
    explained_variance,
)
from helper import paired_diff


def parse_args():

    parser = argparse.ArgumentParser(
        description="Evaluate PCA dimensionality reduction "
                    "for MiniLM and BGE embeddings."
    )
    parser.add_argument( "--labels",required=True, help="Path to the codebook label.csv.")
    parser.add_argument( "--codes", required=True,help="Path to embedding_codes.csv.")
    parser.add_argument("--minilm", required=True, help="Path to MiniLM embeddings (.npy).")
    parser.add_argument("--bge512",required=True,help="Path to BGE 512 embeddings (.npy).")
    parser.add_argument("--bge256",required=True,help="Path to BGE 256 embeddings (.npy).")
    parser.add_argument( "--dimensions", nargs="+", type=int, default=[256, 128, 64, 32, 16], help="PCA dimensions to evaluate.")
    parser.add_argument( "--folds", type=int,default=5)
    parser.add_argument( "--seed", type=int, default=42 )
    parser.add_argument(  "--bootstrap", type=int, default=300 )
    parser.add_argument( "--output", default="results", help="Output directory.")

    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(
        args.labels,
        dtype={"cn8": str}
    )
    codes = pd.read_csv(args.codes,dtype={"cn8": str})

   
    # Find the positions of labelled codes in the embedding matrix
    code_positions = pd.Series(np.arange(len(codes)),index=codes["cn8"])

    # Keep only codes that have labels, preserving embedding order
    common_codes = codes[ codes["cn8"].isin(labels["cn8"])].copy()

    ref = common_codes.merge(labels, on="cn8", how="left",validate="one_to_one" )

    print(f"Codes with embeddings: {len(codes)}")
    print(f"Codes with labels: {len(labels)}")
    print(f"Codes retained for PCA: {len(ref)}")
    ref["hs4"] = ref["cn8"].str[:4]

    ref = ref.dropna(subset=["label", "category", "level", "hs4"]).copy()

    ref["label"] = ref["label"].astype(str)
    ref["category"] = pd.to_numeric(ref["category"])
    ref["level"] = ref["level"].astype(str)
    ref = ref.reset_index(drop=True)

    print("Labels:", ref["label"].value_counts())
    splitter = StratifiedGroupKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.seed
    )

    ref["fold"] = -1

    for k, (_, test_idx) in enumerate(
        splitter.split(
            ref,
            y=ref["label"],
            groups=ref["hs4"]
        )
    ):
        ref.loc[ref.index[test_idx], "fold"] = k

    print("Reference data prepared:", ref.shape)
    print(ref[["cn8", "label", "category", "level", "fold"]].head())

    positions = code_positions.loc[ref["cn8"]].to_numpy()
    models = {
        "MiniLM_256": np.load(args.minilm)[positions],
        "BGE_256": np.load(args.bge256)[positions],
        "BGE_512": np.load(args.bge512)[positions],
    }

    all_results = {}

    for model_name, X in models.items():
        print(f"\n===== {model_name} =====")
        print(f"Initial dimension: {X.shape[1]}")
        # Explained variance
        variance = explained_variance(X, seed=args.seed)

        print("\nExplained variance:")
        print(variance)

        # PCA evaluation
        evaluations, results, chosen_C = evaluate_dimensionality( X=X,ref=ref,dimensions=args.dimensions, n_folds=args.folds,seed=args.seed)
        all_results[model_name] = {
            "evaluations": evaluations,
            "scores": results,
            "chosen_C": chosen_C,
        }

        results.to_csv( f"{args.output}/pca_{model_name.lower()}.csv")

        for n in args.dimensions:
            if n >= X.shape[1]:
                continue
            print(f"\n{n} components vs baseline:")
            diff = paired_diff(evaluations[None],evaluations[n],n=args.bootstrap, seed=args.seed,)
            print(diff.round(3))
            diff.to_csv(output_dir / f"bootstrap_{model_name.lower()}_{n}.csv")


    comparison = pd.concat(
        {
            name: data["scores"]
            for name, data in all_results.items()
        },
        names=["model", "components"],)

    print("\n===== Final Comparaison =====")
    print(comparison.round(3))

    comparison.to_csv(f"{args.output}/pca_comparison.csv")


if __name__ == "__main__":
    main()
