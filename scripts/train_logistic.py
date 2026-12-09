"""Step 4 of the pipeline: train the logistic regressions on embeddings from embed_codes.py.

Two multinomial logistic regressions are trained on the labelled reference codes: one for the
category (7 classes) and one for the level (4 classes). Each code gets the valid category-level
pair with the highest product of the two probabilities. The regularisation strength C is chosen
by an inner 3-fold split grouped by HS4 heading. All of this is in helper.py.

Two modes:
    evaluate  (default) 5-fold cross-validation, each fold holding out whole HS4 headings; every
              reference code gets an out-of-fold prediction, scored against the reference labels
              -> scores.csv (with bootstrap intervals), oof_predictions.csv, chosen_C.csv, fold_table.csv
    predict   fit on all reference codes and label every CN8 code
              -> labels_all_codes.csv, heads.pkl (or, with --code, print the labels of those codes)

Output folder (default src/outputs/script_run/<embeddings folder>_seed<seed>_<reference folder>/),
e.g. all-MiniLM-L6-v2_tokdefault_seed0_random_n1000_seed2026__codebook_v3

Usage (from the repository root):
    python scripts/train_logistic.py --embeddings outputs/embeddings/all-MiniLM-L6-v2_tokdefault \\
        --ref-file outputs/labels/random_n1000_seed2026__codebook_v3/labels.csv
    python scripts/train_logistic.py --embeddings ... --ref-file ... --mode predict
    python scripts/train_logistic.py --embeddings ... --ref-file ... --mode predict --code 84862000 85423119
"""
import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from helper import (fit_heads, label_all, load_references, make_folds, out_of_fold,  # noqa: E402
                    score_oof, set_seed)

DEFAULT_OUT_ROOT = REPO / "src" / "outputs" / "script_run"


def load_embeddings(folder: Path) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """The matrix, the codes in the same row order, and the embedding run's settings."""
    files = [folder / f for f in ("embeddings.npy", "codes.csv", "run.json")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise ValueError("missing " + ", ".join(missing) + " (create them with scripts/embed_codes.py)")
    X = np.load(files[0])
    codes = pd.read_csv(files[1], dtype=str, keep_default_na=False)
    info = json.loads(files[2].read_text())
    if X.shape[0] != len(codes):
        raise ValueError(f"{folder}: {X.shape[0]} embeddings but {len(codes)} codes")
    if codes.cn8.duplicated().any() or not codes.cn8.str.fullmatch(r"\d{8}").all():
        raise ValueError(f"{folder}/codes.csv: codes must be unique 8-digit numbers")
    return X, codes, info


def main() -> None:
    p = argparse.ArgumentParser(description="Train the category and level logistic regressions on code embeddings.")
    p.add_argument("--embeddings", type=Path, required=True,
                   help="folder written by embed_codes.py (embeddings.npy, codes.csv, run.json)")
    p.add_argument("--ref-file", type=Path, required=True,
                   help="reference labels, e.g. outputs/labels/<sample>__<codebook>/labels.csv")
    p.add_argument("--mode", choices=["evaluate", "predict"], default="evaluate")
    p.add_argument("--n-folds", type=int, default=5, help="cross-validation folds in evaluate mode (default 5)")
    p.add_argument("--code", nargs="*", default=None,
                   help="predict mode: only label these CN8 codes and print them, e.g. 84862000")
    p.add_argument("--seed", type=int, default=0, help="seed for the folds (default 0)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT, help="parent folder of the run folder")
    args = p.parse_args()

    set_seed(args.seed)
    try:
        X_all, codes, emb = load_embeddings(args.embeddings)
    except ValueError as err:
        sys.exit(f"error: {err}")
    if not args.ref_file.exists():
        sys.exit(f"error: reference file not found: {args.ref_file}")
    name = Path(emb["model"].rstrip("/")).name
    print(f"embeddings {args.embeddings}: model {emb['model']}, {X_all.shape[0]:,} codes x {X_all.shape[1]} dimensions")

    ref, sha = load_references(args.ref_file, codes)
    row_of = pd.Series(np.arange(len(codes)), index=codes.cn8)
    X_ref = X_all[row_of[ref.cn8].values]

    out_dir = args.out / f"{args.embeddings.name}_seed{args.seed}_{args.ref_file.parent.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    method = f"{name} + logistic regression"

    if args.mode == "evaluate":
        reference, fold_table = make_folds(ref, args.n_folds, args.seed)
        print(fold_table.to_string())
        oof, chosen = out_of_fold(X_ref, reference, args.n_folds)
        ev, scores = score_oof(reference, oof)
        print(scores.round(3).to_string())
        print("always '7-None':", round((ref.label == "7-None").mean(), 3))
        ev.to_csv(out_dir / "oof_predictions.csv", index=False)
        scores.to_csv(out_dir / "scores.csv")
        chosen.to_csv(out_dir / "chosen_C.csv")
        fold_table.to_csv(out_dir / "fold_table.csv")
    else:
        heads = fit_heads(X_ref, ref)
        print(f"heads fitted on {len(ref)} codes: C category {heads['category'].C}, C level {heads['level'].C}")
        if args.code:
            wanted = codes[codes.cn8.isin(args.code)]
            missing = set(args.code) - set(wanted.cn8)
            if missing:
                print("not found in the CN8 list:", sorted(missing))
            labels = label_all(heads, X_all[row_of[wanted.cn8].values], wanted, ref, method, sha)
            print(labels[["cn8", "description", "label", "confidence", "p_core"]].round(3).to_string(index=False))
            return   # nothing written for a lookup of a few codes
        labels = label_all(heads, X_all, codes, ref, method, sha)
        labels.to_csv(out_dir / "labels_all_codes.csv", index=False, float_format="%.4f")
        with open(out_dir / "heads.pkl", "wb") as f:
            pickle.dump(heads, f)
        print(f"{len(labels):,} codes labelled")
        print(labels.label.value_counts().to_string())
        print("\nhighest p_core:")
        print(labels.nlargest(15, "p_core")[["cn8", "description", "label", "confidence", "p_core"]]
              .round(3).to_string(index=False))

    import sklearn
    (out_dir / "run.json").write_text(json.dumps({
        "mode": args.mode, "embeddings": str(args.embeddings), "model": emb["model"],
        "max_tokens": emb["max_tokens"], "dimension": emb["dimension"],
        "reference_file": str(args.ref_file), "reference_sha256": sha, "reference_codes": len(ref),
        "seed": args.seed, "n_folds": args.n_folds if args.mode == "evaluate" else None,
        "versions": {"sklearn": sklearn.__version__, **emb.get("versions", {})},
        "date": datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
