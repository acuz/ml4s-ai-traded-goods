import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import torch
import sklearn
import sentence_transformers
import json
from helper import load_code
from helper import VALID_ON
from helper import set_seed
from helper import load_model
from helper import report_truncate
from helper import embed_text
import time
from helper import load_references
from helper import make_folds
from helper import out_of_fold
from helper import score_oof
from helper import fit_heads
from helper import predict_codes


def parse_args():
    ROOT = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Embedding classifier for AI-goods labels")
    p.add_argument("--ref-dir", type=Path, default=ROOT / "notebooks" / "outputs" / "reference")
    p.add_argument("--out", type=Path, default=ROOT / "src" / "outputs" / "script_run")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                   help="Hugging Face name of the embedding model")
    p.add_argument("--mode", choices=["evaluate", "predict"], default="evaluate")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--code", nargs="*", default=None,
                   help="CN8 code(s) to label (predict mode), e.g. 84862000")
    p.add_argument("--finetune", action="store_true",
                   help="fine-tune the model inside each fold")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="override the model's token limit; default: the model's own")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cn-file", type=Path, default=Path("../data/eurostat/CN.txt"))
    return p.parse_args()






def main():
    args = parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    out_dir = args.out / args.model.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)

    # data part
    codes = load_code(args.cn_file, VALID_ON )
    ref = load_references(args.ref_dir/ "reference_labels.csv", codes )
    reference, fold_table = make_folds(ref, args.n_folds, args.seed)

    print(fold_table.to_string())

    print(f"{len(codes):,} CN8 codes valid on {VALID_ON}")      
    print(codes.text.iloc[0])

  
    #embedding 
    model = load_model(args.model, args.max_tokens)
    print(f"model {args.model}: dimension {model.get_embedding_dimension()}, device {model.device}")
    report_truncate(model, codes.text)
    t0 = time.perf_counter()
    X_all = embed_text(model, codes.text)
    print(f"embedded {len(codes):,} codes in {time.perf_counter() - t0:.0f} s -> matrix {X_all.shape}")
    row_of = pd.Series(np.arange(len(codes)), index=codes.cn8)
    X_ref = X_all[row_of[ref.cn8].values]

    

    if args.mode == "predict":
        heads= fit_heads(X_ref, reference)
        if args.code: 
            wanted = codes[codes.cn8.isin(args.code)]
            missing = set(args.code) - set(wanted.cn8)
            if missing:
                print("not found in the CN8 list:", sorted(missing))
            X_want = X_all[row_of[wanted.cn8].values]
            output = predict_codes(heads=heads, X= X_want, codes = wanted )
            print(output[["cn8", "label", "confidence", "p_core"]].round(3).to_string(index=False))
            print(wanted[["cn8", "text"]])
        else:# no code given: need to label everything
            out = predict_codes(heads, X_all, codes)
            out.to_csv(out_dir / "labels_all_codes.csv", index=False, float_format="%.4f")
            print(out.label.value_counts().to_string())
    elif args.mode == "evaluate":
        oof, chosen = out_of_fold(X_ref, reference, args.n_folds)
        ev, scores = score_oof(reference, oof)
        print(scores.round(3).to_string())
        print("always '7-None':", round((ref.label =="7-None").mean(), 3))
        scores.to_csv(out_dir / "scores.csv")
        chosen.to_csv(out_dir / "chosen_C.csv")
        fold_table.to_csv(out_dir / "fold_table.csv")  
    
  
    (out_dir / "run.json").write_text(json.dumps({
    "model": args.model, "max_tokens": model.max_seq_length,
    "dimension": model.get_embedding_dimension(), "seed": args.seed,
    "n_folds": args.n_folds, "reference_dir": str(args.ref_dir),
    "versions": {"sentence_transformers": sentence_transformers.__version__,
             "sklearn": sklearn.__version__, "torch": torch.__version__},
    "date": datetime.now().isoformat(timespec="seconds"),
    }, indent=1))


if __name__ == "__main__":
    main()