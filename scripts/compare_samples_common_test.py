"""Score every training sample on one common test set.

Test pool: every code labelled in any of the four samples (one label per code: random > Waugh >
BGE-base AI > FT-BGE core). 5 folds grouped by HS4 heading. In each fold, each sample's heads are
trained on that sample's codes from the other headings and predict the pool codes of the held-out
headings. All samples are therefore scored on exactly the same codes.

Output: outputs/common_test/scores.csv (one row per model x codebook x training sample), predictions.csv
Usage: python scripts/compare_samples_common_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from helper import combine, fit_heads, head_probs, load_references, score, set_seed  # noqa: E402

EMB = {"Plain MiniLM": "all-MiniLM-L6-v2_tokdefault", "Fine-tuned MiniLM": "minilm-ai-corpus_tokdefault",
       "BGE-base": "bge-base-en-v1.5_tokdefault", "Fine-tuned BGE": "bge-ai-corpus_tokdefault"}
SAMPLES = {"Random": "random", "Waugh-oversampled": "waugh_oversample",
           "BGE-base AI-oversampled": "bgebase_v5_ai_oversample", "FT-BGE core-oversampled": "ftbge_v6_core_oversample"}
LAB = REPO / "outputs/labels"
OUT = REPO / "outputs/common_test"

OUT.mkdir(parents=True, exist_ok=True)
set_seed(0)
rows, preds = [], []
for mname, e in EMB.items():
    X = np.load(REPO / f"outputs/embeddings/{e}/embeddings.npy")
    codes = pd.read_csv(REPO / f"outputs/embeddings/{e}/codes.csv", dtype=str, keep_default_na=False)
    row_of = pd.Series(np.arange(len(codes)), index=codes.cn8)
    for cb in ("v3", "v5", "v6"):
        refs = {k: load_references(LAB / f"{s}_n1000_seed2026__codebook_{cb}/labels.csv", codes)[0] for k, s in SAMPLES.items()}
        pool = pd.concat(refs.values()).drop_duplicates("cn8").reset_index(drop=True)
        folds = list(GroupKFold(n_splits=5).split(pool, groups=pool.hs4))
        for tname, ref in refs.items():
            q = pd.DataFrame(index=pool.index, columns=["label", "category", "level"], dtype=object)
            for _, test_idx in folds:
                held = set(pool.hs4.iloc[test_idx])
                tr = ref[~ref.hs4.isin(held)].reset_index(drop=True)
                heads = fit_heads(X[row_of[tr.cn8].values], tr)
                p = combine(*head_probs(heads, X[row_of[pool.cn8.iloc[test_idx]].values]))
                q.loc[test_idx, ["label", "category", "level"]] = p[["label", "category", "level"]].values
            ev = pool[["cn8", "hs4", "label", "category", "level"]].join(q.add_prefix("q_"))
            ev["q_category"] = ev.q_category.astype(int)
            sc = score(ev)
            rows.append({"model": mname, "codebook": cb, "train": tname, "n_test": len(ev),
                         "test_ai": int((ev.label != "7-None").sum()), "test_core": int(ev.level.isin(["Major", "Dedicated"]).sum()),
                         "AI F1": f1_score(ev.label != "7-None", ev.q_label != "7-None"),
                         "core-AI F1": sc["core-AI F1"], "category macro F1": sc["category macro F1"]})
            preds.append(ev.assign(model=mname, codebook=cb, train=tname))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)
print("DONE")
