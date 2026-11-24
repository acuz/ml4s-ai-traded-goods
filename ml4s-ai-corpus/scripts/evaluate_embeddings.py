"""Compare embedding models on two checks.

1. Held-out retrieval: given the title of a document that was not used in training, find its
   passages among all held-out passages.
2. Product check: score every US import code by how close its description is to the
   data-centre reference items, and see how well the score separates Waugh's High codes
   from the rest. Waugh's labels are not ground truth; this is only a rough signal.

Usage: python evaluate_embeddings.py HELDOUT_PAIRS WAUGH_LABELS_CSV REFERENCE_JSONL MODEL [MODEL ...]
"""
import csv
import os
import sys

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl


def encode(model, texts):
    return model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)


def retrieval(model, pairs):
    titles = sorted({p["anchor"] for p in pairs})
    title_of = np.array([titles.index(p["anchor"]) for p in pairs])
    sims = encode(model, titles) @ encode(model, [p["positive"] for p in pairs]).T
    top10 = np.argsort(-sims, axis=1)[:, :10]
    reciprocal, recall = [], []
    for q in range(len(titles)):
        hits = title_of[top10[q]] == q
        reciprocal.append(1 / (np.argmax(hits) + 1) if hits.any() else 0.0)
        recall.append(hits.sum() / min(10, (title_of == q).sum()))
    return np.mean(reciprocal), np.mean(recall), len(titles), len(pairs)


def product_check(model, products, reference):
    prod = encode(model, [p["description"] for p in products])
    ref = encode(model, [r["text"] for r in reference])
    top5 = np.sort(prod @ ref.T, axis=1)[:, -5:].mean(axis=1)
    background = prod @ prod.mean(axis=0)
    score = top5 - background
    labels = np.array([p["relevance"] for p in products])
    high = labels == "High"
    k = high.sum()
    precision_at_k = high[np.argsort(-score)[:k]].mean()
    return (roc_auc_score(high, score), roc_auc_score(high[labels != "Medium"], score[labels != "Medium"]),
            precision_at_k, k)


def main(heldout_path, waugh_csv, reference_path, model_names):
    pairs = read_jsonl(heldout_path)
    with open(waugh_csv, encoding="utf-8") as f:
        products = [r for r in csv.DictReader(f) if r["relevance"] in ("High", "Medium", "Low")]
    reference = read_jsonl(reference_path)
    for name in model_names:
        model = SentenceTransformer(name)
        model.max_seq_length = 256
        mrr, recall, n_titles, n_pass = retrieval(model, pairs)
        auc_all, auc_hl, p_at_k, k = product_check(model, products, reference)
        print(f"\n{name}")
        print(f"  held-out retrieval ({n_titles} titles, {n_pass} passages): MRR@10 {mrr:.3f}, recall@10 {recall:.3f}")
        print(f"  product check ({len(products)} codes, {k} High): AUC High vs rest {auc_all:.3f}, "
              f"AUC High vs Low {auc_hl:.3f}, precision in top {k} {p_at_k:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
