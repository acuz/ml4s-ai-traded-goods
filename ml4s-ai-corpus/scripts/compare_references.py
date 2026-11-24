"""Score product codes against different sets of reference texts and compare the rankings.

Each product gets: mean cosine similarity to its 5 closest reference texts, minus its
similarity to the average product (so vague codes do not score high against everything).
The ranking is compared with Waugh's High labels, which are not ground truth.

Usage: python compare_references.py WAUGH_LABELS_CSV PASSAGES_JSONL WAUGH_MATERIALS_JSONL MODEL OUT_TXT
"""
import csv
import os
import sys

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl

DATA_CENTRE_GROUPS = {"compute", "networking", "cooling", "power", "building", "materials", "chip_manufacturing"}
SHOW_TOP = 25


def encode(model, texts):
    return model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)


def reference_sets(passages, materials):
    wiki = [p for p in passages if p["source"] == "wikipedia"]
    papers = [p for p in passages if p["source"] in ("arxiv", "openalex") and p["hardware_terms"] >= 2]
    return {
        "Waugh's 185 items": [m["text"] for m in materials],
        "Wikipedia, data-centre groups": [p["text"] for p in wiki if p["topic"] in DATA_CENTRE_GROUPS],
        "Wikipedia, all groups": [p["text"] for p in wiki],
        "Paper abstracts (>= 2 hardware terms)": [p["text"] for p in papers],
        "Whole corpus except Waugh": [p["text"] for p in wiki + papers]
                                     + [p["text"] for p in passages if p["source"] == "report"],
    }


def main(waugh_csv, passages_path, materials_path, model_name, out_path):
    with open(waugh_csv, encoding="utf-8") as f:
        products = [r for r in csv.DictReader(f) if r["relevance"] in ("High", "Medium", "Low")]
    labels = np.array([p["relevance"] for p in products])
    high = labels == "High"
    k = high.sum()

    model = SentenceTransformer(model_name)
    model.max_seq_length = 192
    prod = encode(model, [p["description"] for p in products])
    background = prod @ prod.mean(axis=0)

    lines = [f"Model: {model_name}", f"{len(products)} product codes, {k} labelled High by Waugh", ""]
    tops = []
    for name, texts in reference_sets(read_jsonl(passages_path), read_jsonl(materials_path)).items():
        ref = encode(model, texts)
        top5 = np.empty(len(prod))
        for start in range(0, len(prod), 2000):  # in chunks to keep memory low
            sims = prod[start:start + 2000] @ ref.T
            top5[start:start + 2000] = np.sort(sims, axis=1)[:, -5:].mean(axis=1)
        score = top5 - background
        order = np.argsort(-score)
        not_medium = labels != "Medium"
        lines.append(f"{name} ({len(texts)} texts): AUC High vs rest {roc_auc_score(high, score):.3f}, "
                     f"AUC High vs Low {roc_auc_score(high[not_medium], score[not_medium]):.3f}, "
                     f"precision in top {k} {high[order[:k]].mean():.3f}")
        print(lines[-1], flush=True)
        tops.append((name, [f"  {labels[i]:<6} {products[i]['description'][:110]}" for i in order[:SHOW_TOP]]))

    for name, rows in tops:
        lines += ["", f"Top {SHOW_TOP} codes with reference set: {name}"] + rows
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
