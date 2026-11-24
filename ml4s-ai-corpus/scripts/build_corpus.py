"""Merge the per-source files into one corpus and split it into short passages.

Usage: python3 build_corpus.py DATA_DIR OUT_DIR

Writes OUT_DIR/corpus.jsonl (one row per document) and OUT_DIR/passages.jsonl
(one row per passage of about 120 words, cut at sentence ends).
"""
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl

PASSAGE_WORDS = 120
# Words for physical goods and equipment. Search results from arXiv and OpenAlex include
# papers that are only about software or algorithms; this count lets you filter them out.
HARDWARE_TERMS = [
    "server", "rack", "chip", "processor", "gpu", "cpu", "accelerator", "semiconductor", "wafer", "memory",
    "dram", "storage", "circuit", "transistor", "sensor", "camera", "battery", "transformer", "generator",
    "switchgear", "cable", "fiber", "fibre", "transceiver", "cooling", "chiller", "heat exchanger", "pump",
    "fan", "refrigerant", "copper", "aluminium", "aluminum", "steel", "silicon", "lithium", "rare earth",
    "robot", "drone", "vehicle", "smartphone", "laptop", "device", "equipment", "hardware", "power supply",
    "lithography", "packaging", "data center", "data centre",
]
# Wikipedia sections that are lists of links, not prose
SKIP_SECTIONS = {"see also", "references", "external links", "further reading", "notes", "bibliography",
                 "citations", "sources", "footnotes"}


def clean_wikipedia(text):
    """Drop link-list sections and the '== Heading ==' markers."""
    keep, skipping = [], False
    for line in text.split("\n"):
        heading = re.fullmatch(r"\s*=+\s*(.*?)\s*=+\s*", line)
        if heading:
            skipping = heading.group(1).lower() in SKIP_SECTIONS
            continue
        if not skipping and line.strip():
            keep.append(line.strip())
    return "\n".join(keep)


def passages(text):
    """Group sentences into passages of roughly PASSAGE_WORDS words."""
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    out, current, count = [], [], 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > PASSAGE_WORDS:
            out.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        out.append(" ".join(current))
    return [p for p in out if len(p.split()) >= 4]


def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    docs, seen_titles = [], set()
    for path in sorted(glob.glob(os.path.join(data_dir, "*", "*.jsonl"))):
        for row in read_jsonl(path):
            if row["source"] == "wikipedia":
                row["text"] = clean_wikipedia(row["text"])
            # the same paper can come from both arXiv and OpenAlex
            key = re.sub(r"[^a-z0-9]", "", row["title"].lower())
            if row["source"] in ("arxiv", "openalex"):
                if key in seen_titles:
                    continue
                seen_titles.add(key)
            lowered = row["text"].lower()
            row["hardware_terms"] = sum(term in lowered for term in HARDWARE_TERMS)
            docs.append(row)
    write_jsonl(os.path.join(out_dir, "corpus.jsonl"), docs)

    rows = []
    for doc in docs:
        for i, passage in enumerate(passages(doc["text"])):
            rows.append({"id": f"{doc['id']}#{i}", "doc_id": doc["id"], "source": doc["source"],
                         "topic": doc["topic"], "title": doc["title"],
                         "hardware_terms": doc["hardware_terms"], "text": passage})
    write_jsonl(os.path.join(out_dir, "passages.jsonl"), rows)

    n_docs = Counter(d["source"] for d in docs)
    n_pass = Counter(r["source"] for r in rows)
    n_words = Counter()
    for d in docs:
        n_words[d["source"]] += len(d["text"].split())
    few = Counter(d["source"] for d in docs if d["hardware_terms"] < 2)
    print(f"{'source':<18}{'documents':>10}{'passages':>10}{'words':>12}{'<2 hw terms':>13}")
    for source in sorted(n_docs):
        print(f"{source:<18}{n_docs[source]:>10}{n_pass[source]:>10}{n_words[source]:>12}{few[source]:>13}")
    print(f"{'total':<18}{len(docs):>10}{len(rows):>10}{sum(n_words.values()):>12}{sum(few.values()):>13}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
