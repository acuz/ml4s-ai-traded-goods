"""Step 3a of the pipeline: turn every CN8 code into an embedding vector.

Each code valid on 2026-01-01 (9,793 codes) is written as one text, the same text the earlier
embedding.py used:

    CN8 code: <cn8>
    Description: <description>
    Parent headings: <chapter> > <heading> > <HS6 subheading>

(or, with --text description, only the description: without the parent headings, products are
grouped by what they are rather than by where they sit in the nomenclature, which suits clustering)
and embedded with a sentence-transformers model (normalised, so a dot product is the cosine
similarity). The labelled reference codes are among these codes, so one run serves every
reference file and codebook: train_logistic.py picks their rows out of the matrix.

Output folder (default outputs/embeddings/<model>_tok<max tokens>/, with _desc added for --text description):

    embeddings.npy  float32 matrix, one row per code, in the order of codes.csv
    codes.csv       cn8, hs4, description, parents, text (read it with dtype=str)
    run.json        model, token limit, dimension, share of texts cut, package versions

Usage (from the repository root):
    python scripts/embed_codes.py                                   # all-MiniLM-L6-v2
    python scripts/embed_codes.py --model BAAI/bge-base-en-v1.5 --max-tokens 256
    python scripts/embed_codes.py --model models/minilm-ai-corpus   # the fine-tuned MiniLM
    python scripts/embed_codes.py --model models/minilm-ai-corpus --text description
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from helper import VALID_ON, embed_text, load_code, load_model  # noqa: E402

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CN_FILE = REPO / "data" / "eurostat" / "CN.txt"
DEFAULT_OUT_ROOT = REPO / "outputs" / "embeddings"


def main() -> None:
    p = argparse.ArgumentParser(description="Embed every CN8 code with a sentence-transformers model.")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Hugging Face name or local folder of the model (default {DEFAULT_MODEL})")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="override the model's token limit; default: the model's own")
    p.add_argument("--text", choices=["full", "description"], default="full",
                   help="full: code, description and parent headings (default); description: the description only")
    p.add_argument("--cn-file", type=Path, default=DEFAULT_CN_FILE, help="Eurostat CN.txt")
    p.add_argument("--batch-size", type=int, default=64, help="texts embedded at once (default 64)")
    p.add_argument("--out", type=Path, default=None,
                   help="output folder (default outputs/embeddings/<model>_tok<max tokens>)")
    p.add_argument("--overwrite", action="store_true", help="replace embeddings that already exist in --out")
    args = p.parse_args()

    name = Path(args.model.rstrip("/")).name
    suffix = "_desc" if args.text == "description" else ""
    out = args.out or DEFAULT_OUT_ROOT / f"{name}_tok{args.max_tokens or 'default'}{suffix}"
    if (out / "embeddings.npy").exists() and not args.overwrite:
        sys.exit(f"error: {out} already holds embeddings; pass --overwrite or choose another --out")
    if not args.cn_file.exists():
        sys.exit(f"error: CN file not found: {args.cn_file}")

    codes = load_code(args.cn_file, VALID_ON)
    codes["hs4"] = codes.cn8.str[:4]
    if args.text == "description":
        codes["text"] = codes.description
    print(f"{len(codes):,} CN8 codes valid on {VALID_ON}")

    model = load_model(args.model, args.max_tokens)
    limit = model.max_seq_length
    n_tok = np.array([len(model.tokenizer(t)["input_ids"]) for t in codes.text])
    cut = float((n_tok > limit).mean())
    print(f"model {args.model}: dimension {model.get_embedding_dimension()}, device {model.device}")
    print(f"token limit {limit}; word pieces per text: median {np.median(n_tok):.0f}, "
          f"99th percentile {np.percentile(n_tok, 99):.0f}; {cut:.1%} of texts cut")

    t0 = time.perf_counter()
    X = embed_text(model, codes.text, batch_size=args.batch_size).astype(np.float32)
    seconds = time.perf_counter() - t0
    if X.shape[0] != len(codes) or not np.isfinite(X).all():
        sys.exit(f"error: embedding failed (matrix {X.shape}, finite: {np.isfinite(X).all()})")
    print(f"embedded {len(codes):,} codes in {seconds:.0f} s -> matrix {X.shape}")

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", X)
    codes[["cn8", "hs4", "description", "parents", "text"]].to_csv(out / "codes.csv", index=False)

    import sentence_transformers
    import torch
    (out / "run.json").write_text(json.dumps({
        "model": args.model, "text": args.text, "max_tokens": limit, "dimension": int(X.shape[1]), "codes": len(codes),
        "valid_on": str(VALID_ON), "cn_file": args.cn_file.name, "share_of_texts_cut": round(cut, 4),
        "normalized": True, "seconds": round(seconds, 1), "device": str(model.device),
        "versions": {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__},
        "date": datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    print(f"wrote {out}/embeddings.npy, codes.csv and run.json")


if __name__ == "__main__":
    main()
