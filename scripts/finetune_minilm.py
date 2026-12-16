"""Fine-tune the MiniLM sentence-embedding model on the AI / data-centre text corpus.

The corpus (ml4s-ai-corpus/corpus/passages.jsonl) holds passages of about 120 words from
Wikipedia articles, arXiv papers and OpenAlex papers on AI chips, chip making and data centres.
Each training pair is (title, passage): the title of an article or paper and one passage of its
text. The loss (MultipleNegativesRankingLoss) pulls each title towards its own passage and away
from the other passages in the same batch, so the model learns which texts belong together in
this domain and spreads AI-hardware vocabulary further apart.

Which passages are used:
    - only the sources in --sources (default: wikipedia, arxiv, openalex). Waugh's materials are
      left out because we evaluate our labels against Waugh's, and report pages are left out
      because every page of a report has the same title, which gives no useful pairs
    - arXiv and OpenAlex passages need at least --min-hardware-terms hardware terms; this drops
      paper abstracts that are about AI software rather than hardware

The model is saved to --out (default models/minilm-ai-corpus/, which git ignores) together with
training_info.json (settings, pair counts, package versions, corpus fingerprint). Load it like any
Hugging Face model by its folder, e.g.
    python scripts/embed_codes.py --model models/minilm-ai-corpus

Usage (from the repository root):
    python scripts/finetune_minilm.py                      # full run (about 15,000 pairs)
    python scripts/finetune_minilm.py --max-pairs 500 --out models/minilm-test   # quick test
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = REPO / "ml4s-ai-corpus" / "corpus" / "passages.jsonl"
DEFAULT_OUT = REPO / "models" / "minilm-ai-corpus"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ALL_SOURCES = ["wikipedia", "arxiv", "openalex", "waugh_materials", "report"]
PAPER_SOURCES = {"arxiv", "openalex"}   # the only sources filtered by hardware terms


def load_pairs(corpus: Path, sources: list[str], min_hardware_terms: int) -> tuple[list[dict], dict]:
    """(title, passage) pairs from the corpus, and how many passages each filter dropped."""
    pairs, dropped = [], {"source not used": 0, "too few hardware terms": 0, "empty or same as title": 0}
    with open(corpus, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                source, title, text = row["source"], row["title"].strip(), row["text"].strip()
            except (json.JSONDecodeError, KeyError, AttributeError) as err:
                raise ValueError(f"{corpus}, line {line_no}: not a valid passage ({err})") from None
            if source not in sources:
                dropped["source not used"] += 1
            elif source in PAPER_SOURCES and row.get("hardware_terms", 0) < min_hardware_terms:
                dropped["too few hardware terms"] += 1
            elif not title or not text or title == text:
                dropped["empty or same as title"] += 1
            else:
                pairs.append({"anchor": title, "positive": text, "source": source})
    return pairs, dropped


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune MiniLM on the AI / data-centre corpus.")
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="passages.jsonl of the corpus")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the fine-tuned model")
    p.add_argument("--base-model", default=BASE_MODEL, help=f"model to start from (default {BASE_MODEL})")
    p.add_argument("--sources", nargs="+", choices=ALL_SOURCES, default=["wikipedia", "arxiv", "openalex"],
                   help="corpus sources to train on (default: wikipedia arxiv openalex)")
    p.add_argument("--min-hardware-terms", type=int, default=2,
                   help="arXiv/OpenAlex passages need at least this many hardware terms (default 2)")
    p.add_argument("--epochs", type=float, default=2, help="passes over the training pairs (default 2)")
    p.add_argument("--batch-size", type=int, default=32,
                   help="pairs per batch; each passage is contrasted with the others in its batch (default 32)")
    p.add_argument("--learning-rate", type=float, default=2e-5, help="default 2e-5")
    p.add_argument("--max-tokens", type=int, default=256,
                   help="truncate texts to this many tokens while training (default 256, MiniLM's own limit)")
    p.add_argument("--max-pairs", type=int, default=None, help="train on a random subset of pairs (for a quick test)")
    p.add_argument("--seed", type=int, default=42, help="default 42")
    p.add_argument("--overwrite", action="store_true", help="replace a model that already exists in --out")
    args = p.parse_args()

    if not args.corpus.exists():
        sys.exit(f"error: corpus not found: {args.corpus}")
    if (args.out / "config.json").exists() and not args.overwrite:
        sys.exit(f"error: {args.out} already holds a model; pass --overwrite or choose another --out")
    try:
        pairs, dropped = load_pairs(args.corpus, args.sources, args.min_hardware_terms)
    except ValueError as err:
        sys.exit(f"error: {err}")
    if args.max_pairs is not None and args.max_pairs < len(pairs):
        pairs = random.Random(args.seed).sample(pairs, args.max_pairs)
    if len(pairs) < args.batch_size:
        sys.exit(f"error: only {len(pairs)} training pairs, fewer than one batch of {args.batch_size}")
    per_source = {s: sum(q["source"] == s for q in pairs) for s in args.sources}
    print(f"{len(pairs):,} training pairs from {args.corpus.name}: {per_source}")
    print(f"passages left out: {dropped}", flush=True)

    # imported here so that input errors are reported without waiting for torch to load
    import datasets
    import sentence_transformers
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    try:   # sentence-transformers >= 6
        from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
        from sentence_transformers.sentence_transformer.training_args import BatchSamplers
    except ImportError:   # 3.x to 5.x
        from sentence_transformers.losses import MultipleNegativesRankingLoss
        from sentence_transformers.training_args import BatchSamplers

    model = SentenceTransformer(args.base_model)
    original_max_tokens = model.max_seq_length
    model.max_seq_length = args.max_tokens
    print(f"base model {args.base_model} on {model.device}, training with {args.max_tokens} tokens per text")

    train = Dataset.from_list([{"anchor": q["anchor"], "positive": q["positive"]} for q in pairs])
    args.out.mkdir(parents=True, exist_ok=True)
    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=math.ceil(0.1 * args.epochs * math.ceil(len(pairs) / args.batch_size)),  # first 10% of steps
        batch_sampler=BatchSamplers.NO_DUPLICATES,   # no two passages with the same title in one batch
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        dataloader_pin_memory=False,
        seed=args.seed,
    )
    trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=train,
                                         loss=MultipleNegativesRankingLoss(model))
    started = datetime.now()
    trainer.train()
    minutes = (datetime.now() - started).total_seconds() / 60

    model.max_seq_length = original_max_tokens   # product descriptions are embedded with the model's own limit
    model.save(str(args.out))
    shutil.rmtree(args.out / "checkpoints", ignore_errors=True)   # empty: no checkpoints are kept
    corpus_sha = hashlib.sha256(args.corpus.read_bytes()).hexdigest()[:12]
    (args.out / "training_info.json").write_text(json.dumps({
        "base_model": args.base_model, "corpus": str(args.corpus.relative_to(REPO)
                                                    if args.corpus.is_relative_to(REPO) else args.corpus),
        "corpus_sha256": corpus_sha, "sources": args.sources, "min_hardware_terms": args.min_hardware_terms,
        "pairs": len(pairs), "pairs_per_source": per_source, "passages_left_out": dropped,
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "train_max_tokens": args.max_tokens, "max_pairs": args.max_pairs, "seed": args.seed,
        "final_loss": next((h["train_loss"] for h in reversed(trainer.state.log_history) if "train_loss" in h), None),
        "minutes": round(minutes, 1),
        "versions": {"sentence_transformers": sentence_transformers.__version__,
                     "datasets": datasets.__version__, "torch": torch.__version__},
        "date": datetime.now().isoformat(timespec="seconds"),
    }, indent=1))
    print(f"trained in {minutes:.1f} min; saved the model to {args.out}")


if __name__ == "__main__":
    main()
