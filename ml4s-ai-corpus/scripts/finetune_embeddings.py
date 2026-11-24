"""Fine-tune a pretrained embedding model on the corpus.

Training pairs are (title, passage): the title of an article or paper and one passage of its
text. The loss pulls each title towards its own passage and away from the other passages in
the batch (MultipleNegativesRankingLoss).

Usage: python finetune_embeddings.py PASSAGES_JSONL OUT_DIR [BASE_MODEL]
"""
import hashlib
import os
import sys

from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl

BASE_MODEL = "BAAI/bge-small-en-v1.5"
MIN_HARDWARE_TERMS = 2  # drops off-topic paper abstracts
HELDOUT_SHARE = 20      # 1 document in 20 is kept out of training for evaluation
EPOCHS = 2
BATCH_SIZE = 32       # 64 pushed a 16 GB laptop into swap
LEARNING_RATE = 2e-5
MAX_TOKENS = 192      # passages are about 120 words


def is_heldout(doc_id):
    return int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % HELDOUT_SHARE == 0


def main(passages_path, out_dir, base_model=BASE_MODEL):
    os.makedirs(out_dir, exist_ok=True)
    train, heldout = [], []
    for row in read_jsonl(passages_path):
        text = row["text"]
        if row["source"] in ("arxiv", "openalex") and row["hardware_terms"] < MIN_HARDWARE_TERMS:
            continue
        if row["source"] == "report":
            continue  # every page has the same title, so it gives no useful pairs
        if row["source"] == "waugh_materials":
            text = text.split(": ", 1)[-1]  # the item name is the title; keep only the description
        pair = {"doc_id": row["doc_id"], "source": row["source"], "anchor": row["title"], "positive": text}
        (heldout if is_heldout(row["doc_id"]) else train).append(pair)
    write_jsonl(os.path.join(out_dir, "heldout_pairs.jsonl"), heldout)
    print(f"training pairs: {len(train)}, held-out pairs: {len(heldout)}", flush=True)

    model = SentenceTransformer(base_model)
    model.max_seq_length = MAX_TOKENS
    dataset = Dataset.from_list([{"anchor": p["anchor"], "positive": p["positive"]} for p in train])
    args = SentenceTransformerTrainingArguments(
        output_dir=os.path.join(out_dir, "checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # never two passages of the same title in a batch
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        dataloader_pin_memory=False,
        seed=42,
    )
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=dataset,
                                         loss=MultipleNegativesRankingLoss(model))
    trainer.train()
    model.save(os.path.join(out_dir, "model"))
    print("saved", os.path.join(out_dir, "model"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
