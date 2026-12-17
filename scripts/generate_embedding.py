"""
Embedding Generation: MiniLM and BGE

Purpose:
Generates sentence embeddings for CN8 product descriptions using
MiniLM and BGE models, with different token limits for comparison.

The script:
    - Builds input texts from CN8 codes and product descriptions.
    - Reports token length statistics and potential truncation.
    - Generates embeddings using MiniLM (256 tokens) and BGE
    (256 and 512 tokens).
    - Optionally normalizes embeddings to unit length.

Output:
Creates an output directory containing:
- embedding_codes.csv: CN8 codes corresponding to the embeddings.
- minilm_256.npy: MiniLM embeddings.
- bge_256.npy: BGE embeddings with a 256-token limit.
- bge_512.npy: BGE embeddings with a 512-token limit.

Token statistics and embedding generation progress are also
displayed directly in the terminal.

Usage (from the repository root):
    To specify the output directory, description column and batch size:

    python scripts/generate_embedding.py \
        --labels outputs/labels/waugh_oversample_n1000_seed2026__codebook_v5/labels.csv \
        --output src/outputs/embeddings/waugh_oversample_codebook_v5 \
        --description-column description \
        --batch-size 32         --seed 42
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge": "BAAI/bge-base-en-v1.5",
}


def parse_args():

    parser = argparse.ArgumentParser(description="Generate MiniLM and BGE embeddings.")
    parser.add_argument("--labels",required=True,help="Path to the codebook label.csv.")
    parser.add_argument("--output", default="embeddings",help="Output directory.")
    parser.add_argument( "--description-column",default="description", choices=["description", "llm_description"], help="Column used for the product description.")
    parser.add_argument("--parent-column",default=None, help="Optional column containing parent headings.")
    parser.add_argument("--batch-size",type=int, default=32)
    parser.add_argument( "--seed",type=int,default=42)
    parser.add_argument( "--normalize", action="store_true",help="Normalize embeddings to unit length." )
    return parser.parse_args()


def build_text(df, description_column, parent_column=None):
    required = ["cn8", description_column]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    texts = []
    for _, row in df.iterrows():
        parts = [str(row["cn8"]), str(row[description_column]),]
        if parent_column is not None:
            if parent_column not in df.columns:
                raise ValueError(
                    f"Missing parent column: {parent_column}"
                )

            parent = row[parent_column]
            if pd.notna(parent):
                parts.append(str(parent))

        texts.append(" ".join(parts))
    return texts


def report_lengths(texts, tokenizer, max_tokens):

    encoded = tokenizer(texts, truncation=False, add_special_tokens=True,)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]])
    median = np.median(lengths)
    percentile_99 = np.percentile(lengths, 99)

    truncated = np.sum(lengths > max_tokens)
    percentage = 100 * truncated / len(lengths)

    print(f"\nToken limit: {max_tokens}")
    print(f"Median word pieces: {median:.0f}")
    print(f"99th percentile: {percentile_99:.0f}")
    print(f"Texts exceeding limit: {percentage:.2f}%")

    return lengths


def generate_embeddings( texts, model_name, token_limit, batch_size,normalize,):

    print(f"\nLoading model: {model_name}")
    model = SentenceTransformer(model_name)

    model.max_seq_length = token_limit

    report_lengths( texts, model.tokenizer,token_limit,)

    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True,
        normalize_embeddings=normalize,)

    print(
        f"Embedding matrix: {embeddings.shape}"
    )

    return embeddings


def main():

    args = parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.labels)
    print(f"Loaded {len(df)} codes.")

    
    texts = build_text( df,description_column=args.description_column, parent_column=args.parent_column,)

    df[["cn8"]].to_csv(output_dir / "embedding_codes.csv", index=False,)

    configurations = [
        ("minilm", 256),
        ("bge", 256),
        ("bge", 512),
    ]

    for model_key, token_limit in configurations:
        model_name = MODELS[model_key]

        embeddings = generate_embeddings(texts=texts, model_name=model_name, token_limit=token_limit,
            batch_size=args.batch_size,normalize=args.normalize,)

        filename = f"{model_key}_{token_limit}.npy"

        np.save(output_dir / filename, embeddings,)
        print(f"Saved: {output_dir / filename}")


if __name__ == "__main__":
    main()
