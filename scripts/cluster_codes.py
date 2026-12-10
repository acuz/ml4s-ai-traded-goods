"""Unsupervised clustering of the CN8 code embeddings, with an interactive map.

Steps:
    1. UMAP reduces the embeddings from embed_codes.py to --umap-dims dimensions (default 10),
       keeping each code's nearest neighbours close (cosine distance).
    2. HDBSCAN finds dense groups of codes in that space. It chooses the number of clusters
       itself and leaves codes that fit no group as noise (cluster -1).
    3. Each cluster is named by its most distinctive description words (class-based TF-IDF:
       words frequent in the cluster but rare in the others).
    4. The clusters are compared with what we already know, without having used it: the Opus
       labels of the reference samples (--labels) and the HS6 groups Waugh rated High.
       A cluster is an "AI region" when at least --min-labelled of its codes are labelled and at
       least --ai-share of those are AI-related (not 7-None); its unlabelled codes are candidates.
    5. A second UMAP to 2 dimensions places every code on a map for the HTML page.

Output folder (default outputs/clusters/<embeddings folder>/):
    clusters.csv     one row per code: cluster, keywords, x/y on the map, Opus label if any, Waugh flag
    summary.csv      one row per cluster: size, keywords, main HS chapter, labelled and AI codes
    candidates.csv   unlabelled codes in AI regions, as a shortlist to check
    clusters.html    interactive map (zoom, hover for code and description, switch the colouring)
    run.json         settings and agreement scores

Usage (from the repository root):
    python scripts/cluster_codes.py --embeddings outputs/embeddings/minilm-ai-corpus_tokdefault_desc
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from sample_waugh_oversample import DEFAULT_WAUGH_FILES, flagged_hs6  # noqa: E402

DEFAULT_LABELS = [REPO / "outputs" / "labels" / f"{s}__codebook_v5" / "labels.csv"
                  for s in ("random_n1000_seed2026", "waugh_oversample_n1000_seed2026")]
CATEGORY_NAMES = {1: "1 Semiconductors and compute", 2: "2 Chip manufacturing", 3: "3 Networking",
                  4: "4 Data-centre infrastructure", 5: "5 Critical raw materials",
                  6: "6 AI-embedded products", 7: "7 Not AI-related"}
CATEGORY_COLOURS = {1: "#d62728", 2: "#ff7f0e", 3: "#9467bd", 4: "#1f77b4", 5: "#8c564b",
                    6: "#e377c2", 7: "#7f7f7f"}
GREY = "#d0d0d0"


def load_embeddings(folder: Path) -> tuple[np.ndarray, pd.DataFrame, dict]:
    X = np.load(folder / "embeddings.npy")
    codes = pd.read_csv(folder / "codes.csv", dtype=str, keep_default_na=False)
    info = json.loads((folder / "run.json").read_text())
    if len(X) != len(codes):
        raise ValueError(f"{folder}: {len(X)} embeddings but {len(codes)} codes")
    return X, codes, info


def load_labels(files: list[Path]) -> pd.DataFrame:
    """Opus labels of the reference codes; a code in several files keeps the first file's label."""
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"cn8": str}, keep_default_na=False, na_values=[""])
        df = df[df.flag.isna() & df.label.notna()]
        frames.append(df[["cn8", "label", "category", "level"]].assign(label_file=f.parent.name))
    labels = pd.concat(frames).drop_duplicates("cn8")
    labels["category"] = labels.category.astype(int)
    return labels


def keywords(texts: pd.Series, clusters: np.ndarray, top: int = 5) -> dict[int, str]:
    """Class-based TF-IDF: the words that set each cluster apart from the others."""
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b", min_df=2)
    counts = vec.fit_transform(texts)
    ids = np.unique(clusters)
    per_cluster = np.vstack([np.asarray(counts[clusters == c].sum(axis=0)).ravel() for c in ids])
    tf = per_cluster / np.maximum(per_cluster.sum(axis=1, keepdims=True), 1)
    idf = np.log(1 + per_cluster.sum(axis=1).mean() / np.maximum(per_cluster.sum(axis=0), 1))
    score = tf * idf
    words = np.array(vec.get_feature_names_out())
    return {int(c): ", ".join(words[np.argsort(-score[i])[:top]]) for i, c in enumerate(ids)}


def palette(n: int) -> list[str]:
    import plotly.express as px
    base = px.colors.qualitative.Alphabet + px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
    return [base[i % len(base)] for i in range(n)]


def build_map(df: pd.DataFrame, summary: pd.DataFrame, title: str, out: Path) -> None:
    """One scatter trace holds every code; the buttons switch its colours and sizes. Empty
    traces serve as the legend of each view."""
    import plotly.graph_objects as go

    clusters = sorted(c for c in df.cluster.unique() if c >= 0)
    cluster_colour = dict(zip(clusters, palette(len(clusters))))
    chapters = sorted(df.chapter.unique())
    chapter_colour = dict(zip(chapters, palette(len(chapters))))
    labelled = df.category.notna()
    is_ai = labelled & (df.category != 7)

    views = {
        "Cluster": (df.cluster.map(lambda c: cluster_colour.get(c, GREY)),
                    np.where(df.cluster >= 0, 4, 2.5), {"noise (no cluster)": GREY}),
        "HS chapter": (df.chapter.map(chapter_colour), np.full(len(df), 4), {}),
        "Opus category (reference codes)": (
            df.category.map(lambda c: CATEGORY_COLOURS.get(c, GREY) if pd.notna(c) else GREY),
            np.where(is_ai, 8, np.where(labelled, 5, 2.5)),
            {"unlabelled": GREY, **{CATEGORY_NAMES[k]: v for k, v in CATEGORY_COLOURS.items()}}),
        "AI regions and Waugh": (
            np.select([is_ai, df.candidate, df.waugh_high], ["#d62728", "#ff7f0e", "#1f77b4"], GREY),
            np.select([is_ai, df.candidate, df.waugh_high], [8, 6, 5], 2.5),
            {"labelled AI-related (Opus)": "#d62728", "unlabelled code in an AI region": "#ff7f0e",
             "HS6 rated High by Waugh": "#1f77b4", "other": GREY}),
    }

    hover = ("<b>" + df.cn8 + "</b> " + df.description.str.slice(0, 110)
             + np.where(df.description.str.len() > 110, "…", "")
             + "<br>cluster " + df.cluster.astype(str) + ": " + df.keywords
             + "<br>" + df.chapter
             + np.where(labelled, "<br>Opus: " + df.label.fillna(""), "")
             + np.where(df.waugh_high, "<br>Waugh: HS6 rated High", ""))

    fig = go.Figure()
    first_colours, first_sizes, _ = views["Cluster"]
    fig.add_trace(go.Scattergl(x=df.x, y=df.y, mode="markers", hovertext=hover, hoverinfo="text",
                               marker=dict(color=list(first_colours), size=list(first_sizes), opacity=0.8,
                                           line=dict(width=0)), showlegend=False, name="codes"))
    legend_traces = []
    for view, (_, _, legend) in views.items():
        for name, colour in legend.items():
            fig.add_trace(go.Scattergl(x=[None], y=[None], mode="markers", name=name,
                                       marker=dict(color=colour, size=9), visible=view == "Cluster",
                                       legendgroup=view))
            legend_traces.append(view)

    ai_regions = summary[summary.ai_region]
    annotations = [dict(x=r.x, y=r.y, text=f"{r.cluster}: {r.keywords.split(', ')[0]}", showarrow=False,
                        font=dict(size=10, color="#222"), bgcolor="rgba(255,255,255,0.7)")
                   for r in ai_regions.itertuples()]

    buttons = []
    for view, (colours, sizes, _) in views.items():
        visible = [True] + [v == view for v in legend_traces]
        buttons.append(dict(label=view, method="update", args=[
            {"marker.color": [list(colours)] + [t.marker.color for t in fig.data[1:]],
             "marker.size": [list(sizes)] + [9] * (len(fig.data) - 1), "visible": visible},
            {"annotations": annotations if view in ("Cluster", "AI regions and Waugh") else []}]))

    fig.update_layout(
        title=title, template="plotly_white", height=850, hovermode="closest", annotations=annotations,
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        legend=dict(itemsizing="constant", yanchor="top", y=0.98, x=1.01),
        updatemenus=[dict(type="buttons", direction="right", buttons=buttons, x=0, y=1.06,
                          xanchor="left", yanchor="bottom", showactive=True)],
        margin=dict(l=10, r=10, t=110, b=10))
    fig.write_html(out, include_plotlyjs=True, full_html=True, config={"scrollZoom": True})


def main() -> None:
    p = argparse.ArgumentParser(description="Cluster the CN8 code embeddings and draw an interactive map.")
    p.add_argument("--embeddings", type=Path, required=True, help="folder written by embed_codes.py")
    p.add_argument("--labels", type=Path, nargs="+", default=DEFAULT_LABELS,
                   help="Opus labels.csv files to overlay (default: both 1,000-code samples, codebook v5)")
    p.add_argument("--waugh-files", type=Path, nargs="+", default=DEFAULT_WAUGH_FILES)
    p.add_argument("--umap-dims", type=int, default=10, help="UMAP dimensions used for clustering (default 10)")
    p.add_argument("--neighbors", type=int, default=15, help="UMAP neighbourhood size (default 15)")
    p.add_argument("--min-cluster-size", type=int, default=15, help="HDBSCAN smallest cluster (default 15)")
    p.add_argument("--min-samples", type=int, default=5,
                   help="HDBSCAN density: higher leaves more codes as noise (default 5)")
    p.add_argument("--min-labelled", type=int, default=3,
                   help="labelled codes a cluster needs before it can count as an AI region (default 3)")
    p.add_argument("--ai-share", type=float, default=0.5,
                   help="share of its labelled codes that must be AI-related for an AI region (default 0.5)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None, help="output folder (default outputs/clusters/<embeddings>)")
    args = p.parse_args()

    try:
        X, codes, emb = load_embeddings(args.embeddings)
        labels = load_labels(args.labels)
    except (OSError, ValueError, KeyError) as err:
        sys.exit(f"error: {err}")
    out = args.out or REPO / "outputs" / "clusters" / args.embeddings.name
    out.mkdir(parents=True, exist_ok=True)

    import umap
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import adjusted_rand_score

    print(f"{len(codes):,} codes x {X.shape[1]} dimensions from {args.embeddings} ({emb['model']}, text: {emb.get('text', 'full')})")
    Z = umap.UMAP(n_components=args.umap_dims, n_neighbors=args.neighbors, min_dist=0.0, metric="cosine",
                  random_state=args.seed).fit_transform(X)
    clusters = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples).fit_predict(Z)
    XY = umap.UMAP(n_components=2, n_neighbors=args.neighbors, min_dist=0.1, metric="cosine",
                   random_state=args.seed).fit_transform(X)

    df = codes[["cn8", "description", "parents"]].copy()
    df["cluster"], df["x"], df["y"] = clusters, XY[:, 0], XY[:, 1]
    df["chapter"] = df.cn8.str[:2] + " " + df.parents.str.split(" > ").str[0].str.capitalize().str.slice(0, 60)
    kw = keywords(df.description, clusters)
    df["keywords"] = df.cluster.map(kw)
    df.loc[df.cluster == -1, "keywords"] = "(noise)"
    df = df.merge(labels, on="cn8", how="left")
    df["waugh_high"] = df.cn8.str[:6].isin(flagged_hs6(args.waugh_files))
    df["ai_labelled"] = df.category.notna() & (df.category != 7)

    g = df[df.cluster >= 0].groupby("cluster")
    summary = pd.DataFrame({
        "size": g.size(), "keywords": g["keywords"].first(),
        "main_chapter": g["chapter"].agg(lambda s: s.value_counts().index[0]),
        "main_chapter_share": g["chapter"].agg(lambda s: s.value_counts(normalize=True).iloc[0]).round(2),
        "labelled": g["category"].count(), "ai_labelled": g["ai_labelled"].sum(),
        "core_labelled": g["level"].agg(lambda s: s.isin(["Major", "Dedicated"]).sum()),
        "waugh_high": g["waugh_high"].sum(), "x": g["x"].median(), "y": g["y"].median()}).reset_index()
    summary["ai_share"] = (summary.ai_labelled / summary.labelled.replace(0, np.nan)).round(2)
    summary["ai_region"] = (summary.labelled >= args.min_labelled) & (summary.ai_share >= args.ai_share)
    regions = set(summary.cluster[summary.ai_region])
    df["candidate"] = df.cluster.isin(regions) & df.category.isna()

    in_cluster = df.cluster >= 0
    lab = in_cluster & df.category.notna()
    scores = {
        "clusters": int(len(summary)), "noise_share": round(float((~in_cluster).mean()), 3),
        "ari_vs_hs_chapter": round(adjusted_rand_score(df.chapter[in_cluster], df.cluster[in_cluster]), 3),
        "ari_vs_opus_category": round(adjusted_rand_score(df.category[lab], df.cluster[lab]), 3),
        "ari_vs_ai_not_ai": round(adjusted_rand_score(df.ai_labelled[lab], df.cluster[lab]), 3),
        "ai_regions": int(summary.ai_region.sum()),
        "labelled_ai_codes_in_ai_regions": f"{int(df.ai_labelled[df.cluster.isin(regions)].sum())} of {int(df.ai_labelled.sum())}",
        "candidates": int(df.candidate.sum()),
        "candidates_in_waugh_high_hs6": int((df.candidate & df.waugh_high).sum()),
    }

    cols = ["cn8", "cluster", "keywords", "description", "chapter", "x", "y", "label", "category", "level",
            "waugh_high", "candidate"]
    df[cols].to_csv(out / "clusters.csv", index=False, float_format="%.4f")
    summary.drop(columns=["x", "y"]).sort_values(["ai_region", "ai_share", "size"], ascending=False) \
        .to_csv(out / "summary.csv", index=False)
    df[df.candidate][["cn8", "cluster", "keywords", "description", "chapter", "waugh_high"]] \
        .sort_values(["cluster", "cn8"]).to_csv(out / "candidates.csv", index=False)
    title = (f"CN8 codes by embedding similarity: {Path(emb['model']).name}, text: {emb.get('text', 'full')}<br>"
             f"<sup>{len(codes):,} codes, {len(summary)} clusters, {scores['noise_share']:.0%} noise; "
             f"Opus labels from {', '.join(sorted(set(labels.label_file)))}</sup>")
    build_map(df, summary, title, out / "clusters.html")
    (out / "run.json").write_text(json.dumps({
        "embeddings": str(args.embeddings), "model": emb["model"], "text": emb.get("text", "full"),
        "labels": [str(f) for f in args.labels], "umap_dims": args.umap_dims, "neighbors": args.neighbors,
        "min_cluster_size": args.min_cluster_size, "min_samples": args.min_samples,
        "min_labelled": args.min_labelled, "ai_share": args.ai_share, "seed": args.seed, **scores,
        "date": datetime.now().isoformat(timespec="seconds")}, indent=1))

    for k, v in scores.items():
        print(f"  {k}: {v}")
    print("\nAI regions:")
    show = summary[summary.ai_region].sort_values("ai_share", ascending=False)
    print(show[["cluster", "size", "labelled", "ai_labelled", "core_labelled", "waugh_high", "keywords"]]
          .to_string(index=False))
    print(f"\nwrote {out}/ clusters.csv, summary.csv, candidates.csv, clusters.html, run.json")


if __name__ == "__main__":
    main()
