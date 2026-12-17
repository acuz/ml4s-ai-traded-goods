
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd
from helper import score
from helper import head_probs
from helper import combine
from helper import fit_heads

"""
Evaluation of PCA Dimensionality Reduction

Purpose:
Evaluates the effect of reducing embedding dimensionality
using PCA (Principal Component Analysis).

The function:
    - Evaluates the original embeddings and different PCA components.
    - Applies PCA within each training fold to avoid data leakage.
    - Generates OOF predictions and calculates evaluation metrics.
    - Records the selected regularisation parameters (C).

Parameters:
X : Original embedding matrix.
ref : Reference dataset containing labels and CV folds.
dimensions: PCA dimensions to evaluate (default: 256, 128,
            64, 32, 16).
n_folds : Number of cross-validation folds (default: 5).
seed: Random seed for PCA.

Output:
Returns three objects:
- evaluations: OOF predictions for each dimensionality.
- results: Evaluation metrics for each dimensionality.
- chosen_C: Selected regularisation parameters for each fold.
"""
def evaluate_dimensionality(X,ref, dimensions=None,n_folds=5, seed=0 ):
    initial_dim = X.shape[1]

    if dimensions is None:
        dimensions = [256, 128, 64, 32, 16]
    dimensions = list(dict.fromkeys(dimensions))

    # None represents the original embedding baseline
    configurations = [None] + dimensions

    evaluations = {}
    chosen_C = {n: [] for n in configurations}

    for n in configurations:
        parts = []
        for k in range(n_folds):
            # Same train/test split as in the original experiment
            tr = (ref.fold != k).values
            te = (ref.fold == k).values
            Xtr = X[tr]
            Xte = X[te]
            # Fit PCA only on the training fold
            if n is not None:
                max_components = min( Xtr.shape[0], Xtr.shape[1])
                if n > max_components:
                    raise ValueError(
                        f"{n} components requested,but fold {k} "
                        f"supports at most {max_components}."
                    )

                pca = PCA(n_components=n, random_state=seed )
                Xtr = pca.fit_transform(Xtr)
                Xte = pca.transform(Xte)

            heads = fit_heads(Xtr, ref[tr])
            pred = combine(*head_probs(heads, Xte))
            pred.index = ref.index[te]
            parts.append(pred)
            chosen_C[n].append((heads["category"].C, heads["level"].C))

        oof = pd.concat(parts).sort_index()
        evaluations[n] = (ref[["cn8", "hs4", "label", "category", "level"]].join(oof[["label", "category", "level"]].add_prefix("q_")))

 
    results = pd.DataFrame({
        initial_dim if n is None else n: score(evaluations[n])
        for n in configurations
    }).T

    results.index.name = "components"
    return evaluations, results, chosen_C

"""
PCA Explained Variance Analysis

Purpose:
Measures how much of the original embedding information
is retained when reducing dimensionality using PCA.

The function:
    - Fits PCA on the embedding matrix.
    - Calculates the explained variance ratio of each component.
    - Computes cumulative explained variance.
    - Reports the cumulative variance retained at each
       requested dimensionality.

Parameters:
X : Original embedding matrix.
dimensions: PCA dimensions to evaluate.
seed : Random seed for PCA.

Output:
Returns a DataFrame containing:
- components: Number of retained principal components
- explained_variance: Cumulative explained variance
   retained at each dimensionality.
"""
def explained_variance(X, dimensions=None, seed=42):
    max_components = min(X.shape)

    if dimensions is None:
        dimensions = [
            n for n in [16, 32, 64, 128, 256, 384, 512]
            if n <= max_components
        ]

    pca = PCA(n_components=max(dimensions), random_state=seed).fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    return pd.DataFrame({
        "components": dimensions,
        "explained_variance": [
            cumulative[n - 1] for n in dimensions
        ]
    })

