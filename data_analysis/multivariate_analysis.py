from collections import defaultdict
import itertools
import os

from datasets import load_dataset
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def compute_cooccurrence_matrix(X, unique_labels):
    cooccurrence = defaultdict(int)
    for labels in X:
        for a, b in itertools.combinations_with_replacement(sorted(labels), 2):
            cooccurrence[(a, b)] += 1
            if a != b:
                cooccurrence[(b, a)] += 1

    matrix = pd.DataFrame(
        data=0,
        index=unique_labels,
        columns=unique_labels
    )

    for (a, b), count in cooccurrence.items():
        matrix.loc[a, b] = count

    return matrix.T

def compute_pmi_matrix(coocurrence_matrix):
    total = coocurrence_matrix.values.sum()
    row_totals = coocurrence_matrix.sum(axis=1)
    col_totals = coocurrence_matrix.sum(axis=0)

    pmi_matrix = coocurrence_matrix.copy().astype(float)
    for i in coocurrence_matrix.index:
        for j in coocurrence_matrix.columns:
            p_xy = coocurrence_matrix.at[i, j] / total
            p_x = row_totals[i] / total
            p_y = col_totals[j] / total

            pmi = np.log2(p_xy / (p_x * p_y))
            pmi_matrix.at[i, j] = pmi
    return pmi_matrix

def save_matrix(matrix, file_name="", path="outputs/", method="", cmap="Blues", masked=False):
    mask = None
    if masked:
        mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)

    cols = matrix.columns
    shortened_labels = [label[:12] + '...' if len(label) > 15 else label for label in cols]

    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, cmap=cmap, mask=mask, annot=True, fmt=".2f", linewidths=0.5)
    sns.set_context('paper', font_scale=1.5)

    #plt.title(method if method else "Matrix", weight='bold')
    plt.xticks(np.arange(len(cols)) + 0.5, shortened_labels, rotation=45, ha='right')
    plt.yticks(np.arange(len(cols)) + 0.5, shortened_labels)
    plt.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path + file_name, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    arr_contributions = load_dataset("taln-ls2n/ARRContributions")

    contributions_types = arr_contributions["train"]['contribution_types']
    contributions_types_flat = list(itertools.chain.from_iterable(contributions_types))
    unique_labels = list(sorted(set(contributions_types_flat)))

    all_contribution_types = (
        arr_contributions['train']['contribution_types'] +
        arr_contributions['validation']['contribution_types'] +
        arr_contributions['test']['contribution_types']
    )

    # Cooccurrence matrix
    cooccurrence_matrix = compute_cooccurrence_matrix(all_contribution_types, unique_labels)
    save_matrix(cooccurrence_matrix, file_name="cooccurrence_matrix.pdf", method="Cooccurrence Matrix", masked=True)
    

    # Normalize cooccurrence with PPMI
    pmi_matrix = compute_pmi_matrix(cooccurrence_matrix)
    save_matrix(pmi_matrix, file_name="pmi_matrix.pdf", method="Pointwise Mutual Information Matrix", masked=True)

    # Correlation matrix
    for method in ['pearson', 'spearman']:
        corr_matrix = pmi_matrix.corr(method=method)
        cmap = LinearSegmentedColormap.from_list("custom", ['#3651e5', '#ffffff', '#f78e57'])
        save_matrix(corr_matrix, file_name=f"coorrelation_{method}.pdf", method=f"{method.capitalize()} Correlation Matrix", cmap=cmap, masked=True)