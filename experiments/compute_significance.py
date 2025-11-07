
from collections import defaultdict
import json
import math

from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.utils import resample

from utils import format_preds


def draw_histograms(models_scores):
    bins = np.linspace(0.0, 1.0, num=10)
    n_models = len(models_scores)

    n_cols = 5 
    n_rows = math.ceil(n_models / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)

    for ax, (model_name, sample_scores) in zip(axes, models_scores.items()):
        hist, bin_edges = np.histogram(sample_scores, bins=bins)
        ax.bar(bin_edges[:-1], hist, width=bin_edges[1]-bin_edges[0], edgecolor='black', align='edge')
        ax.set_title(f'{model_name}')
        ax.set_ylabel('Count')

    for ax in axes[n_models:]:
        ax.axis('off')

    plt.xlabel('F1 Score Range')
    plt.xticks(bin_edges, [f'{b:.1f}' for b in bin_edges])
    plt.tight_layout()
    plt.show()


def pairwise_comparison(models_scores):
    model_keys = list(models_scores.keys())
    significance_pairs = [(model_keys[0], k) for k in model_keys if k != model_keys[0]]
    for pair in significance_pairs:
        stat, p = wilcoxon(models_scores[pair[0]], models_scores[pair[1]])
        print(f"{pair[0]} vs {pair[1]}: stat={stat}, p={round(p, 3)}")


def compute_sample_scores(models, trues, mlb):
    models_scores = {}
    for model_name, typology_seeds in models.items():
        for typology_name, seed_preds in typology_seeds.items():

            sample_scores = []
            for preds in seed_preds.values():
                for pred, true in zip(preds, trues):
                    pred = mlb.transform([pred])
                    true = mlb.transform([true])

                    score = f1_score(true, pred, zero_division=0, average='micro')
                    sample_scores.append(score)
            models_scores[f"{model_name}_{typology_name}"] = sample_scores

    return models_scores

def compute_bootstrapped_sample_scores(models, trues, mlb):
    models_scores = {}
    for model_name, typology_seeds in models.items():
        for typology_name, seed_preds in typology_seeds.items():

            sample_scores = []
            for preds in seed_preds.values():
                for i_boostrap in range(10):
                    trues_boostrapped, preds_bootstrapped = resample(trues, preds, random_state=i_boostrap, n_samples=500)                    

                    for pred, true in zip(trues_boostrapped, preds_bootstrapped):
                        
                        pred = mlb.transform([pred])
                        true = mlb.transform([true])

                        score = f1_score(true, pred, zero_division=0, average='micro')
                        sample_scores.append(score)
            models_scores[f"{model_name}_{typology_name}"] = sample_scores

    return models_scores

def compute_bootstrapped_scores(models, trues, mlb, average="micro"):
    models_scores = {}
    for model_name, typology_seeds in models.items():
        for typology_name, seed_preds in typology_seeds.items():

            boostrapped_scores = []
            for preds in seed_preds.values():
                for i_boostrap in range(10):
                    trues_boostrapped, preds_bootstrapped = resample(trues, preds, random_state=i_boostrap, n_samples=500)                 
                    trues_boostrapped_bin = mlb.transform(trues_boostrapped)
                    preds_bootstrapped_bin = mlb.transform(preds_bootstrapped)

                    boostrapped_scores.append(f1_score(trues_boostrapped_bin, preds_bootstrapped_bin, zero_division=0, average=average))

            models_scores[f"{model_name}_{typology_name} ({average})"] = boostrapped_scores

    return models_scores


def load_models_predictions(model_names):
    predictions = defaultdict(dict)
    for model_name in model_names:
        with open(f"predictions/{model_name}.json") as f:
            data = json.load(f)
            predictions[model_name] = data
    return predictions


def main():
    # Extract predictions from raw LLMS outputs
    format_preds.format("predictions_raw", "predictions")

    # Load dataset
    dataset = load_dataset(f"taln-ls2n/ARRContributions")
    all_labels = [label for types in dataset['train']['contribution_types'] for label in types]
    typology = sorted(set(all_labels))
    test_samples = dataset["test"]
    trues = test_samples["contribution_types"]

    # Initialize binarizer
    mlb = MultiLabelBinarizer()
    mlb.fit([typology])

    # Paired PLMs
    plms_predictions = load_models_predictions([
        "bert-base-uncased",
        "deberta-v3-base",
        "roberta-base",
        "scibert_scivocab_uncased",
        "specter2_base"
    ])
    pairwise_comparison(compute_bootstrapped_scores(plms_predictions, trues, mlb, average="micro"))
    pairwise_comparison(compute_bootstrapped_scores(plms_predictions, trues, mlb, average="macro"))

    # Paired LLMs strategies
    models = [
        "Llama-3.2-3B-Instruct",
        "Llama-3.3-70B-Instruct",
        "Mistral-7B-Instruct-v0.3",
        "Mistral-Small-Instruct-2409",
        "Mistral-Large-Instruct-2411",
        "Qwen3-4B-Instruct-2507"
    ]
    for model in models:
        preds = load_models_predictions([model])
        # Draw histograms of samples bins to confirm boostrapping is representative of data
        #draw_histograms(compute_sample_scores(preds, trues, mlb))
        #draw_histograms(compute_bootstrapped_sample_scores(preds, trues, mlb))
        pairwise_comparison(compute_bootstrapped_scores(preds, trues, mlb, average="micro"))
        pairwise_comparison(compute_bootstrapped_scores(preds, trues, mlb, average="macro"))
        
    # Paired OpenAi models strategies
    models = [
        "gpt-4.1-nano-2025-04-14",
        "gpt-4.1-mini-2025-04-14",
        "gpt-4.1-2025-04-14"
    ]
    for model in models:
        preds = load_models_predictions([model])
        pairwise_comparison(compute_bootstrapped_scores(preds, trues, mlb, average="micro"))
        pairwise_comparison(compute_bootstrapped_scores(preds, trues, mlb, average="macro"))

if __name__ == '__main__':
    main()
