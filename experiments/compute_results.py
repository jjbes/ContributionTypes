
from collections import defaultdict
import glob
import json
import os

from datasets import load_dataset
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer
import seaborn as sns

from utils import format_preds


def compute_scores(evaluated_preds, trues):

    mlb = MultiLabelBinarizer().fit(trues) 
    trues_b = mlb.transform(trues)

    models_scores = {}

    for model_name, seed_preds in evaluated_preds.items():

        strategy_scores = defaultdict(list)
        for preds in seed_preds.values():

            preds_b = mlb.transform(preds)
            strategy_scores["P"].append(precision_score(trues_b, preds_b, zero_division=0, average="micro"))
            strategy_scores["R"].append(recall_score(trues_b, preds_b, zero_division=0, average="micro"))
            strategy_scores["F1 (micro)"].append(f1_score(trues_b, preds_b, zero_division=0, average="micro"))
            strategy_scores["F1 (macro)"].append(f1_score(trues_b, preds_b, zero_division=0, average="macro"))

        models_scores[f"{model_name}"] = {
            strategy: f"{np.mean(scores):.2f} $_{{\\pm {np.std(scores):.2f}}}$" for strategy, scores in strategy_scores.items()
        }

    return pd.DataFrame.from_dict(models_scores, orient="index").to_latex()

def compute_spider_data(evaluated_preds, trues):
    mlb = MultiLabelBinarizer().fit(trues) 
    trues_b = mlb.transform(trues)

    models_class_scores = {}

    for model_name, seed_preds in evaluated_preds.items():

        class_f1_scores = defaultdict(list)

        for preds in seed_preds.values():
            preds_b = mlb.transform(preds)
            report = classification_report(trues_b, preds_b, target_names=mlb.classes_, zero_division=0, output_dict=True)
            
            for label in mlb.classes_:
                class_f1_scores[label].append(report[label]["f1-score"])

        class_f1_avg = {label: np.mean(scores) for label, scores in class_f1_scores.items()}
        models_class_scores[f"{model_name}"] = class_f1_avg

    return models_class_scores

def plot_spider(model_scores, title, output_path=""):
    labels = list(next(iter(model_scores.values())).keys())
    shortened_labels = [label[:15] + '...' if len(label) > 15 else label for label in labels]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    sns.set_style("darkgrid")
    sns.set_context('paper', font_scale=1.6)

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    model_names = list(model_scores.keys())

    colors = sns.color_palette("colorblind", len(model_names))

    for i, model_name in enumerate(model_names):
        values = list(model_scores[model_name].values())
        values += values[:1]
        ax.plot(angles, values, label=model_name, color=colors[i % len(colors)], linewidth=2)
        ax.fill(angles, values, color=colors[i % len(colors)], alpha=0.2)

    ax.set_thetagrids(np.degrees(angles[:-1]), shortened_labels, fontsize=10)
    #ax.set_title(title, fontsize=16, fontweight='bold', y=1.08)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', fontsize=10, bbox_to_anchor=(1.1, 1.1))
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
    plt.close()


def load_models_predictions(folder="predictions"):
    predictions = defaultdict(dict)

    for filepath in glob.glob(os.path.join(folder, "*.json")):
        model_name = os.path.splitext(os.path.basename(filepath))[0]
        with open(filepath) as f:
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
    test_samples = dataset["test_annotated"]
    trues_annotated = test_samples["contribution_types"]

    # Initialize binarizer
    mlb = MultiLabelBinarizer()
    mlb.fit([typology])

    preds = load_models_predictions(folder="predictions")

    evaluated_preds = {
        "Authors":{"seed_0":trues},

        "Random": preds["baseline"]["random"],
        "TF-IDF": preds["baseline"]["tf-idf"],

        "BERT Base (Uncased)": preds["bert-base-uncased"]["base_typology"],
        "RoBERTa Base": preds["roberta-base"]["base_typology"],
        "SciBERT (SciVocab, Uncased)": preds["scibert_scivocab_uncased"]["base_typology"],
        "SPECTER2 Base": preds["specter2_base"]["base_typology"],

        "LLaMA 3.2 (3B Instruct) 0-Shot (base)": preds["Llama-3.2-3B-Instruct 0S"]["base_typology"],
        "LLaMA 3.2 (3B Instruct) 0-Shot (D)": preds["Llama-3.2-3B-Instruct 0S"]["D_typology"],
        "LLaMA 3.2 (3B Instruct) 0-Shot (DI)": preds["Llama-3.2-3B-Instruct 0S"]["DI_typology"],
        "LLaMA 3.2 (3B Instruct) 0-Shot (DIC)": preds["Llama-3.2-3B-Instruct 0S"]["DIC_typology"],
        "LLaMA 3.2 (3B Instruct) 0-Shot (DICE)": preds["Llama-3.2-3B-Instruct 0S"]["DICE_typology"],
        "LLaMA 3.2 (3B Instruct) 1-Shot (base)": preds["Llama-3.2-3B-Instruct 1S"]["base_typology"],
        "LLaMA 3.2 (3B Instruct) 1-Shot (D)": preds["Llama-3.2-3B-Instruct 1S"]["D_typology"],
        "LLaMA 3.2 (3B Instruct) 1-Shot (DI)": preds["Llama-3.2-3B-Instruct 1S"]["DI_typology"],
        "LLaMA 3.2 (3B Instruct) 1-Shot (DIC)": preds["Llama-3.2-3B-Instruct 1S"]["DIC_typology"],
        "LLaMA 3.2 (3B Instruct) 1-Shot (DICE)": preds["Llama-3.2-3B-Instruct 1S"]["DICE_typology"],
        "LLaMA 3.2 (3B Instruct) 3-Shots (base)": preds["Llama-3.2-3B-Instruct 3S"]["base_typology"],
        "LLaMA 3.2 (3B Instruct) 3-Shots (D)": preds["Llama-3.2-3B-Instruct 3S"]["D_typology"],
        "LLaMA 3.2 (3B Instruct) 3-Shots (DI)": preds["Llama-3.2-3B-Instruct 3S"]["DI_typology"],
        "LLaMA 3.2 (3B Instruct) 3-Shots (DIC)": preds["Llama-3.2-3B-Instruct 3S"]["DIC_typology"],
        "LLaMA 3.2 (3B Instruct) 3-Shots (DICE)": preds["Llama-3.2-3B-Instruct 3S"]["DICE_typology"],

        "Mistral 7B Instruct (v0.3) 0-Shot (base)": preds["Mistral-7B-Instruct-v0.3 0S"]["base_typology"],
        "Mistral 7B Instruct (v0.3) 0-Shot (D)": preds["Mistral-7B-Instruct-v0.3 0S"]["D_typology"],
        "Mistral 7B Instruct (v0.3) 0-Shot (DI)": preds["Mistral-7B-Instruct-v0.3 0S"]["DI_typology"],
        "Mistral 7B Instruct (v0.3) 0-Shot (DIC)": preds["Mistral-7B-Instruct-v0.3 0S"]["DIC_typology"],
        "Mistral 7B Instruct (v0.3) 0-Shot (DICE)": preds["Mistral-7B-Instruct-v0.3 0S"]["DICE_typology"],
        "Mistral 7B Instruct (v0.3) 1-Shot (base)": preds["Mistral-7B-Instruct-v0.3 1S"]["base_typology"],
        "Mistral 7B Instruct (v0.3) 1-Shot (D)": preds["Mistral-7B-Instruct-v0.3 1S"]["D_typology"],
        "Mistral 7B Instruct (v0.3) 1-Shot (DI)": preds["Mistral-7B-Instruct-v0.3 1S"]["DI_typology"],
        "Mistral 7B Instruct (v0.3) 1-Shot (DIC)": preds["Mistral-7B-Instruct-v0.3 1S"]["DIC_typology"],
        "Mistral 7B Instruct (v0.3) 1-Shot (DICE)": preds["Mistral-7B-Instruct-v0.3 1S"]["DICE_typology"],
        "Mistral 7B Instruct (v0.3) 3-Shots (base)": preds["Mistral-7B-Instruct-v0.3 3S"]["base_typology"],
        "Mistral 7B Instruct (v0.3) 3-Shots (D)": preds["Mistral-7B-Instruct-v0.3 3S"]["D_typology"],
        "Mistral 7B Instruct (v0.3) 3-Shots (DI)": preds["Mistral-7B-Instruct-v0.3 3S"]["DI_typology"],
        "Mistral 7B Instruct (v0.3) 3-Shots (DIC)": preds["Mistral-7B-Instruct-v0.3 3S"]["DIC_typology"],
        "Mistral 7B Instruct (v0.3) 3-Shots (DICE)": preds["Mistral-7B-Instruct-v0.3 3S"]["DICE_typology"],

        "GPT-4.1 (2025-04-14) 0-Shot (base)": preds["gpt-4.1-2025-04-14 0S"]["base_typology"],
        "GPT-4.1 (2025-04-14) 0-Shot (D)": preds["gpt-4.1-2025-04-14 0S"]["D_typology"],
        "GPT-4.1 (2025-04-14) 0-Shot (DI)": preds["gpt-4.1-2025-04-14 0S"]["DI_typology"],
        "GPT-4.1 (2025-04-14) 0-Shot (DIC)": preds["gpt-4.1-2025-04-14 0S"]["DIC_typology"],
        "GPT-4.1 (2025-04-14) 0-Shot (DICE)": preds["gpt-4.1-2025-04-14 0S"]["DICE_typology"],
        "GPT-4.1 (2025-04-14) 1-Shot (base)": preds["gpt-4.1-2025-04-14 1S"]["base_typology"],
        "GPT-4.1 (2025-04-14) 1-Shot (D)": preds["gpt-4.1-2025-04-14 1S"]["D_typology"],
        "GPT-4.1 (2025-04-14) 1-Shot (DI)": preds["gpt-4.1-2025-04-14 1S"]["DI_typology"],
        "GPT-4.1 (2025-04-14) 1-Shot (DIC)": preds["gpt-4.1-2025-04-14 1S"]["DIC_typology"],
        "GPT-4.1 (2025-04-14) 1-Shot (DICE)": preds["gpt-4.1-2025-04-14 1S"]["DICE_typology"],
        "GPT-4.1 (2025-04-14) 3-Shots (base)": preds["gpt-4.1-2025-04-14 3S"]["base_typology"],
        "GPT-4.1 (2025-04-14) 3-Shots (D)": preds["gpt-4.1-2025-04-14 3S"]["D_typology"],
        "GPT-4.1 (2025-04-14) 3-Shots (DI)": preds["gpt-4.1-2025-04-14 3S"]["DI_typology"],
        "GPT-4.1 (2025-04-14) 3-Shots (DIC)": preds["gpt-4.1-2025-04-14 3S"]["DIC_typology"],
        "GPT-4.1 (2025-04-14) 3-Shots (DICE)": preds["gpt-4.1-2025-04-14 3S"]["DICE_typology"],

        "GPT-4.1 (2025-04-14) 3-Shots + intro (base)": preds["gpt-4.1-2025-04-14 3S intro"]["base_typology"],
        "GPT-4.1 (2025-04-14) 3-Shots + intro (DICE)": preds["gpt-4.1-2025-04-14 3S intro"]["DICE_typology"],
    }
    print(compute_scores(evaluated_preds, trues_annotated))

    preds_groups = {
        "Authors": {"seed_0":trues},
        "TF-IDF": preds["baseline"]["tf-idf"],
        "SciBERT": preds["scibert_scivocab_uncased"]["base_typology"],
        "Mistral-7B-Instruct-v0.3 (3-Shots) & DIC ": preds["Mistral-7B-Instruct-v0.3 3S"]["DIC_typology"],
        "Llama-3.2-3B-Instruct (1-Shot) & DI": preds["Llama-3.2-3B-Instruct 1S"]["DI_typology"],
        "GPT-4.1 (1-Shot) & D": preds["gpt-4.1-2025-04-14 1S"]["D_typology"],
    }
    preds = compute_spider_data(preds_groups, trues)
    plot_spider(compute_spider_data(preds_groups, trues_annotated), "F1 Performance per Label", output_path="outputs/per_labels_f1_consensus.pdf")

if __name__ == '__main__':
    main()



