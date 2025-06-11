import numpy as np
import krippendorff
from collections import defaultdict
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

def extract_metadata(data):
    items = sorted(data.keys())
    raters = sorted({r for ratings in data.values() for r in ratings})
    labels = sorted({l for ratings in data.values() for ls in ratings.values() for l in ls})
    return items, raters, labels


def build_matrix_all_labels(data, raters, labels):
    units = defaultdict(dict)
    for item, ratings in data.items():
        for rater, r_labels in ratings.items():
            for label in labels:
                if label in r_labels:
                    units[(item, label)][rater] = 1
                elif rater in ratings:
                    units[(item, label)].setdefault(rater, 0)
    matrix = []
    for rater in raters:
        row = [units[unit].get(rater, np.nan) for unit in units]
        matrix.append(row)

    return np.ma.masked_invalid(np.array(matrix))


def build_matrix_per_label(data, raters, items, label):
    matrix = []
    for rater in raters:
        row = []
        for item in items:
            rated_labels = data.get(item, {}).get(rater)
            if rated_labels is not None:
                row.append(1 if label in rated_labels else 0)
            else:
                row.append(np.nan)
        matrix.append(row)
    return np.ma.masked_invalid(np.array(matrix))

def compute_krippendorff(data, include_raters=None):
    if include_raters:
        data = filter_data_by_raters(data, include_raters)
    _, raters, labels = extract_metadata(data)
    matrix = build_matrix_all_labels(data, raters, labels)
    return krippendorff.alpha(reliability_data=matrix, level_of_measurement='nominal')

def filter_data_by_raters(data, include_raters=None):
    filtered_data = {}
    for item, ratings in data.items():
        if include_raters is not None:
            ratings = {r: v for r, v in ratings.items() if r in include_raters}

        if ratings:
            filtered_data[item] = ratings

    return filtered_data


def compute_pairwise_krippendorff_alpha(data):
    _, raters, _ = extract_metadata(data)
    n = len(raters)
    matrix = np.full((n, n), np.nan)

    for i in range(n):
        for j in range(i, n):
            if i == j:
                matrix[i, j] = 1.0
            else:
                pair_data = filter_data_by_raters(data, include_raters=[raters[i], raters[j]])
                _, pair_raters, labels = extract_metadata(pair_data)
                if len(pair_raters) < 2:
                    alpha = np.nan
                else:
                    m = build_matrix_all_labels(pair_data, pair_raters, labels)
                    try:
                        alpha = krippendorff.alpha(reliability_data=m, level_of_measurement='nominal')
                    except Exception:
                        alpha = np.nan
                matrix[i, j] = alpha
                matrix[j, i] = alpha

    return matrix, raters


def compute_krippendorff_alpha_per_label(data):
    items, raters, labels = extract_metadata(data)
    result = {}
    for label in labels:
        matrix = build_matrix_per_label(data, raters, items, label)
        alpha = krippendorff.alpha(reliability_data=matrix, level_of_measurement='nominal')
        result[label] = alpha
    return pd.Series(result).sort_index()


def compute_rating_percentage_per_rater_label_df(data):
    raters = sorted({r for ratings in data.values() for r in ratings})
    labels = sorted({l for ratings in data.values() for ls in ratings.values() for l in ls})

    print(raters, labels)

    counts = {rater: {label: 0 for label in labels} for rater in raters}
    item_counts = {rater: 0 for rater in raters}

    for item_ratings in data.values():
        for rater, labels_list in item_ratings.items():
            item_counts[rater] += 1
            for label in labels_list:
                counts[rater][label] += 1

    df = pd.DataFrame.from_dict(counts, orient='index', columns=labels)
    df.index.name = 'Label'
    df_percent = df.div(pd.Series(item_counts), axis=0) * 100
    return df_percent.round(2).sort_index()


def compute_mean_annotation_cardinality_per_annotator(data):
    annotator_item_counts = defaultdict(list)

    for item_ratings in data.values():
        for rater, labels_list in item_ratings.items():
            annotator_item_counts[rater].append(len(labels_list))

    mean_cardinality = {
        rater: np.mean(label_counts) for rater, label_counts in annotator_item_counts.items()
    }

    return pd.Series(mean_cardinality).sort_index().round(2)


def compute_agreement_by_conference(data):
    results = {}
    confs = sorted(set([title.split('.')[1] for title in data.keys()]))

    for conf in confs:
        subset = {
            paper: ratings
            for paper, ratings in data.items()
            if conf.lower() in paper.lower()
        }
        if conf not in results:
            results[conf] = {}
        
        alpha = compute_krippendorff(subset)
        results[conf] = alpha
    return pd.Series(results).sort_index()

def plot_and_save_heatmap_matrix(matrix, labels, filename):
    sns.set_context('paper', font_scale=1.8)
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)

    plt.figure(figsize=(10, 8))
    cmap = LinearSegmentedColormap.from_list("custom", ['#ffffff', '#3651e5'])
    sns.heatmap(matrix, annot=True, mask=mask, fmt=".2f", cmap=cmap, 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': "Krippendorff's Alpha"}, linewidths=0.5, square=True)
    
    plt.title("Pairwise Krippendorff's Alpha Agreement")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_label_distribution_per_rater(df, filename, normalize=False):
    sns.set_context('paper', font_scale=1.8)
    if normalize:
        df = df.div(df.sum(axis=0), axis=1) * 100
    colors = ['#6557f7', '#f78e57', '#f75d57', '#91b4f7','#c9a1f7']
    ax = df.T.plot(kind='bar', stacked=True, figsize=(10, 8), color=colors)

    short_labels = [label[:12] + '...' if len(label) > 10 else label for label in df.columns]
    ax.set_xticklabels(short_labels, rotation=45, ha='right')
    
    plt.ylabel('Percentage (%)')
    plt.xlabel('Label')
    plt.xticks(rotation=45, ha='right')
    if not normalize:
        plt.title('Proportion of a label among all annotated documents')
        plt.legend(
            title='Rater',
            loc='upper right',
            frameon=True,
            fontsize='small',
            title_fontsize='small'
        )
    else:
        plt.title('Normalized proportion of a label among all annotated documents')
        ax.get_legend().remove()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def compute_author_mismatch_stats(data, labels_of_interest):
    stats = []

    for label_of_interest in labels_of_interest:
        mismatched_count = 0
        total_count = 0

        for item, ratings in data.items():
            author_labels = ratings["author"]
            if label_of_interest in author_labels:
                other_raters = {
                    rater: labels for rater, labels in ratings.items() if rater != "author"
                }

                if len(other_raters) >= 2:
                    total_count += 1
                    if not any(label_of_interest in labels for labels in other_raters.values()):
                        mismatched_count += 1
        percentage = (mismatched_count / total_count * 100) if total_count > 0 else 0

        stats.append({
            "label": label_of_interest,
            "percentage": round(percentage, 1),
            "mismatched": mismatched_count,
            "total": total_count
        })

    return stats


def plot_author_mismatch_bar_chart(stats, filename=""):
    sns.set_context('paper', font_scale=1.8)
    labels = [s["label"] for s in stats]
    labels = [label[:12] + '...' if len(label) > 15 else label for label in labels]
    percentages = [s["percentage"] for s in stats]
    counts = [f"{s['mismatched']}/{s['total']}" for s in stats]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, percentages, color='#6557f7')

    # Add count labels above bars
    for bar, count_label in zip(bars, counts):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 1, f"{count_label}", 
                 ha='center', va='bottom', fontsize=10)

    plt.ylim(0, max(percentages) + 10)
    plt.ylabel("Mismatch Percentage (%)")
    plt.title("Author-only Labels Not Found in Any Expert Annotations (≥2 Experts)")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def load_annotations(file_path):
    with open(file_path, 'r') as file:
        annotations = json.load(file)   
    file.close()
    return annotations



if __name__ == "__main__":
    annotations = load_annotations('annotations/annotations.json')
    annotations_llm = load_annotations('annotations/annotations+llm.json')

    #Alpha
    alpha = compute_krippendorff(annotations)
    print(f"Krippendorff's alpha: {alpha:.4f}")

    #Pairwise Alpha
    matrix, raters = compute_pairwise_krippendorff_alpha(annotations)
    plot_and_save_heatmap_matrix(matrix, raters, "outputs/pairwise_annotations.pdf")

    #Per-label Alpha
    print("\nAlpha per label")
    per_label = compute_krippendorff_alpha_per_label(annotations)
    print(per_label)

    #Compute rating percentages per rater
    df_rater_label_percent = compute_rating_percentage_per_rater_label_df(annotations)
    plot_label_distribution_per_rater(df_rater_label_percent, "outputs/per_labels_percentage.pdf")
    plot_label_distribution_per_rater(df_rater_label_percent, "outputs/per_labels_percentage_normalized.pdf", normalize=True)

    #Per-conference Alpha
    print("\nAlpha per conference")
    conference_alphas = compute_agreement_by_conference(annotations)
    print(conference_alphas)

    #Alpha authors vs raters vs llms
    print("\nComparing raters vs authors vs LLM")
    print(f"Raters: {compute_krippendorff(annotations_llm, include_raters=["rater_62471", "rater_62953", "rater_70661", "rater_78138"]):.4f}")
    print(f"Raters+Authors: {compute_krippendorff(annotations_llm, include_raters=["author", "rater_62471", "rater_62953", "rater_70661", "rater_78138"]):.4f}")
    print(f"LLM+Raters (Base): {compute_krippendorff(annotations_llm, include_raters=["llm_base", "rater_62471", "rater_62953", "rater_70661", "rater_78138"]):.4f}")
    print(f"LLM+Raters (DICE): {compute_krippendorff(annotations_llm, include_raters=["llm_dice", "rater_62471", "rater_62953", "rater_70661", "rater_78138"]):.4f}")
    print(f"LLM+Authors (Base): {compute_krippendorff(annotations_llm, include_raters=["author", "llm_base"]):.4f}")
    print(f"LLM+Authors (DICE): {compute_krippendorff(annotations_llm, include_raters=["author", "llm_dice"]):.4f}")

    #Label cardinality
    print("\nLabel cardinality")
    print(compute_mean_annotation_cardinality_per_annotator(annotations_llm))

    labels_to_check= [
        'Approaches to low-resource settings',
        'Approaches low compute settings-efficiency',
        'Data resources',
        'Data analysis'
        'Model analysis and interpretability', 
        'NLP engineering experiment',
        "Publicly available software and/or pre-trained models",
        'Position papers',
        'Reproduction study',
        'Surveys',
        'Theory'
        ]
    stats = compute_author_mismatch_stats(annotations, labels_to_check)
    plot_author_mismatch_bar_chart(stats, "outputs/mismatch_label.pdf")