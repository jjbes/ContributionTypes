import itertools
from collections import Counter

from datasets import load_dataset
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def count_labels(X):
    return Counter(itertools.chain.from_iterable(X))

def plot_distribution(counters, splits, labels, output_path='', total_dataset_size=2050):
    plt.figure(figsize=(8, 8))
    sns.set_style("ticks")
    sns.set_context('paper', font_scale=1.8)

    shortened_labels = [label[:12] + '...' if len(label) > 15 else label for label in labels]

    bottoms = [0] * len(labels)

    colors = ['#6557f7', '#8191EF', '#B7C0F6']

    for i, split in enumerate(splits):
        counts = [counters[split][label] for label in labels]
        percentages = [(count / total_dataset_size * 100 if total_dataset_size > 0 else 0) for count in counts]

        bars = plt.bar(shortened_labels, percentages, bottom=bottoms, color=colors[i], label=split)

        for rect, count, bottom in zip(bars, counts, bottoms):
            x_pos = rect.get_x() + rect.get_width() / 2

            if i == 0 :
                y_pos = rect.get_height()/ 2
                color = 'white'
            else:
                if rect.get_height() > 1:
                    y_pos = bottom + rect.get_height() / 2
                    color = 'white'
                else:
                    y_pos = bottom + rect.get_height() + (i*1.1)  # prevent label overlap
                    color = 'black'

            plt.text(
                x_pos,
                y_pos,
                str(count),
                ha='center',
                va='center',
                fontsize=11,
                color=color,
                weight='bold'
            )

        bottoms = [bottoms[j] + percentages[j] for j in range(len(percentages))]

    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Percentage of Total Dataset (%)")
    plt.title("Distribution of Contribution Types by Dataset Split")
    plt.legend(title="Dataset Split")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
    #plt.show()

def plot_irpl(imbalance_ratio, labels, output_path=''):
    plt.figure(figsize=(8, 7))
    sns.set_style("ticks")
    sns.set_context('paper', font_scale=2)

    labels, values = zip(*sorted(imbalance_ratio.items(), key=lambda x: x[1], reverse=True))
    shortened_labels = [label[:12] + '...' if len(label) > 15 else label for label in labels]

    bars = plt.barh(shortened_labels, values, color="#ffbd5b")

    # Add values at the end of bars
    for bar in bars:
        value = bar.get_width()
        value = f"{int(value)}" if value.is_integer() else f"{value:.1f}"

        plt.text(
            bar.get_width() / 2,                  # center horizontally
            bar.get_y() + bar.get_height() / 2,   # center vertically
            value, 
            va='center', 
            ha='center', 
            fontsize=16,
            color='white',
            weight='bold'
        )

    plt.xlabel("IRperLabel")
    plt.title("Label-wise imbalance ratio", weight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.gca().invert_yaxis()  # Highest values on top

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path)
    #plt.show()

def get_cardinality(contributions_types):
    labels_number = [len(labels) for labels in contributions_types]
    cardinality, std = np.mean(labels_number), np.std(labels_number)
    return cardinality, std

if __name__ == "__main__":
    arr_contributions = load_dataset("taln-ls2n/ARRContributions")

    splits = ['train', 'validation', 'test']

    contributions_types = []
    for split in splits:
        contributions_types.extend(arr_contributions[split]['contribution_types'])

    contributions_types_flat = list(itertools.chain.from_iterable(contributions_types))
    unique_labels = list(sorted(set(contributions_types_flat)))

    # Distribution
    counters = {split: count_labels(arr_contributions[split]["contribution_types"]) for split in splits}
    plot_distribution(counters, splits, unique_labels, output_path='outputs/contribution_types_distribution.pdf')

    # Cardinality + Density
    cardinality, std = get_cardinality(contributions_types)
    density = cardinality / len(unique_labels)

    # IRpl + MeanIR
    label_counts = Counter(contributions_types_flat)
    max_freq = max(label_counts.values())
    label_wise_imbalance_ratio = {label: round(max_freq / freq, 2) 
                   for label, freq in label_counts.items()}
    mean_ir = np.mean(list(label_wise_imbalance_ratio.values()))
    plot_irpl(label_wise_imbalance_ratio, unique_labels, output_path='outputs/contribution_types_IRpl.pdf')

    print(f"Unique labels: {len(unique_labels)}")
    print(f"Cardinality: x̄ = {cardinality:.2f}; σ = {std:.2f}")
    print(f"Density: {density:.2f}")
    print(f"MeanIR: {mean_ir:.2f}")