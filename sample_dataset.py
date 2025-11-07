import json
import random
from datasets import load_dataset
from collections import Counter

#Sample a minium of n labels per class
def sample_n_labels(data, n_labels=1):
    unique_labels = set(label for labels in data["contribution_types"] for label in labels)
    ids = list(range(len(data)))
    random.shuffle(ids)

    counter = Counter()
    samples = []

    for i in ids:
        sample = data.select([i]).to_list()[0]
    
        # Add sample if label count is below n_labels
        if any(counter[label] < n_labels for label in sample["contribution_types"]) and sample not in samples:
            samples.append(sample)
            counter.update(sample["contribution_types"])

        # Stop when n_labels is met
        if all(counter[label] >= n_labels for label in unique_labels) :
            break

    return samples

if __name__ == "__main__":
    arr_contributions = load_dataset("taln-ls2n/ARRContributions")
    test = arr_contributions['train']

    samples = sample_n_labels(test, 1)

    for sample in samples:
        sample["article_content"] = json.loads(sample["article_content"])

    with open("samples.json", "w") as f:
        json.dump(samples, f, indent=4)