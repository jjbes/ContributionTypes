from collections import Counter
import json 

from datasets import Dataset, load_from_disk

# Majority vote of multiple raters
def majority_vote(annotation, exclude=("Author",), min_votes=1):
    votes = [set(labels) for rater, labels in annotation.items() if rater not in exclude]
    counts = Counter(label for labels in votes for label in labels)
    return sorted(label for label, n in counts.items() if n >= min_votes)

if __name__ == '__main__':
    arr_contributions = load_from_disk("../arr_contributions")

    with open('../data_analysis/annotations/annotations.json', 'r') as file:
        annotations_file = json.load(file)
    
    consensus = {id: majority_vote(annotations) for id, annotations in annotations_file.items()}

    arr_contributions_annotated = []
    for article in arr_contributions["test"]:
        contribution_types = [item.replace(" and ", " & ") for item in consensus[article["acl_id"]]]#Fix annotation oversight
        article["contribution_types"] = contribution_types
        arr_contributions_annotated.append(article)

    # Update dataset
    arr_contributions["test_annotated"] = Dataset.from_list(arr_contributions_annotated)
    arr_contributions.save_to_disk("../arr_contributions_annotated")
