from collections import Counter
import json 

from datasets import Dataset, load_from_disk

# Majority vote of multiple raters
def majority_vote(annotation):
    label_counter = Counter()
    for label in annotation:
        label_counter.update(label)
        threshold = len(annotation) / 2       
    majority_annotation = [label for label, count in label_counter.items() if count >= threshold]
    return majority_annotation

def json_to_matrix(raters_data, author_data):
    #Retrieve raters
    raters = set()
    for item in raters_data:
        for rater_dict in item:
            raters.update(rater_dict.keys())
    raters = sorted(raters)

    #Format raters annotations
    matrix = []
    for item in raters_data:
        row = {}

        for rater in raters:
            row[f'Rater_{rater}'] = ''

        for rater_dict in item:
            for rater_id, labels in rater_dict.items():
                row[f'Rater_{rater_id}'] = '; '.join(labels)
        matrix.append(row) 

    #Format authors annotations
    for row_idx, row in enumerate(matrix, 0):
        row["Author"] = '; '.join(author_data[row_idx])

    return matrix, raters

if __name__ == '__main__':
    arr_contributions = load_from_disk("../arr_contributions")

    with open('../data_analysis/annotations/annotations.json', 'r') as file:
        annotations_file = json.load(file)
    
    consensus = {id: majority_vote(annotations.values()) for id, annotations in annotations_file.items()}

    arr_contributions_annotated = []
    for article in arr_contributions["test"]:
        contribution_types = [item.replace(" and ", " & ") for item in consensus[article["acl_id"]]]#Fix annotation oversight
        article["contribution_types"] = contribution_types
        arr_contributions_annotated.append(article)

    # Update dataset
    arr_contributions["test_annotated"] = Dataset.from_list(arr_contributions_annotated)
    arr_contributions.save_to_disk("../arr_contributions_annotated")
