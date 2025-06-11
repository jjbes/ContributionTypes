import json
from collections import defaultdict

def format_data(data):
    formated_data = {}

    for item in data:
        acl_id = item["data"]["acl_id"]
        gt = [i.replace("&", "and") for i in item["data"]["contribution_types"]]
        formated_data[acl_id] = {}

        label_to_annotators = defaultdict(set)
        annotator_ids = set()

        for annotation in item["annotations"]:
            labels = annotation["result"][0]["value"]["choices"]
            is_author = annotation["ground_truth"]
            annotator_id = "author" if is_author else f"rater_{annotation['completed_by']['id']}"

            formated_data[acl_id][annotator_id] = labels
            annotator_ids.add(annotator_id)

            for label in labels:
                label_to_annotators[label].add(annotator_id)

        assert set(gt) == set(formated_data[acl_id]["author"])
    return formated_data

if __name__ == "__main__":

    with open('export_149997_project-149997-at-2025-10-03-15-34-dbbafb2b.json') as json_data:
        data = json.load(json_data)
    with open('annotations/preliminary_annotations.json', 'w') as f:
        json.dump(format_data(data), f, indent=2)

    with open('export_173639_project-173639-at-2025-10-04-14-42-ae2f2b76.json') as json_data:
        data = json.load(json_data)
    with open('annotations/annotations.json', 'w') as f:
        json.dump(format_data(data), f, indent=2)
