import json

from datasets import load_dataset

if __name__ == "__main__":
    with open('annotations/annotations.json', 'r') as f:
        annotations = json.load(f)

    arr_contributions = load_dataset("taln-ls2n/ARRContributions")
    acl_ids = arr_contributions["test"]["acl_id"]

    with open('../experiments/predictions/gpt-4.1-2025-04-14_(0-shot).json', 'r') as f:
        preds = json.load(f)

    preds_base = preds["base_typology"]["seed_0"]
    for key, value in zip(acl_ids, preds_base):
        annotations[key]["llm_base"] = value

    preds_dice = preds["DICE_typology"]["seed_0"]
    for key, value in zip(acl_ids, preds_dice):
        annotations[key]["llm_dice"] = value

    with open('annotations/annotations+llm.json', 'w') as f:
        json.dump(annotations, f, indent=2)