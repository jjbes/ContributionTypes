import json
import os

import torch

def generate_document(examples, separator=" "):
    print(separator)
    examples['document'] = examples['title'] + separator + examples['abstract']
    return examples

def generate_labels(examples, mlb=None):
    examples['labels'] = torch.Tensor(mlb.transform([examples['contribution_types']])[0])
    return examples

def tokenize_document(examples, tokenizer=None):
    return tokenizer(examples['document'], padding="max_length", truncation=True, max_length=512)

def preprocess_dataset(dataset):
    dataset = dataset.map(lambda x: generate_document(x))
    return dataset

def collate_documents(samples):
    return {
        "documents": [s["document"] for s in samples]
    }

def generate_typology_dice(typology, selected_keys=[]):
    parts = []
    for label_content in typology:
        label_parts = []
        for key in selected_keys:
            if key == "name":
                label_parts.append(f"- {label_content[key]}")
            elif key == "examples":
                examples = "\n".join(f'* "{item}"' for item in label_content[key])
                label_parts.append(f"\nExamples:\n{examples}")
            else:
                label_parts.append(str(label_content[key]))
        parts.append("\n".join(label_parts))

    separator = "\n" if selected_keys == ["name"] else "\n\n"
    return separator.join(parts)

def load_json_file(filepath):
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            return json.load(f)
    else:
        return {}

def save_results(results, seed, typology_name, file_name="", folder=""):
    if folder and not os.path.exists(folder):
        os.makedirs(folder)

    model_predictions = load_json_file("/".join([folder, file_name])) 

    if typology_name not in model_predictions:
        model_predictions[typology_name] = {}

    model_predictions[typology_name][seed] = results
    with open("/".join([folder, file_name]), "w") as f:
        json.dump(model_predictions, f, indent=2)