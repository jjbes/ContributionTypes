import glob 

from datasets import load_dataset

from utils.common import load_json_file, save_results

def load_typology(dataset):
    all_labels = [label for types in dataset['train']['contribution_types'] for label in types]
    return sorted(set(all_labels))

def format_prediction(prediction, typology):
    if not prediction:
        return []
    if isinstance(prediction, list):
        prediction = " ".join(prediction)
    return [label for label in typology if label.lower() in prediction.lower()]

def format(input_folder, output_folder):
    dataset = load_dataset(f"taln-ls2n/ARRContributions")
    typology = load_typology(dataset)

    for file in glob.glob(f"{input_folder}/*.json"):
        model_predictions = load_json_file(file)
        file_name = file.split("/")[-1]

        for typology_name, seed_preds in model_predictions.items():
            for seed, raw_predictions in seed_preds.items():
                formatted_predictions = [format_prediction(prediction, typology) for prediction in raw_predictions]
    
                save_results(formatted_predictions, seed, typology_name, file_name=file_name, folder=output_folder)