import argparse
import json
import os
import time

from datasets import load_dataset
from tqdm import tqdm
from openai import OpenAI

from common import (
    generate_typology_dice,
    preprocess_dataset,
    save_results, 
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="taln-ls2n/ARRContributions")
    parser.add_argument("--instructions", type=str, required=True)
    parser.add_argument("--typology", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--file_name", type=str, required=True)
    parser.add_argument("--k_shots", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    return args 


def request_model(client, model_name, messages, seed):
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=128,
        temperature=0,
        top_p=0,
        presence_penalty=0,
        seed=seed
    )
    return response.choices[0].message.content.strip()


def generate_predictions(messages, model_name, seed=0, max_retries=3, retry_delay=5):
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    for attempt in range(max_retries):
        try:
            preds = request_model(client, model_name, messages, seed)
            return preds

        except Exception as e:
            print(f"Attempt {attempt}/{max_retries} failed: {e}")
            if attempt == max_retries:
                print("Max retries reached. Skipping sample.")
                return []
            time.sleep(retry_delay)


def run_model_seed(dataset, model_name, file_name, instructions, typology, seed=0, k_shots=0, extra_content=False):   
    typologies = {
        "base_typology": ["name"],
        "D_typology": ["name", "description"],
        "DI_typology": ["name", "description", "implementation"],
        "DIC_typology": ["name", "description", "implementation", "clarification"],
        "DICE_typology": ["name", "description", "implementation", "clarification", "examples"]
    }

    for typology_name, keys in typologies.items():
        #Build typologies strategies using DICE pattern
        typology_instructions = generate_typology_dice(typology, selected_keys=keys)
        preds = []

        for sample in tqdm(dataset["test"], desc=f"{model_name}, typology:{typology_name}, seed:{seed}, k_shots:{k_shots}"):
            #Initialize instructions
            messages = [
                {"role": "system", "content": "Follow the provided instructions. Reply ONLY the list of labels from the typology applicable to the scientific paper, no explanation"},
                {"role": "user", "content": instructions},
                {"role": "assistant", "content": "I will follow these instructions. Please provide the typology."},
                {"role": "user", "content": typology_instructions},
                {"role": "assistant", "content": "I will use this typology. Please provide the scientific paper."},
            ]

            #Handle few-shots when requested
            for i in range(k_shots):
                messages.extend([
                    {"role": "user", "content": dataset["train"][i]["document"]},
                    {"role": "assistant", "content": f"Here is the list of contribution types present in the scientific paper: {dataset["train"][i]["contribution_types"]}"},
                ])

            #Current document to process
            document = sample["document"]
            if extra_content:
                article_content = json.loads(sample["article_content"])
                intro = " ".join(list(article_content[0].values())[0])
                document = f"{document}\n{intro}"

            messages.extend([
                {"role": "user", "content": document},
                {"role": "assistant", "content": "Here is the list of contribution types present in the scientific paper:"},
            ])
            pred = generate_predictions(messages, model_name, seed=seed)

            preds.append(pred)

        save_results(preds, f"seed_{seed}", typology_name, file_name=f"{file_name}.json", folder="predictions_raw")


def main(args):
    with open(args.instructions, "r", encoding="utf-8") as f:
        instructions = f.read()
    with open(args.typology, "r", encoding="utf-8") as f:
        typology = json.load(f)

    dataset = preprocess_dataset(load_dataset(args.dataset))

    run_model_seed(dataset, args.model, args.file_name, instructions, typology, seed=args.seed, k_shots=args.k_shots)


if __name__ == "__main__":
    args = parse_args()
    main(args)