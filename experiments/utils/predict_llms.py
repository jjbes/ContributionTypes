import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed
)

from common import (
    collate_documents,
    generate_typology_dice,
    preprocess_dataset,
    save_results,
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="taln-ls2n/ARRContributions")
    parser.add_argument("--instructions", type=str, required=True)
    parser.add_argument("--typology", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True) 
    parser.add_argument('--model_folder', type=str, required=True)
    parser.add_argument('--file_name', type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--k_shots", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    return args 

def generate_batch_predictions(model, processor, inputs):
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=128,
            do_sample=False,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            pad_token_id=processor.eos_token_id if hasattr(processor, "eos_token_id") else None 
        )

    predictions = []
    for output in outputs:
        generated = output[inputs["input_ids"].shape[1]:]
        decoded = processor.decode(generated, skip_special_tokens=True).strip()
        predictions.append(decoded)
    return predictions


def run_model_inference(dataset, instructions, typology, model_name, model_folder, file_name, batch_size=1, nb_shots=0, seed=0):
    #Set experimental seed
    set_seed(seed)

    #Data loader 
    test_loader = DataLoader(
        dataset["test"], batch_size=batch_size, shuffle=False, collate_fn=collate_documents
    )

    #Model
    model_path = os.path.join(model_folder, model_name) if model_folder else model_name
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    #Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    #DICE patterns
    typology_strats = {
        "base_typology": ["name"],
        "D_typology": ["name", "description"],
        "DI_typology": ["name", "description", "implementation"],
        "DIC_typology": ["name", "description", "implementation", "clarification"],
        "DICE_typology": ["name", "description", "implementation", "clarification", "examples"]
    }

    for typology_name, keys in typology_strats.items():
        #Build typologies strategies using DICE pattern
        typology_instructions = generate_typology_dice(typology, selected_keys=keys)
        preds = []

        for batch in tqdm(test_loader, desc=f"{model_name}, typology:{typology_name}, seed:{seed}, nb_shots:{nb_shots}"):
            batch_messages = []
            
            for doc in batch["documents"]:
                #Initialize instructions
                messages = [
                    {"role": "system", "content": "Follow the provided instructions. Reply ONLY the list of labels from the typology applicable to the scientific paper, no explanation"},
                    {"role": "user", "content": instructions},
                    {"role": "assistant", "content": "I will follow these instructions. Please provide the typology."},
                    {"role": "user", "content": typology_instructions},
                    {"role": "assistant", "content": "I will use this typology. Please provide the scientific paper."},
                ]

                #Handle few-shots when requested
                for i in range(nb_shots):
                    messages.extend([
                        {"role": "user", "content": dataset["train"][i]["document"]},
                        {"role": "assistant", "content": f"Here is the list of contribution types present in the scientific paper: {dataset["train"][i]["contribution_types"]}"},
                    ])

                #Current document to process
                messages.extend([
                    {"role": "user", "content": doc},
                    {"role": "assistant", "content": "Here is the list of contribution types present in the scientific paper:"},
                ])
                batch_messages.append(messages)
            
            #Format chat history to inputs
            inputs = tokenizer.apply_chat_template(
                batch_messages, tokenize=True, return_dict=True, return_tensors="pt", padding=True, continue_final_message=True
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            
            #Generate predictions
            batch_preds = generate_batch_predictions(model, tokenizer, inputs)
            preds.extend(batch_preds)

        # Save results to file
        save_results(
            preds,
            f"seed_{seed}",
            typology_name,
            file_name=f"{file_name}.json",
            folder="predictions_raw"
        )


def main(args):
    dataset = preprocess_dataset(load_dataset(args.dataset))

    with open(args.instructions, "r", encoding="utf-8") as f:
        instructions = f.read()
    with open(args.typology, "r", encoding="utf-8") as f:
        typology = json.load(f)

    run_model_inference(
        dataset,
        instructions, 
        typology, 
        args.model_name, 
        args.model_folder, 
        args.file_name,
        batch_size=args.batch_size, 
        nb_shots=args.k_shots, 
        seed=args.seed, 
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
