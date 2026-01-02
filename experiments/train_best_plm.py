import argparse
from functools import partial
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="taln-ls2n/ARRContributions")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="saved_models")
    parser.add_argument("--hub_model_id", type=str, default="taln-ls2n/ContriBERT-ACL")
    args = parser.parse_args()
    return args


def generate_document(examples, separator=" "):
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


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits))
    preds = (probs > 0.5).int()
    labels = labels.astype(int)

    f1_micro = f1_score(labels, preds, average="micro")
    f1_macro = f1_score(labels, preds, average="macro")

    return {"f1_micro": f1_micro, "f1_macro": f1_macro}


def train(model_path, tokenizer, tokenized_datasets, mlb, seed=None, batch_size=0, output_dir="./checkpoints"):
    if seed:
        set_seed(seed)

    training_args = TrainingArguments(
        output_dir=output_dir,
        save_strategy="epoch",
        logging_strategy="epoch",
        eval_strategy="epoch",
        report_to=[],
        learning_rate=1e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=50,
        weight_decay=0.01,
        load_best_model_at_end=True,
        seed=seed,
        save_total_limit=1,            
        metric_for_best_model="f1_micro",
        greater_is_better=True,
        push_to_hub=False,
        hub_model_id="taln-ls2n/ContriBERT-ACL",
        hub_token="TOKEN",
        hub_private_repo=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(mlb.classes_),
        problem_type="multi_label_classification",
    )

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
    )

    trainer.train()
    trainer.save_model(output_dir)
    return trainer


def train_best_of_5(dataset, model, batch_size=0, output_dir="saved_models", hub_model_id=None):
    seeds = range(5)
    best_seed = None
    best_score = -1
    best_trainer = None

    mlb = MultiLabelBinarizer()
    mlb.fit(dataset['train']['contribution_types'])

    tokenizer = AutoTokenizer.from_pretrained(model)
    dataset = dataset.map(partial(generate_document, separator=tokenizer.sep_token))
    dataset = dataset.map(partial(generate_labels, mlb=mlb))
    tokenized_datasets = dataset.map(partial(tokenize_document, tokenizer=tokenizer))
    tokenized_datasets.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    for seed in seeds:
        print(f"\n==== Training with seed {seed} ====")
        seed_dir = f"{output_dir}/seed_{seed}"

        trainer = train(model, tokenizer, tokenized_datasets, mlb, seed=seed, batch_size=batch_size, output_dir=seed_dir)
        val_results = trainer.evaluate(tokenized_datasets['validation'])

        f1_micro = val_results.get("eval_f1_micro", 0)
        print(f"Seed {seed} -> Validation F1_micro: {f1_micro:.4f}")

        if f1_micro > best_score:
            best_score = f1_micro
            best_seed = seed
            best_trainer = trainer

    print(f"\nBest seed: {best_seed} (F1_micro = {best_score:.4f})")

    test_results = best_trainer.evaluate(tokenized_datasets['test'])
    test_annotated_results = best_trainer.evaluate(tokenized_datasets['test_annotated'])

    print("Best model Test F1 (Test):", test_results)
    print("Best model Test F1 (Test expert-annotated):", test_annotated_results)

    if hub_model_id:
        print(f"\nUploading best model ({best_seed}) to {hub_model_id} ...")
        best_trainer.push_to_hub(token="TOKEN")

    return best_trainer, best_seed


def main(args):
    dataset = preprocess_dataset(load_dataset(args.dataset))
    train_best_of_5(
        dataset=dataset,
        model=args.model,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        hub_model_id=args.hub_model_id
    )


if __name__ == "__main__":
    args = parse_args()
    main(args)
