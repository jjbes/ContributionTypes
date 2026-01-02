import argparse
from functools import partial

from datasets import load_dataset
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score
import torch

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import (
    generate_document, 
    generate_labels, 
    preprocess_dataset,
    save_results, 
    tokenize_document,
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--file_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="taln-ls2n/ARRContributions")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    return args 


def predict(trainer, test_dataset, mlb):
    predictions_output = trainer.predict(test_dataset)
    logits = predictions_output.predictions
    probs = torch.sigmoid(torch.tensor(logits))
    preds = (probs > 0.5).int()
    preds = mlb.inverse_transform(preds)

    return preds

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.sigmoid(torch.tensor(logits))
    preds = (probs > 0.5).int()
    labels = labels.astype(int)

    f1_micro = f1_score(labels, preds, average="micro")
    f1_macro = f1_score(labels, preds, average="macro")

    return {"f1_micro": f1_micro, "f1_macro": f1_macro}

def train(model_path, tokenized_datasets, mlb, seed=0, batch_size=0):
    set_seed(seed)
    trainer = Trainer(
        model=AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=len(mlb.classes_),
            problem_type="multi_label_classification",
        ),
        args=TrainingArguments(
            output_dir='./checkpoints',
            save_strategy="epoch",
            logging_strategy="epoch",
            eval_strategy="epoch",
            report_to=[],
            learning_rate=1e-5,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=20,
            metric_for_best_model="f1_micro",
            greater_is_better=True,
            save_total_limit=1,
            weight_decay=0.01,
            load_best_model_at_end=True,
            seed=seed,
        ),
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
    )
    trainer.train()
    return trainer


def train_and_predict_model_seed(dataset, model, file_name, batch_size=0, seed=0):
    mlb = MultiLabelBinarizer()
    mlb.fit(dataset['train']['contribution_types'])

    tokenizer = AutoTokenizer.from_pretrained(model)        

    dataset = dataset.map(partial(generate_document, separator=tokenizer.sep_token))
    dataset = dataset.map(partial(generate_labels, mlb=mlb))
    tokenized_datasets = dataset.map(partial(tokenize_document, tokenizer=tokenizer))
    tokenized_datasets.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    trainer = train(model, tokenized_datasets, mlb, seed=seed, batch_size=batch_size)
    preds = predict(trainer, tokenized_datasets["test"], mlb)

    save_results(preds, f"seed_{seed}", "base_typology", file_name=f"{file_name}.json", folder="predictions")
    save_results(trainer.state.log_history, f"seed_{seed}", "base_typology", file_name=f"{file_name}.json", folder="plms_log_history")

def main(args):
    dataset = preprocess_dataset(load_dataset(args.dataset))
    train_and_predict_model_seed(
        dataset, 
        args.model, 
        args.file_name, 
        batch_size=args.batch_size, 
        seed=args.seed
    )

if __name__ == "__main__":
    args = parse_args()
    main(args)