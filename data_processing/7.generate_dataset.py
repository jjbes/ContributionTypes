import json

from datasets import Dataset, DatasetDict
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

def stratified_split(X, y, random_state=0):
    # Get a 80% split on train
    msss1 = MultilabelStratifiedShuffleSplit(train_size=0.8, test_size=0.2, n_splits=1, random_state=random_state)
    train_index, remaining_index = next(msss1.split(X, y))

    # Get a 50% split among validation and test 
    msss2 = MultilabelStratifiedShuffleSplit(train_size=0.5, test_size=0.5, n_splits=1, random_state=random_state)    
    val_index, test_index = next(msss2.split(X[remaining_index], y[remaining_index]))
    return  {
        "train": X[train_index].tolist(),
        "validation": X[remaining_index][val_index].tolist(),
        "test": X[remaining_index][test_index].tolist()
    }

if __name__ == "__main__":
    with open("artifacts/papers_aligned+content.json", "r") as file:
        papers_aligned =  json.load(file)

    mlb = MultiLabelBinarizer()
    X = np.array(list(papers_aligned.values()))
    y = np.array(mlb.fit_transform([doc['contribution_types'] for doc in papers_aligned.values()]))
    
    splits = stratified_split(X, y, random_state=0)

    arr_contributions = DatasetDict({
        name: Dataset.from_list(split)
        for name, split in splits.items()
    })

    arr_contributions.save_to_disk(f"../arr_contributions")