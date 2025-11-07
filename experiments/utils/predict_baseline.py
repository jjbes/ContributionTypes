import argparse
import random

from datasets import load_dataset
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multioutput import MultiOutputClassifier

from common import preprocess_dataset, save_results


nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
tokenizer = RegexpTokenizer(r'\w+')
stop_words = set(stopwords.words('english'))
stemmer = SnowballStemmer("english")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="taln-ls2n/ARRContributions")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    return args 

def stemmed_sentence(sentence: str):
    tokens = tokenizer.tokenize(sentence.lower())
    filtered_tokens = [word for word in tokens if word not in stop_words]
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
    return " ".join(stemmed_tokens)

def predict_tfidf(dataset, seed=0):
    X_train = [stemmed_sentence(item["document"]) for item in dataset["train"]]
    y_train = [item["contribution_types"] for item in dataset["train"]]

    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)

    mlb = MultiLabelBinarizer()
    y_train_encoded = mlb.fit_transform(y_train)

    model = MultiOutputClassifier(LogisticRegression(max_iter=1000, solver='liblinear', random_state=seed))
    model.fit(X_train_tfidf, y_train_encoded)

    X_test = [stemmed_sentence(item["document"]) for item in dataset["test"]]
    X_test_tfidf = vectorizer.transform(X_test)

    y_preds = model.predict(X_test_tfidf)
    y_preds = [list(pred) for pred in mlb.inverse_transform(y_preds)]

    save_results(
        y_preds,
        f"seed_{seed}",
        "tf-idf",
        file_name=f"baseline.json",
        folder="predictions"
    )

def predict_random(dataset, seed=0):
    random.seed(seed)

    y_train = [item["contribution_types"] for item in dataset["train"]]

    mlb = MultiLabelBinarizer()
    mlb.fit_transform(y_train)
    all_labels = list(mlb.classes_)

    X_test = [item["document"] for item in dataset["test"]]
    num_samples = len(X_test)
    y_preds = [random.sample(all_labels, k=random.randint(1, len(all_labels))) for _ in range(num_samples)]

    save_results(
        y_preds,
        f"seed_{seed}",
        "random",
        file_name=f"baseline.json",
        folder="predictions"
    )

def main(args):
    # Load and preprocess the dataset
    dataset = preprocess_dataset(load_dataset(args.dataset))
    predict_tfidf(dataset, seed=args.seed)
    predict_random(dataset, seed=args.seed)

if __name__ == "__main__":
    args = parse_args()
    main(args)
