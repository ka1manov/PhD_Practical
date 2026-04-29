from datasets import load_dataset
from typing import Tuple, List


def load_agnews() -> Tuple[List[str], List[int], List[str], List[int]]:
    ds = load_dataset("ag_news")
    train_texts = [x["text"] for x in ds["train"]]
    train_labels = [x["label"] for x in ds["train"]]
    test_texts = [x["text"] for x in ds["test"]]
    test_labels = [x["label"] for x in ds["test"]]
    return train_texts, train_labels, test_texts, test_labels


def load_imdb() -> Tuple[List[str], List[int], List[str], List[int]]:
    ds = load_dataset("imdb")
    train_texts = [x["text"] for x in ds["train"]]
    train_labels = [x["label"] for x in ds["train"]]
    test_texts = [x["text"] for x in ds["test"]]
    test_labels = [x["label"] for x in ds["test"]]
    return train_texts, train_labels, test_texts, test_labels


DATASETS = {
    "agnews": load_agnews,
    "imdb": load_imdb,
}
