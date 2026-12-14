"""Select a train-only BANKING77 intent retriever, then freeze Top-8 test candidates.

Run `select` first. It compares retrieval configurations only on validation.
Run `build-test` afterwards. It loads the frozen selection and never uses test
labels to construct candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "banking77_candidate8.jsonl"
SOURCE_MANIFEST = ROOT / "reports" / "banking77_candidate8_manifest.json"
SELECTION = ROOT / "reports" / "banking77_retriever_selection.json"
VALIDATION_OUTPUT = ROOT / "data" / "processed" / "banking77_retrieved8_validation.jsonl"
TEST_OUTPUT = ROOT / "data" / "processed" / "banking77_retrieved8_test.jsonl"
TEST_MANIFEST = ROOT / "reports" / "banking77_retrieved8_test_manifest.json"
ORDER_SEED = "banking77-retrieved8-order-v1"
K = 8
BATCH_SIZE = 128
CONFIGS = [(analyzer, method) for analyzer in ("char_wb", "char", "word")
           for method in ("centroid", "max_example")]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data() -> tuple[list[dict], list[dict], list[dict], list[str], dict]:
    source_manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    categories_path = ROOT / "data" / "source" / "banking77-upstream" / "banking_data" / "categories.json"
    if sha256_file(categories_path) != source_manifest["source_sha256"]["categories.json"]:
        raise ValueError("BANKING77 intent list differs from frozen source")
    categories = json.loads(categories_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line]
    splits = {name: [row for row in rows if row["split"] == name]
              for name in ("train", "validation", "calibration", "test")}
    if {name: len(group) for name, group in splits.items()} != {
            "train": 6993, "validation": 1997, "calibration": 1002, "test": 3080}:
        raise ValueError("Frozen source split sizes changed")
    return splits["train"], splits["validation"], splits["test"], categories, source_manifest


def vectorizer_for(analyzer: str) -> TfidfVectorizer:
    if analyzer == "word":
        return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                               sublinear_tf=True, max_features=120_000,
                               token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    if analyzer in ("char", "char_wb"):
        return TfidfVectorizer(analyzer=analyzer, ngram_range=(3, 5), min_df=2,
                               sublinear_tf=True, max_features=120_000, dtype=np.float32)
    raise ValueError(f"Unknown analyzer: {analyzer}")


def rank_intents(train: list[dict], queries: list[dict], categories: list[str],
                 analyzer: str, method: str) -> tuple[list[list[str]], dict]:
    vectorizer = vectorizer_for(analyzer)
    x_train = vectorizer.fit_transform(row["state"] for row in train)
    x_query = vectorizer.transform(row["state"] for row in queries)
    train_by_label = defaultdict(list)
    for index, row in enumerate(train):
        train_by_label[row["gold_intent"]].append(index)
    if set(train_by_label) != set(categories):
        raise ValueError("Not every intent appears in the training pool")
    if method == "centroid":
        centroids = vstack([csr_matrix(x_train[train_by_label[label]].mean(axis=0))
                            for label in categories], format="csr")
        centroids = normalize(centroids, norm="l2")
    elif method != "max_example":
        raise ValueError(f"Unknown retrieval method: {method}")

    output = []
    for start in range(0, x_query.shape[0], BATCH_SIZE):
        query_block = x_query[start:start + BATCH_SIZE]
        if method == "centroid":
            scores = (query_block @ centroids.T).toarray()
        else:
            similarities = (query_block @ x_train.T).toarray()
            scores = np.column_stack([
                similarities[:, train_by_label[label]].max(axis=1)
                for label in categories
            ])
        ranks = np.argsort(-scores, axis=1, kind="stable")[:, :K]
        output.extend([[categories[int(index)] for index in rank] for rank in ranks])
    if len(output) != len(queries) or any(len(set(candidates)) != K for candidates in output):
        raise AssertionError("Invalid retrieval output")
    return output, {"vocabulary_size": len(vectorizer.vocabulary_),
                    "train_matrix_nnz": int(x_train.nnz)}


def recall_metrics(queries: list[dict], ranked: list[list[str]], categories: list[str]) -> dict:
    if len(queries) != len(ranked):
        raise ValueError("Query/ranking size mismatch")
    hits = [row["gold_intent"] in names for row, names in zip(queries, ranked)]
    reciprocal = [1 / (names.index(row["gold_intent"]) + 1)
                  if row["gold_intent"] in names else 0.0
                  for row, names in zip(queries, ranked)]
    by_label = {label: [hit for row, hit in zip(queries, hits)
                        if row["gold_intent"] == label] for label in categories}
    return {
        "count": len(queries), "hits": sum(hits), "recall_at_8": sum(hits) / len(hits),
        "macro_recall_at_8": sum(sum(v) / len(v) for v in by_label.values()) / len(categories),
        "mean_reciprocal_rank_at_8": sum(reciprocal) / len(reciprocal),
        "per_intent_recall_at_8": {label: sum(v) / len(v) for label, v in by_label.items()},
    }


def make_candidates(queries: list[dict], ranked: list[list[str]],
                    categories: list[str]) -> list[dict]:
    """Only query text and retriever ranks influence the candidate list/order."""
    output = []
    for row, top8 in zip(queries, ranked):
        candidate_intents = top8[:]
        random.Random(f"{ORDER_SEED}:{row['source_id']}").shuffle(candidate_intents)
        criteria = {f"i{categories.index(label):02d}":
                    label.casefold().replace("_", " ").replace("?", "")
                    for label in candidate_intents}
        output.append({
            "id": row["id"], "source_id": row["source_id"],
            "source_index": row["source_index"], "split": row["split"],
            "state": row["state"], "task": "banking77_retrieved8",
            "type": "choice", "instructions": row["instructions"],
            "criteria": criteria, "candidate_intents": candidate_intents,
            "retrieval_ranked_intents": top8,
            # Gold is attached only after retrieval, for evaluation. It does not enter scoring
            # or candidate ordering, and missing golds remain absent from the eight options.
            "gold_intent": row["gold_intent"],
            "retrieval_hit": row["gold_intent"] in top8,
        })
    return output


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            # Candidate order is part of the experiment; do not sort nested keys.
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def select() -> None:
    train, validation, _, categories, source_manifest = load_data()
    trials = []
    for analyzer, method in CONFIGS:
        ranked, index_info = rank_intents(train, validation, categories, analyzer, method)
        metrics = recall_metrics(validation, ranked, categories)
        trial = {"analyzer": analyzer, "method": method,
                 "recall_at_8": metrics["recall_at_8"],
                 "macro_recall_at_8": metrics["macro_recall_at_8"],
                 "mean_reciprocal_rank_at_8": metrics["mean_reciprocal_rank_at_8"],
                 **index_info}
        trials.append(trial)
        print(json.dumps(trial), flush=True)
    winner = max(trials, key=lambda trial: (trial["recall_at_8"],
                                            trial["macro_recall_at_8"],
                                            trial["mean_reciprocal_rank_at_8"]))
    selected = {"analyzer": winner["analyzer"], "method": winner["method"]}
    output = {
        "dataset": "BANKING77", "source_commit": source_manifest["source_commit"],
        "source_data_sha256": sha256_file(SOURCE),
        "source_manifest_sha256": sha256_file(SOURCE_MANIFEST),
        "training_cases": len(train), "selection_cases": len(validation),
        "selection_objective": "maximize validation recall@8; break ties by macro recall then MRR",
        "configs": trials, "selected": selected, "n_candidates": K,
        "candidate_order_seed": ORDER_SEED,
        "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        "numpy": np.__version__,
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if SELECTION.exists():
        previous = json.loads(SELECTION.read_text(encoding="utf-8"))
        comparable = {key: value for key, value in output.items() if key != "selected_at_utc"}
        old_comparable = {key: value for key, value in previous.items() if key != "selected_at_utc"}
        if comparable != old_comparable:
            raise ValueError("Existing retriever selection differs; refusing to retune")
    else:
        SELECTION.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ranked, _ = rank_intents(train, validation, categories, **selected)
    write_jsonl(VALIDATION_OUTPUT, make_candidates(validation, ranked, categories))
    print(json.dumps({"selected": selected,
                      "validation_recall_at_8": recall_metrics(validation, ranked, categories)["recall_at_8"],
                      "selection": str(SELECTION), "validation_candidates": str(VALIDATION_OUTPUT)},
                     indent=2), flush=True)


def build_test() -> None:
    if not SELECTION.exists():
        raise FileNotFoundError("Run `select` before `build-test`")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    train, _, test, categories, source_manifest = load_data()
    if selection["source_data_sha256"] != sha256_file(SOURCE) or \
            selection["source_manifest_sha256"] != sha256_file(SOURCE_MANIFEST):
        raise ValueError("Frozen retriever selection was made on different data")
    if selection["source_commit"] != source_manifest["source_commit"]:
        raise ValueError("BANKING77 source commit mismatch")
    ranked, index_info = rank_intents(train, test, categories, **selection["selected"])
    candidates = make_candidates(test, ranked, categories)
    write_jsonl(TEST_OUTPUT, candidates)
    metrics = recall_metrics(test, ranked, categories)
    manifest = {
        "dataset": "BANKING77", "source_commit": selection["source_commit"],
        "selection_sha256": sha256_file(SELECTION),
        "source_data_sha256": selection["source_data_sha256"],
        "test_candidates_sha256": sha256_file(TEST_OUTPUT),
        "selected": selection["selected"], "n_candidates": K,
        "candidate_order_seed": ORDER_SEED, "index_info": index_info,
        "test_retrieval_metrics": metrics,
        "test_label_used_for_candidate_generation": False,
        "note": "Gold is attached after ranking only to calculate recall; misses stay absent.",
    }
    if TEST_MANIFEST.exists() and json.loads(TEST_MANIFEST.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing test candidate manifest differs")
    TEST_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps({"selected": selection["selected"],
                      "test_recall_at_8": metrics["recall_at_8"],
                      "hits": metrics["hits"], "test_candidates": str(TEST_OUTPUT)}, indent=2),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "build-test"))
    args = parser.parse_args()
    {"select": select, "build-test": build_test}[args.command]()
