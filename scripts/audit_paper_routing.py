"""Post-hoc paper diagnostics on historical ID questions. No selection of deployment thresholds."""
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
EVAL = REPORT / "scale50_evaluation"
DATA = ROOT / "data/processed"
ART = ROOT / "artifacts"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Changed input {path}")
    return path


def rows(path, digest):
    with checked(path, digest).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def comparison(gold, model, reference):
    correct, prior = model == gold, reference == gold
    diff = correct.astype(int) - prior.astype(int)
    # Every ID is a separate question. Multinomial resampling exactly implements
    # the paired question bootstrap for the mean of the three possible differences.
    rng = np.random.default_rng(20261212)
    draws = rng.multinomial(len(gold), np.bincount(diff + 1, minlength=3) / len(gold), size=10000)
    interval = np.quantile((draws[:, 2] - draws[:, 0]) / len(gold), [.025, .975])
    return dict(reference_correct=int(prior.sum()), reference_accuracy=float(prior.mean()),
                gained=int((diff == 1).sum()), lost=int((diff == -1).sum()),
                delta_50k=float(diff.mean()), paired_ci95=interval.tolist())


def linear_baseline(train, test, gold, model):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                 sublinear_tf=True, max_features=120000, dtype=np.float32)
    classifier = LinearSVC(C=1, dual=True, random_state=20261212, max_iter=3000)
    classifier.fit(vectorizer.fit_transform([r["state"] for r in train]), [r["gold_intent"] for r in train])
    check(classifier.n_iter_ < classifier.max_iter, "SVM did not converge")
    scores = classifier.decision_function(vectorizer.transform([r["state"] for r in test]))
    labels = classifier.classes_
    check(set(labels) == set(gold), "Incomplete intent catalogue")
    col = {label: i for i, label in enumerate(labels)}
    # Resolve equal scores by lexical label order in both conditions.
    mask = np.zeros_like(scores, dtype=bool)
    for i, r in enumerate(test):
        mask[i, [col[x] for x in r["candidate_intents"]]] = True
    return dict(train_n=len(train), classes=len(labels), iterations=int(classifier.n_iter_),
                unrestricted=comparison(gold, model, labels[scores.argmax(axis=1)]),
                shared_top8=comparison(gold, model, labels[np.where(mask, scores, -np.inf).argmax(axis=1)]))


def fixed_coverage(confidence, k):
    # Same count per ordering. Uses test ranks only as a descriptive statistic.
    ix = np.argsort(-confidence, axis=1, kind="stable")
    ranked = np.take_along_axis(confidence, ix, axis=1)
    accepted = np.argsort(ix, axis=1) < k
    return dict(k=k, boundary_ties=int((ranked[:, k - 1] == ranked[:, k]).sum()),
                any_change_rate=float((accepted != accepted[0]).any(axis=0).mean()),
                always_accepted=int(accepted.all(axis=0).sum()),
                lost_given_accepted=float((~accepted[:, accepted[0]]).any(axis=0).mean()))


def diagnose(mode, domain, folder, temperature, order, test):
    hashes = order["predictions_sha256"][mode][domain]
    check(len(hashes) == 8 and next(iter(hashes)) == "original", "Unexpected order design")
    scores = []
    for name, digest in hashes.items():
        path = (folder / f"{domain}_predictions.jsonl" if name == "original" else
                ART / f"scale50_evaluation/order/{mode}/{domain}_{name}_predictions.jsonl")
        preds = rows(path, digest)
        for r, p in zip(test, preds, strict=True):
            check((r["id"], r["gold_intent"]) == (p["id"], p["gold"]), "Question mismatch")
            check(set(p["candidate_labels"]) == set(r["retrieval_ranked_intents"])
                  and len(set(p["candidate_labels"])) == 8, "Candidate mismatch")
        if name == "original":
            check(all(p["candidate_labels"] == r["candidate_intents"] for p, r in zip(preds, test)),
                  "Original order mismatch")
            original = np.array([p["prediction"] for p in preds])
        scores.append(softmax(np.array([p["log_probabilities"] for p in preds]) / temperature, axis=1).max(axis=1))
    scores = np.stack(scores)
    result = {str(q): fixed_coverage(scores, round(q * len(test) / 100)) for q in (10, 20, 30)}
    if domain == "clinc150":
        gate = order["results"][mode][domain]["gate"]
        accept = scores > gate["threshold"]
        lost = int((accept[0] & ~accept.all(axis=0)).sum())
        check(lost == gate["originally_accepted_lost"] and int(accept[0].sum()) == gate["original_accepted"]
              and int((accept != accept[0]).any(axis=0).sum()) == gate["any_change"], "Gate mismatch")
        result["frozen_gate"] = dict(gate, lost_given_accepted=lost / gate["original_accepted"])
    return original, result


def main():
    selection = read(EVAL / "selection.json")["selected_model"]
    result = read(checked(ROOT / selection["result_path"], selection["result_sha256"]))
    plan = ROOT / selection["result_path"].replace("_results.json", "_plan.json")
    plan = read(checked(plan, result["plan_sha256"]))
    train_ids = set(plan["train_ids"]["50k"])
    corpus_file = checked(DATA / "expanded_decision_corpus_v2.jsonl", plan["corpus_sha256"])
    with corpus_file.open(encoding="utf-8") as f:
        corpus = {r["id"]: (r["state"], r["gold"], r["split"]) for r in map(json.loads, f)
                  if r["dataset"] in ("banking77", "clinc150")}
    order = read(EVAL / "order.json")
    ids = read(EVAL / "plan.json")["evaluation_ids"]
    paths = {"50k": ((ROOT / selection["checkpoint"]).parents[1] / "evaluation/50k", EVAL / "temperatures.json"),
             "delivered": (ART / "multitask_decisions/mixed", REPORT / "final_multitask_temperatures.json")}
    files = read(REPORT / "clinc150_manifest.json")["files"]
    sources = {
        "banking77": (DATA / "banking77_hard7_train.jsonl",
                      read(REPORT / "banking77_hard7_train_manifest.json")["train_data_sha256"],
                      read(REPORT / "banking77_retrieved8_test_manifest.json")["test_candidates_sha256"]),
        "clinc150": (ROOT / files["train_hard8"]["path"], files["train_hard8"]["sha256"],
                     files["retrieved8_test"]["sha256"]),
    }
    out = dict(status="exploratory historical ID only", sklearn=sklearn.__version__, checkpoint=selection["checkpoint"])
    for d, (source, tr_hash, te_hash) in sources.items():
        records = {r["id"]: r for r in rows(DATA / f"{d}_retrieved8_test.jsonl", te_hash)}
        test = [records[i] for i in ids[d]]
        train = rows(source, tr_hash)
        subset = [r for r in train if r["id"] in train_ids]
        check(len(subset) == sum(i.startswith(d + ":") for i in train_ids), "Training subset mismatch")
        for examples, split in [(subset, "train"), (test, "test")]:
            check(all(corpus[r["id"]] == (r["state"], r["gold_intent"], split) for r in examples),
                  "Text, gold label or split differs from original corpus")
        check(not set(r["state"].strip().casefold() for r in train).intersection(
            r["state"].strip().casefold() for r in test), "Train/test overlap")
        check(len(set(r["source_id"] for r in test)) == len(test), "Non-unique questions")
        gold = np.array([r["gold_intent"] for r in test])
        top = np.array([r["retrieval_ranked_intents"][0] for r in test])
        misses = sum(r["gold_intent"] not in r["retrieval_ranked_intents"] for r in test)
        stability = {}
        for mode, (folder, temp_file) in paths.items():
            t = read(temp_file)["by_domain"][d]["relative_temperature"]
            pred, stability[mode] = diagnose(mode, d, folder, t, order, test)
            if mode == "50k":
                model = pred
        out[d] = dict(n=len(test), correct_50k=int((model == gold).sum()), retrieval_misses=misses,
                      rerank_errors=int((model != gold).sum()) - misses, retrieval_top1=comparison(gold, model, top),
                      stability_by_coverage_percent=stability)
        for key, pool in [("svm_50k_domain_rows", subset), ("svm_full_index", train)]:
            out[d][key] = linear_baseline(pool, test, gold, model)
            print(d, key, out[d][key]["shared_top8"], flush=True)
    dest = REPORT / "paper_routing_audit.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
