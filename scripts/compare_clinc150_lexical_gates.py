"""Compare frozen CLINC150 acceptance gates at the same validation OOS budget."""

from pathlib import Path

import numpy as np
import sklearn
from laya import load
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

import calibrate_clinc150_oos as prior
from benchmark_clinc150_pipeline import build_index
from evaluate_clinc150 import model_identity, read_jsonl
from prepare_clinc150 import MANIFEST, ROOT, eval_candidates, normalized
from retrieve_banking77_candidates import sha256_file
from run_final_model_calibration import frozen_json

ART = ROOT / "artifacts/clinc150/lexical_gate"
OUT = ROOT / "reports/clinc150_lexical_gate"
PROTOCOL = ROOT / "docs/clinc150_lexical_gate_protocol.md"
MODES = ("max_probability", "margin", "margin_lexical")
TARGET = prior.TARGET_FPR


def checked_rows(entry):
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Unexpected contents in {path}")
    rows = read_jsonl(path)
    if len(rows) != entry["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate rows in {path}")
    return rows


def features(name, rows, index, catalog, temperature, identity, checkpoint, data_sha):
    vectorizer, centers = index
    scores = (vectorizer.transform([r["state"] for r in rows]) @ centers.T).toarray()
    top8 = np.argsort(-scores, axis=1, kind="stable")[:, :8]
    candidates = [eval_candidates(r, [catalog[j] for j in rank], catalog) for r, rank in zip(rows, top8, strict=True)]
    if name == "oos_train":
        candidate_path = ART / "oos_train_candidates.jsonl"
        prior.freeze_jsonl(candidate_path, candidates)
        data_sha = sha256_file(candidate_path)
        cache = ART
        if not (cache / "oos_train_logits.meta.json").exists():
            agent = load(checkpoint, device="cuda")
            prior.logits(agent, candidates, name, identity, artifact_dir=cache, data_sha256=data_sha)
            del agent
    else:
        cache = prior.ART
        for derived, old in zip(candidates, rows, strict=True):
            for key in ("candidate_intents", "retrieval_ranked_intents", "criteria", "retrieval_hit"):
                if derived[key] != old[key]:
                    raise ValueError(f"Retriever differs from the frozen {key} for {old['id']}")
    path = cache / f"{name}_logits.jsonl"
    meta = prior.read_json(path.with_suffix(".meta.json"))
    checksum = sha256_file(path)
    expected = {**identity, "data_sha256": data_sha, "count": len(rows), "logits_sha256": checksum}
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"Logit identity differs for {name}")
    logits = read_jsonl(path)
    prediction = prior.probabilities(logits, temperature)
    label_index = {label: i for i, label in enumerate(catalog)}
    records = []
    for candidate, z, pred, sims in zip(candidates, logits, prediction, scores, strict=True):
        if any(candidate[k] != z[k] for k in ("id", "source_id", "split", "candidate_intents", "retrieval_hit", "gold_intent")):
            raise ValueError(f"Logits do not belong to these candidates: {candidate['id']}")
        best = label_index[pred["prediction_intent"]]
        chosen_similarity = float(sims[best])
        sims[best] = -np.inf
        rival_similarity = float(sims.max())
        ranked = np.sort(np.asarray(z["logits"], dtype=np.float64) / temperature)
        records.append({"id": pred["id"], "gold_intent": pred["gold_intent"], "split": pred["split"],
                        "prediction_intent": pred["prediction_intent"], "retrieval_hit": pred["retrieval_hit"],
                        "max_probability": max(pred["probabilities"]), "margin": float(ranked[-1] - ranked[-2]),
                        "predicted_intent_similarity": chosen_similarity, "rival_similarity": rival_similarity,
                        "lexical_evidence": chosen_similarity - rival_similarity})
    return records, {"candidates_sha256": data_sha, "logits_sha256": checksum, "count": len(records),
                     "active_eight_option_temperature": meta["active_eight_option_temperature"]}


def matrix(rows):
    return np.array([[r["margin"], r["lexical_evidence"]] for r in rows])


def fit_gate(id_rows, oos_rows):
    if any(r["split"] != "calibration" for r in id_rows) or any(r["split"] != "train" for r in oos_rows):
        raise ValueError("Invalid gate training roles")
    x = matrix(id_rows + oos_rows)
    y = np.r_[np.ones(len(id_rows)), np.zeros(len(oos_rows))]
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=1, class_weight="balanced", solver="lbfgs", tol=1e-10, max_iter=1000)
    clf.fit(scaler.transform(x), y)
    return {"features": ["margin", "lexical_evidence"], "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "weights": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "positive": "in_scope",
            "n_id": len(id_rows), "n_oos": len(oos_rows), "sklearn_version": sklearn.__version__}


def add_scores(rows, gate):
    x = (matrix(rows) - gate["mean"]) / gate["scale"]
    for r, score in zip(rows, x @ gate["weights"] + gate["intercept"], strict=True):
        r["margin_lexical"] = float(score)


def select(id_rows, oos_rows, mode):
    if any(r["split"] != "validation" for r in id_rows + oos_rows):
        raise ValueError("Operating thresholds require validation examples")
    a = np.sort([r[mode] for r in id_rows])
    b = np.sort([r[mode] for r in oos_rows])
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite gate score")
    thresholds = np.unique(np.r_[a, b, np.nextafter(max(a[-1], b[-1]), np.inf)])
    n_id = len(a) - np.searchsorted(a, thresholds, side="left")
    n_oos = len(b) - np.searchsorted(b, thresholds, side="left")
    feasible = np.flatnonzero(n_oos <= int(TARGET * len(b)))
    i = max(feasible, key=lambda j: (n_id[j], -n_oos[j], thresholds[j]))
    return {"threshold": float(thresholds[i]), "id_accepted": int(n_id[i]), "oos_accepted": int(n_oos[i])}


def decisions(rows, policies):
    for r in rows:
        r["accepted"] = {m: r[m] >= policies[m]["threshold"] for m in MODES}


def paired_gain(rows, baseline, candidate):
    delta = np.asarray([int(r["accepted"][candidate]) - int(r["accepted"][baseline]) for r in rows])
    n = len(delta)
    counts = np.bincount(delta + 1, minlength=3)
    # A paired row bootstrap has only three possible per-request differences.
    draws = np.random.default_rng(20261210).multinomial(n, counts / n, size=10_000)
    samples = (draws[:, 2] - draws[:, 0]) / n
    return {"newly_accepted": int(counts[2]), "newly_rejected": int(counts[0]), "net_accepted": int(delta.sum()),
            "coverage_difference": float(delta.mean()), "paired_95_ci": np.quantile(samples, [.025, .975]).tolist()}


def evaluate(id_rows, oos_rows, mode):
    kept = [r for r in id_rows if r["accepted"][mode]]
    oos_count = sum(r["accepted"][mode] for r in oos_rows)
    errors = sum(r["gold_intent"] != r["prediction_intent"] for r in kept)
    ci = binomtest(oos_count, len(oos_rows)).proportion_ci(method="exact")
    labels = np.r_[np.ones(len(id_rows)), np.zeros(len(oos_rows))]
    fpr, tpr, _ = roc_curve(labels, [r[mode] for r in id_rows + oos_rows], drop_intermediate=False)
    possible = np.flatnonzero(fpr <= TARGET)
    i = max(possible, key=lambda j: (tpr[j], -fpr[j]))
    return {"id_count": len(id_rows), "id_accepted": len(kept), "id_coverage": len(kept)/len(id_rows),
            "id_accepted_errors": errors, "id_accepted_error_rate": errors/len(kept) if kept else None,
            "id_accepted_retrieval_misses": sum(not r["retrieval_hit"] for r in kept),
            "oos_count": len(oos_rows), "oos_accepted": oos_count, "oos_fpr": oos_count/len(oos_rows),
            "oos_fpr_exact_95_ci": [ci.low, ci.high], "empirical_test_target_met": oos_count/len(oos_rows) <= TARGET,
            "descriptive_test_roc_at_budget": {"id_accepted": round(tpr[i]*len(id_rows)), "id_coverage": float(tpr[i]),
                                               "oos_accepted": round(fpr[i]*len(oos_rows))}}


def main():
    manifest = prior.read_json(MANIFEST)
    frozen = prior.read_json(prior.FROZEN_DATA)
    reference = prior.read_json(prior.OUT / "thresholds.json")
    checkpoint, model = model_identity("hard")
    identity = {"model_sha256": model["model_sha256"], "config_sha256": sha256_file(Path(checkpoint)/"rl_agent_config.json"),
                "candidate_manifest_sha256": sha256_file(prior.FROZEN_DATA)}
    t_path = prior.OUT / "temperature.json"
    if (identity["model_sha256"] != prior.EXPECTED_MODEL_SHA or any(reference[k] != v for k, v in identity.items())
            or sha256_file(t_path) != reference["temperature_sha256"] or sha256_file(MANIFEST) != frozen["parent_manifest_sha256"]):
        raise ValueError("Frozen classifier, candidates or temperature changed")
    t = prior.read_json(t_path)["relative_temperature"]
    catalog_path = ROOT / manifest["categories_path"]
    if sha256_file(catalog_path) != manifest["categories_sha256"]:
        raise ValueError("Intent inventory changed")
    catalog = prior.read_json(catalog_path)
    vectorizer, centers, info = build_index(manifest, catalog)
    if any(info[k] != v for k, v in manifest["index_info"].items()):
        raise ValueError("TF-IDF index differs from the reference")
    oos = checked_rows(manifest["files"]["oos"])
    oos_train = [r for r in oos if r["split"] == "train"]
    if len(oos_train) != 100:
        raise ValueError("Unexpected OOS gate fitting sample")
    entries, role_texts = {}, {}
    def load_role(name):
        entry = frozen["files"].get(name)
        rows = oos_train if name == "oos_train" else checked_rows(entry)
        scope, role = name.split("_", 1)
        if any(r["split"] != role or (r["gold_intent"] == "oos") != (scope == "oos") for r in rows):
            raise ValueError(f"Invalid data role for {name}")
        texts = {normalized(r["state"]) for r in rows}
        if any(texts & previous for previous in role_texts.values()):
            raise ValueError(f"Query text shared across roles: {name}")
        role_texts[name] = texts
        records, entries[name] = features(name, rows, (vectorizer, centers), catalog, t, identity, checkpoint,
                                           entry["sha256"] if entry else None)
        return records

    fit_id, fit_oos = load_role("id_calibration"), load_role("oos_train")
    gate = fit_gate(fit_id, fit_oos)
    val_id, val_oos = load_role("id_validation"), load_role("oos_validation")
    add_scores(val_id + val_oos, gate)
    policies = {m: select(val_id, val_oos, m) for m in MODES}
    original = reference["policies"]["calibrated"]
    if policies["max_probability"] != {"threshold": original["threshold"], "id_accepted": original["id_validation_accepted"],
                                        "oos_accepted": original["oos_validation_accepted"]}:
        raise ValueError("Could not reproduce the original validation gate")
    for name, key in (("id_validation", "validation_logits_sha256"), ("oos_validation", "oos_validation_logits_sha256")):
        if entries[name]["logits_sha256"] != reference[key]:
            raise ValueError("Historical validation logits changed")
    if entries["id_calibration"]["logits_sha256"] != prior.read_json(t_path)["calibration_logits_sha256"]:
        raise ValueError("Historical calibration logits changed")
    freeze = {**identity, "protocol_sha256": sha256_file(PROTOCOL), "temperature_sha256": sha256_file(t_path),
              "model": model, "oos_source_sha256": manifest["files"]["oos"]["sha256"], "relative_temperature": t,
              "target_validation_oos_fpr": TARGET, "fit_and_validation_inputs": dict(entries), "gate": gate,
              "accept_rule": "score >= threshold", "policies": policies}
    frozen_json(OUT / "policies.json", freeze)
    decisions(val_id + val_oos, policies)
    prior.freeze_jsonl(ART / "validation_decisions.jsonl", val_id + val_oos)
    test_id, test_oos = load_role("id_test"), load_role("oos_test")
    if len({entry["active_eight_option_temperature"] for entry in entries.values()}) != 1:
        raise ValueError("Inconsistent model temperature across roles")
    add_scores(test_id + test_oos, gate)
    decisions(test_id + test_oos, policies)
    test = {m: evaluate(test_id, test_oos, m) for m in MODES}
    historical = prior.read_json(prior.OUT / "results.json")["modes"]["calibrated"]["test_scope_policy"]
    for k in ("id_accepted", "oos_accepted", "id_accepted_errors", "id_accepted_retrieval_misses"):
        if test["max_probability"][k] != historical[k]:
            raise ValueError(f"Historical test baseline mismatch: {k}")
    pairs = {f"{b}_minus_{a}": paired_gain(test_id, a, b) for a, b in
             (("max_probability", "margin_lexical"), ("max_probability", "margin"), ("margin", "margin_lexical"))}
    decisions_path = ART / "test_decisions.jsonl"
    prior.freeze_jsonl(decisions_path, test_id + test_oos)
    prior.freeze_jsonl(ART / "fit_features.jsonl", fit_id + fit_oos)
    results = {"policies_sha256": sha256_file(OUT / "policies.json"), "inputs": entries, "test": test,
               "paired_id_coverage": pairs, "test_decisions_sha256": sha256_file(decisions_path),
               "validation_decisions_sha256": sha256_file(ART / "validation_decisions.jsonl"),
               "fit_features_sha256": sha256_file(ART / "fit_features.jsonl")}
    frozen_json(OUT / "results.json", results)
    for m, v in test.items():
        print(f"{m}: ID {v['id_accepted']}/{len(test_id)}, OOS {v['oos_accepted']}/{len(test_oos)}")
    print("Combined minus baseline:", pairs["margin_lexical_minus_max_probability"])


if __name__ == "__main__":
    main()
