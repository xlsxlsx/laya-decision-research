"""Freeze and evaluate the final CLINC150 request pipeline on held-out English requests."""

import argparse
import csv
import math
import re
import unicodedata

import numpy as np
import torch
from scipy.stats import beta, binomtest

import benchmark_final_multitask_model as bench
import compare_clinc150_lexical_gates as lexical
import run_final_model_calibration as calibration
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_jsonl
from run_multitask_replication import read_json

ROOT = study.ROOT
OUT = ROOT / "reports/final_scope_blind"
ART = ROOT / "artifacts/final_scope_blind"
PROTOCOL = ROOT / "docs/final_scope_blind_protocol.md"
MASSIVE = ROOT / "data/source/massive-1.1/en-US.jsonl"
CLINC = ROOT / "data/source/clinc150-upstream/data"
BANKING = ROOT / "data/source/banking77-upstream/banking_data"
POLICY = OUT / "policies.json"
PLAN = OUT / "plan.json"
DOMAIN = "clinc150"
MODES = ("margin_lexical", "max_probability")
ID = {
    "alarm_set": "alarm", "audio_volume_up": "change_volume", "audio_volume_down": "change_volume",
    "general_greet": "greeting", "general_joke": "tell_joke", "play_music": "play_music",
    "qa_definition": "definition", "qa_maths": "calculator", "transport_traffic": "traffic",
    "weather_query": "weather",
}
EMAIL = r"\b(e ?mails?|mails?|inbox)\b"
OOS = {
    "email_addcontact": EMAIL, "email_querycontact": EMAIL, "email_query": EMAIL, "email_sendemail": EMAIL,
    "social_post": r"\b(social media|social network|facebook|twitter|tweets?|instagram)\b",
    "news_query": r"\b(news|headlines?|current affairs)\b",
    "qa_stock": r"\b(stocks?|shares?|nasdaq|dow jones)\b",
    "recommendation_movies": r"\b(movies?|films?|cinema)\b",
    "play_podcasts": r"\b(podcasts?)\b", "play_audiobook": r"\b(audio ?books?|audible)\b",
    "play_game": r"\b(games?|hangman|chess|checkers|tic tac toe|trivia)\b",
}
SOURCE_HASHES = {
    MASSIVE: "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e",
    CLINC / "data_full.json": "1e53b1322dac050a0a601e4ec5157d510633202de752a747dfd9d4f7cf9c1d5c",
    CLINC / "data_oos_plus.json": "760deb2ede8491b914cca84def527fbc2cd44646c4376d9fcc489b17286f09b6",
}


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def template(row):
    return normalized(re.sub(r"\[([^:\]]+):[^\]]*\]", r" slot_\1 ", row["annot_utt"]))


def gold(row, text):
    intent = row["intent"]
    if intent in ID:
        return ID[intent]
    if intent in OOS and re.search(OOS[intent], text):
        if intent == "play_game" and re.search(r"\b(dice|die|coin)\b", text):
            return None
        return "oos"
    return None


def frozen_rows(path, records):
    if path.exists():
        if read_jsonl(path) != records:
            raise ValueError(f"Frozen rows differ at {path}")
    else:
        tmp = path.with_suffix(".partial")
        write_jsonl(tmp, records)
        tmp.replace(path)


def case(request_id, state, label, intent, split):
    return {"id": request_id, "state": state, "gold": label, "source_intent": intent, "split": split}


def panels(corpus, by_id, cal_plan):
    for path, expected in SOURCE_HASHES.items():
        if study.sha256_file(path) != expected:
            raise ValueError(f"Source release changed: {path}")
    clinc = read_json(CLINC / "data_full.json")
    blocked = {normalized(s) for pairs in clinc.values() for s, _ in pairs}
    blocked.update(normalized(r["state"]) for r in corpus)
    v2 = read_json(ROOT / "reports/expanded_decision_corpus_v2_manifest.json")
    v2_path = ROOT / v2["corpus"]
    if study.sha256_file(v2_path) != v2["corpus_sha256"]:
        raise ValueError("Corpus v2 changed")
    blocked.update(normalized(r["state"]) for r in read_jsonl(v2_path))
    for split in ("train", "test"):
        with (BANKING / f"{split}.csv").open(encoding="utf-8") as stream:
            blocked.update(normalized(r["text"]) for r in csv.DictReader(stream))
    mrows = read_jsonl(MASSIVE)
    if len({r["id"] for r in mrows}) != len(mrows) or any(r["locale"] != "en-US" for r in mrows):
        raise ValueError("MASSIVE locale or identity changed")
    used_text = blocked | {normalized(r["utt"]) for r in mrows if r["partition"] == "train"}
    used_templates = {template(r) for r in mrows if r["partition"] == "train"}
    sets = {}
    for split in ("dev", "test"):
        kept = []
        current = [r for r in mrows if r["partition"] == split]
        for r in sorted(current, key=lambda x: int(x["id"])):
            text, pattern = normalized(r["utt"]), template(r)
            label = gold(r, text)
            if label is None or not text or text in used_text or pattern in used_templates:
                continue
            kept.append(case("massive-en:" + r["id"], r["utt"], label, r["intent"], split))
            used_text.add(text)
            used_templates.add(pattern)
        used_text.update(normalized(r["utt"]) for r in current)
        used_templates.update(template(r) for r in current)
        sets[split] = kept
    plus = []
    for i, (state, label) in enumerate(read_json(CLINC / "data_oos_plus.json")["oos_train"]):
        key = normalized(state)
        if key not in used_text and label == "oos":
            plus.append(case(f"clinc-plus:{i}", state, label, "clinc_oos_plus", "extra"))
            used_text.add(key)
    sets["extra"] = plus
    fit = [case(i, by_id[i]["state"], by_id[i]["gold"], by_id[i]["gold"], "calibration")
           for i in cal_plan["calibration_ids"][DOMAIN]]
    entry = read_json(bench.CLINC_MANIFEST)["files"]["oos"]
    if study.sha256_file(ROOT / entry["path"]) != entry["sha256"]:
        raise ValueError("OOS fit source changed")
    fit.extend(case(r["source_id"], r["state"], "oos", "oos", "train")
               for r in read_jsonl(ROOT / entry["path"]) if r["split"] == "train")
    if len(fit) != 1598 or sum(r["gold"] == "oos" for r in fit) != 100:
        raise ValueError("Unexpected gate fitting roles")
    sets["fit"] = fit
    return sets


def features(requests, case_id, state, answer):
    vectorizer, centers = requests.indexes[DOMAIN]
    catalog = requests.catalogs[DOMAIN]
    sims = (vectorizer.transform([state]) @ centers.T).toarray()[0]
    best = catalog.index(answer["decision"])
    chosen = float(sims[best])
    sims[best] = -np.inf
    p = sorted(answer["probabilities"], reverse=True)
    if not (0 < p[1] <= p[0] <= 1) or p[0] != answer["confidence"]:
        raise ValueError(f"Invalid final request probability: {case_id}")
    return {"id": case_id, **answer, "max_probability": p[0], "margin": math.log(p[0]) - math.log(p[1]),
            "lexical_evidence": chosen - float(sims.max())}


def infer(agent, requests, temperature, rows, name):
    records = []
    with torch.inference_mode():
        for r in rows:
            answer, _ = bench.predict(agent, requests, DOMAIN, r["state"], r["id"], temperature)
            records.append(features(requests, r["id"], r["state"], answer))
    frozen_rows(ART / f"{name}_predictions.jsonl", records)
    print(f"Saved {len(records)} {name} request predictions", flush=True)
    return records


def upper95(k, n):
    return 1.0 if k == n else float(beta.ppf(.95, k + 1, n - k))


def threshold(scores):
    ordered = sorted(scores, reverse=True)
    n = len(ordered)
    if not all(math.isfinite(x) for x in ordered) or n == 0 or upper95(0, n) >= .05:
        raise ValueError("Insufficient finite OOS development scores for requested tolerance")
    k = max(i for i in range(int(.05 * n) + 1) if upper95(i, n) < .05)
    return {"strict_threshold": ordered[k], "n": n, "rank_allowed_above": k,
            "actual_above": sum(s > ordered[k] for s in ordered), "order_statistic_upper": upper95(k, n)}


def joined(cases, predictions):
    if [r["id"] for r in cases] != [r["id"] for r in predictions]:
        raise ValueError("Cases and predictions are not paired")
    return [{**p, "gold": r["gold"], "source_intent": r["source_intent"], "split": r["split"]}
            for r, p in zip(cases, predictions, strict=True)]


def stats(rows, mode):
    inside = [r for r in rows if r["gold"] != "oos"]
    outside = [r for r in rows if r["gold"] == "oos"]
    kept = [r for r in inside if r["accepted"][mode]]
    result = {}
    if inside:
        n, k = len(inside), len(kept)
        ci = binomtest(k, n).proportion_ci(method="exact")
        errors = sum(r["decision"] != r["gold"] for r in kept)
        result.update(id_total=n, id_accepted=k, id_coverage=k/n, id_coverage_ci95=[ci.low, ci.high],
                      accepted_errors=errors, accepted_error_rate=errors/k if k else None,
                      accepted_retrieval_misses=sum(r["gold"] not in r["options"] for r in kept))
    if outside:
        n, k = len(outside), sum(r["accepted"][mode] for r in outside)
        upper = upper95(k, n)
        result.update(oos_total=n, false_accepts=k, false_accept_rate=k/n,
                      upper95_one_sided=upper, below_5pct_confirmed=upper < .05)
    return result


def apply_policy(records, policy):
    lexical.add_scores(records, policy["gate"])
    for r in records:
        r["accepted"] = {m: r[m] > policy["thresholds"][m]["strict_threshold"] for m in MODES}
    return {m: stats(records, m) for m in MODES}


def historical(requests, by_id, model_hashes, cal_plan):
    meta = read_json(ROOT / "reports/final_model_scope_results.json")
    path = ROOT / "artifacts/final_model_scope/final/in_scope_predictions.jsonl"
    scope_plan = read_json(ROOT / "reports/final_model_scope_plan.json")
    if (study.sha256_file(path) != meta["prediction_sha256"]["in_scope"]
            or scope_plan["checkpoint_hashes"] != model_hashes
            or scope_plan["temperatures_sha256"] != study.sha256_file(calibration.TEMPERATURES)):
        raise ValueError("Historical ID replay identity changed")
    cases = [by_id[i] for i in cal_plan["evaluation_ids"][DOMAIN]]
    replay = read_jsonl(path)
    if [r["id"] for r in replay] != [r["id"] for r in cases]:
        raise ValueError("Historical replay IDs changed")
    rows = []
    for old, r in zip(replay, cases, strict=True):
        _, opts = requests.prepare(DOMAIN, r["state"], r["source_id"])
        if opts != old["options"] or old["gold"] != r["gold"]:
            raise ValueError("Historical replay candidates or gold changed")
        rows.append(features(requests, r["id"], r["state"], old))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "test"])
    stage = parser.parse_args().stage
    if stage == "test" and not POLICY.is_file():
        raise ValueError("Freeze policies before testing")
    select = read_json(calibration.SELECTION)["selected_model"]
    temperatures = read_json(calibration.TEMPERATURES)
    checkpoint = ROOT / select["checkpoint"]
    identity = study.model_hashes(checkpoint)
    if (identity != select["checkpoint_hashes"] or identity != temperatures["checkpoint_sha256"]
            or temperatures["selection_sha256"] != study.sha256_file(calibration.SELECTION)):
        raise ValueError("Model or temperatures differ from final delivery")
    temperature = temperatures["by_domain"][DOMAIN]["relative_temperature"]
    corpus, by_id, digest = study.read_corpus()
    cal_plan = read_json(calibration.PLAN)
    if digest != cal_plan["corpus_sha256"]:
        raise ValueError("Corpus identity changed")
    requests = bench.Requests(by_id, cal_plan, (DOMAIN,))
    manifest = read_json(bench.CLINC_MANIFEST)
    if (study.sha256_file(study.CATALOGS[DOMAIN]) != manifest["categories_sha256"]
            or any(requests.index_stats[DOMAIN][k] != v for k, v in manifest["index_info"].items())):
        raise ValueError("Frozen CLINC150 retrieval index changed")
    sets = panels(corpus, by_id, cal_plan)
    panel_files = {}
    for name, rows in sets.items():
        path = ART / f"{name}_cases.jsonl"
        frozen_rows(path, rows)
        panel_files[name] = {"sha256": study.sha256_file(path), "rows": len(rows),
                             "oos": sum(r["gold"] == "oos" for r in rows)}
    plan = {"protocol_sha256": study.sha256_file(PROTOCOL), "model_hashes": identity,
            "corpus_sha256": digest, "selection_sha256": study.sha256_file(calibration.SELECTION),
            "temperature_sha256": study.sha256_file(calibration.TEMPERATURES), "temperature": temperature,
            "clinc_manifest_sha256": study.sha256_file(bench.CLINC_MANIFEST),
            "source_hashes": {study.relative(p): h for p, h in SOURCE_HASHES.items()},
            "panels": panel_files, "source_intent_to_id": ID, "source_oos_anchors": OOS,
            "primary_gate": MODES[0], "alpha": .05, "target": .05}
    calibration.frozen_json(PLAN, plan)
    plan_digest = study.sha256_file(PLAN)
    agent = study.load_agent(checkpoint)
    agent.model.eval()
    if stage == "lock":
        fit = joined(sets["fit"], infer(agent, requests, temperature, sets["fit"], "fit"))
        gate = lexical.fit_gate([r for r in fit if r["gold"] != "oos"], [r for r in fit if r["gold"] == "oos"])
        dev = joined(sets["dev"], infer(agent, requests, temperature, sets["dev"], "dev"))
        lexical.add_scores(dev, gate)
        thresholds = {m: threshold([r[m] for r in dev if r["gold"] == "oos"]) for m in MODES}
        policy = {"plan_sha256": plan_digest, "gate": gate, "thresholds": thresholds, "comparison": ">",
                  "prediction_sha256": {s: study.sha256_file(ART / f"{s}_predictions.jsonl") for s in ("fit", "dev")}}
        policy["development"] = apply_policy(dev, policy)
        calibration.frozen_json(POLICY, policy)
        print("Locked policies", thresholds, flush=True)
        return
    policy = read_json(POLICY)
    if policy["plan_sha256"] != plan_digest or any(
            study.sha256_file(ART / f"{s}_predictions.jsonl") != h for s, h in policy["prediction_sha256"].items()):
        raise ValueError("Locked threshold inputs changed")
    summary, outputs, slices = {}, {}, {}
    for name in ("test", "extra", "historical_id"):
        if name == "historical_id":
            records = historical(requests, by_id, identity, cal_plan)
        else:
            records = joined(sets[name], infer(agent, requests, temperature, sets[name], name))
        summary[name] = apply_policy(records, policy)
        path = ART / f"{name}_decisions.jsonl"
        frozen_rows(path, records)
        outputs[name] = study.sha256_file(path)
        if name == "test":
            groups = sorted({r["source_intent"] for r in records})
            slices = {g: stats([r for r in records if r["source_intent"] == g], MODES[0]) for g in groups}
    result = {"policy_sha256": study.sha256_file(POLICY), "summary": summary, "primary_by_intent": slices,
              "decision_sha256": outputs, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name()}
    calibration.frozen_json(OUT / "results.json", result)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
