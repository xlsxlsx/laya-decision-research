"""Compare vote-share and majority calibration on held-out English comments and dialogue."""
import argparse

import numpy as np
from scipy.special import expit
from transformers import AutoTokenizer

import analyze_goemotions_selection as audit
import evaluate_goemotions_ambiguity as ambiguous
import prepare_hard_cross_source as external
from compare_scale50 import main_predictions, paired_file
from run_scale50_evaluation import (
    ART, MODELS, OUT, PLAN, SELECTION, SHA, TEMP, cal, check, freeze, models, read, scale, study,
)

VOTE_PLAN = OUT / "vote_plan.json"
PARAMETERS = OUT / "vote_parameters.json"
RUN = ART / "votes"


def arrays(rows, pred):
    check(len(rows) == len(pred), "Different row counts")
    shares, groups, logits = [], [], []
    for r, p in zip(rows, pred, strict=True):
        check(all(p[k] == r[k] for k in ("id", "group_id", "gold")), "Unpaired vote predictions")
        if "neutral_votes" in r:
            h = r["neutral_votes"] / 5.
        else:
            neg, pos = ambiguous.votes(r)
            check(neg+pos >= 2, "Insufficient votes")
            h = pos / (neg+pos)
        check((h == .5 and r["gold"] is None) or (h != .5 and r["gold"] == (h > .5)), "Vote mismatch")
        a, b = p["log_probabilities"]
        check(np.isfinite(a + b) and p["prediction"] == (b > a), "Invalid binary output")
        groups.append(r["group_id"])
        shares.append(h)
        logits.append(b-a)
    return np.array(logits), np.array(shares), np.array(groups)


def fit_models(cal_rows, temperatures):
    fits = {}
    for mode, folder, temp_file in [("delivered", cal.ART, cal.TEMPERATURES), ("50k", ART, TEMP)]:
        path = folder / "calibration/selected/goemotions_predictions.jsonl"
        pred, digest = paired_file(path, read(temp_file)["calibration_predictions_sha256"]["goemotions"], cal_rows)
        z, h, _ = arrays(cal_rows, pred)
        slope = 1 / temperatures[mode]["goemotions"]
        np.testing.assert_allclose(audit.fit(z, h > .5, False), [slope, 0.], atol=1e-5)
        fits[mode] = {"calibration_sha256": digest, "mappings": {
            "native": [1., 0.], "majority_temperature": [slope, 0.],
            "vote_temperature": audit.fit(z, h, False),
            "majority_platt": audit.fit(z, h > .5, True), "vote_platt": audit.fit(z, h, True)}}
    freeze(PARAMETERS, {"plan": SHA(VOTE_PLAN), "models": fits})
    return fits


def summaries(z, h, groups, mappings, is_tie=False):
    y, k = h > .5, round(len(h)/4)
    limit = np.partition(z, -k)[-k]
    w = (z > limit) + (z == limit) * ((k - (z > limit).sum()) / (z == limit).sum())
    out = {"count": len(z), "groups": len(set(groups)), "top_count": k, "top_share": float((w*h).sum()/k)}
    values = {}
    for name, (a, b) in mappings.items():
        s = values[name] = a*z+b
        p = expit(s)
        conf = expit(abs(s))
        result = {"vote_ce": float(audit.ce(s, h).mean()), "vote_mse": float(np.mean((p-h)**2)),
                  "mean_confidence": float(conf.mean()), "high90": int((conf >= .9).sum()),
                  "top_probability": float((w*p).sum()/k), "top_signed_gap": float((w*(p-h)).sum()/k)}
        if not is_tie:
            decision = s > 0.
            counts = np.bincount(2*y+decision, minlength=4)
            bins = np.minimum((conf * 15).astype(int), 14)
            differences = np.bincount(bins, weights=conf-(decision == y))
            result.update(macro_f1=float(study.macro_f1(counts)), majority_ece15=float(abs(differences).sum()/len(h)),
                          majority_nll=float(audit.ce(s, y).mean()))
        out[name] = result
    for method in ("temperature", "platt"):
        v, m = values["vote_"+method], values["majority_"+method]
        delta = {"vote_ce": audit.paired_interval(audit.ce(v, h) - audit.ce(m, h), groups)}
        if not is_tie:
            delta["majority_nll"] = audit.paired_interval(audit.ce(v, y) - audit.ce(m, y), groups)
        out["vote_minus_majority_"+method] = delta
    return out


def load_panels(path):
    raw, _, _ = study.read_corpus()
    _, by_id, _ = scale.read_inputs()
    plan = read(PLAN)
    cal_rows = [by_id[i] for i in plan["calibration_ids"]["goemotions"]]
    test = [by_id[i] for i in plan["evaluation_ids"]["goemotions"]]
    test_ambiguous, _, slices, _ = ambiguous.read_cases()
    ties = [test_ambiguous[i] for i in slices["tied"]]
    check(len(cal_rows) == 2334 and all(r["split"] == "calibration" for r in cal_rows), "Calibration changed")
    check(SHA(external.SOURCE / "2018_EmotionX.zip") == external.INPUTS["2018_EmotionX.zip"], "Dialogue data changed")
    tok = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
    dialogues, metadata = external.emotion_rows(raw, tok, read(path / "rl_agent_config.json"))
    check(metadata == read(external.MANIFEST)["emotionlines"], "Dialogue reserve changed")
    blocked = {external.normalized(r["state"]) for r in by_id.values()}
    panels = {"goemotions": test, "tied": ties}
    for name, rows in dialogues.items():
        panels[name] = [r for r in rows if r["source_split"] == "train" and external.normalized(r["state"]) not in blocked]
    cal_groups = {r["group_id"] for r in cal_rows}
    check(not any(r["group_id"] in cal_groups for panel in panels.values() for r in panel), "Group leakage")
    freeze(VOTE_PLAN, {"selection": SHA(SELECTION), "protocol": read(PLAN)["protocol_sha256"],
                       "temperatures": [SHA(cal.TEMPERATURES), SHA(TEMP)],
                       "calibration": study.digest(cal_rows), "external_manifest": SHA(external.MANIFEST),
                       "panels": {n: {"count": len(rs), "rows_sha256": study.digest(rs), "ids": [r["id"] for r in rs]}
                                  for n, rs in panels.items()}})
    return cal_rows, panels, test_ambiguous, slices["tied"]


def run(verify):
    paths, temperatures = models()
    cal_rows, panels, no_majority, indexes = load_panels(paths["50k"])
    fitted = fit_models(cal_rows, temperatures)
    print("Mappings locked", SHA(PARAMETERS), flush=True)
    results, reserve = {}, {}
    for mode in MODELS:
        agent = None if verify else study.load_agent(paths[mode])
        spec = fitted[mode]["mappings"]
        results[mode] = {}
        for domain, rows in panels.items():
            if domain == "goemotions":
                pred, digest = main_predictions(mode, domain, rows)
            elif domain == "tied":
                key = "final" if mode == "delivered" else f'scale_{read(SELECTION)["selected_seed"]}_50k'
                path = ambiguous.RUN / key / "goemotions_ambiguous_predictions.jsonl"
                check(read(ambiguous.PLAN)["models"][key]["checkpoint_hashes"] == study.model_hashes(paths[mode]),
                      "No-majority model identity differs")
                cached, digest = paired_file(path, read(ambiguous.RESULTS)["predictions_sha256"][key], no_majority)
                pred = [cached[i] for i in indexes]
            else:
                items = None if verify else study.encode(agent, rows)
                ident = {"parameters": SHA(PARAMETERS), "checkpoint": study.model_hashes(paths[mode])}
                pred, digest = study.eval_cell(agent, rows, items, mode, domain, ident, run=RUN)
            z, h, groups = arrays(rows, pred)
            if domain in external.EMOTION_DOMAINS:
                reserve.setdefault(domain, {})[mode] = (pred, z, h, groups)
            result = summaries(z, h, groups, spec, domain == "tied")
            result["predictions_sha256"] = digest
            results[mode][domain] = result
            if domain != "tied":
                hard = (0 < h) & (h < 1)
                results[mode][domain+"_disagreement"] = summaries(z[hard], h[hard], groups[hard], spec)
            print(mode, domain, len(rows), result["vote_minus_majority_temperature"], flush=True)
        del agent
        if not verify:
            study.cleanup_cuda()
    freeze(OUT / "votes.json", {"parameters": SHA(PARAMETERS), "bootstrap_seed": audit.SEED,
                                "bootstrap_samples": 2000, "results": results})
    # Additional descriptive contrasts against native probabilities, separate from the planned endpoints.
    extra = {}
    for domain, pairs in reserve.items():
        pred, z, h, groups = pairs["50k"]
        a, b = fitted["50k"]["mappings"]["vote_temperature"]
        extra[domain] = {
            "macro_f1_50k_minus_delivered": study.paired_interval(pairs["delivered"][0], pred, "noul"),
            "vote_ce_50k_vote_temperature_minus_native": audit.paired_interval(
                audit.ce(a*z+b, h) - audit.ce(z, h), groups),
            "vote_ce_native_50k_minus_delivered": audit.paired_interval(
                audit.ce(z, h) - audit.ce(pairs["delivered"][1], h), groups)}
    freeze(OUT / "vote_diagnostics.json", {"votes": SHA(OUT / "votes.json"), "post_hoc": extra})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
