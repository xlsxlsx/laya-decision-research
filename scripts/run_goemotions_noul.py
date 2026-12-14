"""Train and evaluate Laya's native noul head under the frozen GoEmotions protocol."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from laya import load
from laya.common import QTYPES, build_sequence, temp_bucket
from safetensors.torch import save_file
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from evaluate_helpsteer2 import model_identity, sha256_file
from laya_research.core import read_jsonl, score_rows, write_json, write_jsonl
from prepare_goemotions_noul import DATA, MANIFEST, PROTOCOL, QUESTION, ROOT, TASK, relative, stable_key
from train_typed_decisions import collate

ARTIFACTS = ROOT / "artifacts/goemotions_noul"
SFT_SEED = 20261207
CONTINUATION_SEED = 20261208
MICRO_BATCH = 16
GRAD_ACCUM = 2
INFERENCE_BATCH = 48
QTYPE = QTYPES["noul"]
CONTINUATION_PER_CLASS = 2_048


def read_inputs():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256_file(PROTOCOL) or manifest["files"][relative(DATA)] != sha256_file(DATA):
        raise ValueError("Frozen protocol or data changed")
    return read_jsonl(DATA), manifest


def load_agent(path):
    agent = load(str(path), device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("CUDA is required by this training protocol")
    return agent


def make_items(agent, rows):
    config = agent.cfg
    prefix, markers = build_sequence(agent.tok, "", QUESTION, config["max_len"],
                                     config["head_max_len"], state_ids=[])
    if len(markers) != 2:
        raise ValueError("Expected native [false, true] option order")
    items = []
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        encoded = agent.tok([row["state"] for row in batch], add_special_tokens=False,
                            verbose=False)["input_ids"]
        for row, tokens in zip(batch, encoded, strict=True):
            if len(tokens) != row["state_tokens"] or len(tokens) + len(prefix) > config["max_len"]:
                raise ValueError(f"Frozen comment tokens changed: {row['id']}")
            items.append({"ids": prefix[:-1] + tokens + prefix[-1:], "markers": markers,
                          "qtype": QTYPE, "target": [float(not row["gold"]), float(row["gold"])]})
    return items


def predict_logits(agent, items):
    agent.model.eval()
    gaps = np.empty(len(items), dtype=np.float64)
    order = sorted(range(len(items)), key=lambda index: len(items[index]["ids"]))
    temperature = agent.temperature_by_options.get(temp_bucket(QTYPE, 2), agent.temperature[QTYPE])
    if temperature <= 0:
        raise ValueError("Expected a positive shipped temperature")
    with torch.inference_mode():
        for start in range(0, len(order), INFERENCE_BATCH):
            indices = order[start:start + INFERENCE_BATCH]
            ids, attention, markers, mask, qtype, _ = collate(
                [items[i] for i in indices], agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype, enabled=agent.dtype in (torch.float16, torch.bfloat16)):
                z, _ = agent.model(ids, attention, markers, mask, qtype)
            gaps[indices] = (z[:, 1].double() - z[:, 0].double()).cpu().numpy() / temperature
    if not np.isfinite(gaps).all():
        raise ValueError("Nonfinite model logits")
    return gaps


def make_predictions(rows, logits):
    result = []
    for row, gap in zip(rows, logits, strict=True):
        result.append({"id": row["id"], "thread_id": row["thread_id"], "task": TASK,
                       "category": row["category"], "gold_index": int(row["gold"]),
                       "probabilities": [float(expit(-gap)), float(expit(gap))],
                       "logit_gap": float(gap)})
    return result


def metrics(predictions):
    summary = score_rows(predictions)
    y = np.asarray([row["gold_index"] for row in predictions])
    gaps = np.asarray([row["logit_gap"] for row in predictions])
    predicted = gaps > 0
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    summary["positive_f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    summary["nll"] = float(np.logaddexp(0, np.where(y == 1, -gaps, gaps)).mean())
    return summary


def model_hashes(path):
    return {name: sha256_file(path / name) for name in ("model.safetensors", "rl_agent_config.json")}


def save_checkpoint(agent, path, mode, parent_hashes):
    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().float().contiguous().cpu()
             for key, value in agent.model.state_dict().items()}
    temporary = path / "model.safetensors.tmp"
    save_file(state, str(temporary))
    temporary.replace(path / "model.safetensors")
    agent.model.encoder.config.save_pretrained(path / "encoder")
    agent.tok.save_pretrained(path / "tokenizer")
    config = dict(agent.cfg, fine_tuned=True, model_name=f"laya-goemotions-noul-{mode}",
                  parent_model_sha256=parent_hashes["model.safetensors"])
    write_json(path / "rl_agent_config.json", config)


def train(mode, parent, train_rows, validation_rows, seed, epochs, lr, data_sha):
    run = ARTIFACTS / mode
    run.mkdir(parents=True, exist_ok=True)
    summary_path = run / "training.json"
    source = model_hashes(parent)
    identity = {"manifest_sha256": sha256_file(MANIFEST), "training_data_sha256": data_sha,
                "parent": source, "seed": seed, "epochs": epochs, "train_count": len(train_rows),
                "micro_batch": MICRO_BATCH, "accumulation": GRAD_ACCUM,
                "learning_rates": list(lr), "validation_count": len(validation_rows)}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checkpoint = ROOT / summary["checkpoint"]
        if summary["identity"] != identity or summary["checkpoint_hashes"] != model_hashes(checkpoint):
            raise ValueError(f"Existing {mode} experiment identity changed")
        print(f"Verified completed {mode} checkpoint", flush=True)
        return checkpoint

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    agent = load_agent(parent)
    train_items = make_items(agent, train_rows)
    validation_items = make_items(agent, validation_rows)
    encoder, head = [], []
    for name, parameter in agent.model.named_parameters():
        (encoder if name.startswith("encoder.") else head).append(parameter)
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": lr[0]}, {"params": head, "lr": lr[1]}],
                                  weight_decay=0.01)
    microsteps = math.ceil(len(train_items) / MICRO_BATCH)
    updates = math.ceil(microsteps / GRAD_ACCUM)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates * epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    best = (-math.inf, -math.inf)
    history = []
    print(f"{mode} train={len(train_items)} validation={len(validation_rows)} updates/epoch={updates}", flush=True)
    for epoch in range(1, epochs + 1):
        agent.model.train()
        order = list(range(len(train_items)))
        random.Random(seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step in range(microsteps):
            indices = order[step * MICRO_BATCH:(step + 1) * MICRO_BATCH]
            ids, attention, markers, mask, qtype, target = collate(
                [train_items[i] for i in indices], agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype, enabled=agent.dtype in (torch.float16, torch.bfloat16)):
                logits, _ = agent.model(ids, attention, markers, mask, qtype)
            loss = -(target * logits.float().log_softmax(dim=-1)).sum(dim=-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            divisor = min(GRAD_ACCUM, microsteps - (step // GRAD_ACCUM) * GRAD_ACCUM)
            scaler.scale(loss / divisor).backward()
            losses.append(float(loss.detach()))
            if (step + 1) % GRAD_ACCUM == 0 or step + 1 == microsteps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(agent.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 100 == 0 or step + 1 == microsteps:
                print(f"{mode} epoch={epoch} microstep={step+1}/{microsteps} "
                      f"CE={np.mean(losses[-100:]):.4f} seconds={time.perf_counter()-started:.1f}", flush=True)
        predictions = make_predictions(validation_rows, predict_logits(agent, validation_items))
        validation = metrics(predictions)
        validation_path = run / f"validation_epoch_{epoch}.jsonl"
        write_jsonl(validation_path, predictions)
        record = {"epoch": epoch, "train_ce": float(np.mean(losses)), "validation": validation,
                  "validation_predictions_sha256": sha256_file(validation_path)}
        history.append(record)
        print(f"{mode} epoch={epoch} validation macro-F1={validation['macro_f1']:.5f}", flush=True)
        score = (validation["macro_f1"], -validation["nll"])
        if score > best:
            best, selected_epoch = score, epoch
            checkpoint = run / "checkpoint"
            save_checkpoint(agent, checkpoint, mode, source)
    summary = {"identity": identity, "updates_per_epoch": updates,
               "selected_epoch": selected_epoch, "checkpoint": relative(checkpoint),
               "checkpoint_hashes": model_hashes(checkpoint), "history": history,
               "elapsed_seconds": time.perf_counter() - started,
               "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    write_json(summary_path, summary)
    print(f"{mode} completed, selected epoch {selected_epoch}", flush=True)
    return checkpoint


def cleanup_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def eligible(row):
    votes = row["human_votes"]
    total = votes["true"] + votes["false"]
    return row.get("train_pool") == "continuation" and total >= 3 and 3 * max(votes["true"], votes["false"]) >= 2 * total


def stratum(row):
    return int(row["gold"]), bisect_left((32, 64, 128), row["state_tokens"]), row["category"]


def make_continuation_sets(candidates, gap):
    groups = defaultdict(list)
    for row, value in zip(candidates, gap, strict=True):
        loss = float(np.logaddexp(0, -value if row["gold"] else value))
        groups[stratum(row)].append(dict(row, mining_nll=loss))
    ranked = sorted((row for group in groups.values() for row in group),
                    key=lambda row: (-row["mining_nll"], row["id"]))
    selected = defaultdict(list)
    classes = Counter()
    for row in ranked:
        key = stratum(row)
        label = key[0]
        if classes[label] < CONTINUATION_PER_CLASS and len(selected[key]) < len(groups[key]) // 2:
            selected[key].append(row)
            classes[label] += 1
    if any(classes[label] != CONTINUATION_PER_CLASS for label in (0, 1)):
        raise ValueError(f"Not enough matched training cases: {classes}")

    hard, control = [], []
    for key, chosen in sorted(selected.items()):
        chosen_ids = {row["id"] for row in chosen}
        leftovers = [row for row in groups[key] if row["id"] not in chosen_ids]
        random_pool = sorted(leftovers, key=lambda row: stable_key("normal-continuation", row["id"]))
        hard.extend(dict(row, selection_reason="highest SFT gold-label NLL in feasible match") for row in chosen)
        control.extend(dict(row, selection_reason="deterministic random draw among matched alternatives")
                       for row in random_pool[:len(chosen)])
    if [stratum(row) for row in hard] != [stratum(row) for row in control]:
        raise ValueError("Continuation arms do not match by position and stratum")
    if {row["id"] for row in hard} & {row["id"] for row in control}:
        raise ValueError("Continuation arms reuse source comments")
    return control, hard


def read_or_mine(rows, checkpoint):
    plan_path = ROOT / "reports/goemotions_noul_continuation_plan.json"
    paths = {mode: ROOT / f"data/processed/goemotions_noul_train_{mode}.jsonl" for mode in ("control", "hard")}
    identity = {"manifest_sha256": sha256_file(MANIFEST), "sft_checkpoint": model_hashes(checkpoint)}
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["identity"] != identity or plan["files"] != {mode: sha256_file(path) for mode, path in paths.items()}:
            raise ValueError("Frozen continuation plan changed")
        return {mode: read_jsonl(path) for mode, path in paths.items()}, plan

    candidates = [row for row in rows if eligible(row)]
    print(f"Mining {len(candidates)} human-majority candidates from the reserved training pool", flush=True)
    agent = load_agent(checkpoint)
    gap = predict_logits(agent, make_items(agent, candidates))
    del agent
    cleanup_cuda()
    control, hard = make_continuation_sets(candidates, gap)
    arms = {"control": control, "hard": hard}
    for mode, path in paths.items():
        write_jsonl(path, arms[mode])
    plan = {"identity": identity, "eligible_count": len(candidates),
            "training_seed": CONTINUATION_SEED, "rows_per_arm": len(hard),
            "training_strata": {"/".join(map(str, key)): count
                                for key, count in sorted(Counter(map(stratum, hard)).items())},
            "mean_mining_nll": {mode: float(np.mean([row["mining_nll"] for row in arm]))
                                for mode, arm in arms.items()},
            "paths": {mode: relative(path) for mode, path in paths.items()},
            "files": {mode: sha256_file(path) for mode, path in paths.items()}}
    write_json(plan_path, plan)
    print(f"Frozen continuation plan: {len(hard)} rows and matched strata per arm", flush=True)
    return arms, plan


def model_test(mode, checkpoint, rows, test_identity):
    path = ARTIFACTS / f"{mode}_test_predictions.jsonl"
    meta = path.with_suffix(".meta.json")
    identity = dict(test_identity, model=model_hashes(checkpoint))
    if meta.exists():
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old["identity"] != identity or sha256_file(path) != old["predictions_sha256"]:
            raise ValueError(f"Frozen test predictions changed: {mode}")
        predictions = read_jsonl(path)
    else:
        agent = load_agent(checkpoint)
        predictions = make_predictions(rows, predict_logits(agent, make_items(agent, rows)))
        del agent
        cleanup_cuda()
        write_jsonl(path, predictions)
        write_json(meta, {"identity": identity, "predictions_sha256": sha256_file(path)})
        print(f"Evaluated {mode} on {len(predictions)} frozen test cases", flush=True)
    if any(pred["id"] != row["id"] or pred["gold_index"] != int(row["gold"])
           for pred, row in zip(predictions, rows, strict=True)):
        raise ValueError(f"Test predictions do not pair with frozen data: {mode}")
    return predictions


def simple_baselines(train_rows, test_rows):
    y = [row["gold"] for row in train_rows]
    prior = float(np.mean(y))
    majority = make_predictions(test_rows, [math.log(prior / (1 - prior))] * len(test_rows))
    encoder = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    train_features = encoder.fit_transform([row["state"] for row in train_rows])
    classifier = LogisticRegression(solver="liblinear", random_state=SFT_SEED, max_iter=500)
    classifier.fit(train_features, y)
    test_features = encoder.transform([row["state"] for row in test_rows])
    lexical = make_predictions(test_rows, classifier.decision_function(test_features))
    return {"train_prior": majority, "char_tfidf_logistic": lexical}


def macro_f1(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    return tn / np.maximum(1, 2 * tn + fp + fn) + tp / np.maximum(1, 2 * tp + fp + fn)


def paired_bootstrap(reference, candidate, seed):
    thread_counts = defaultdict(lambda: np.zeros((2, 4), dtype=np.int64))
    for ref, other in zip(reference, candidate, strict=True):
        if (ref["id"], ref["gold_index"], ref["thread_id"]) != (other["id"], other["gold_index"], other["thread_id"]):
            raise ValueError("Unpaired test predictions")
        counts = thread_counts[ref["thread_id"]]
        label = ref["gold_index"]
        counts[0, 2 * label + int(ref["logit_gap"] > 0)] += 1
        counts[1, 2 * label + int(other["logit_gap"] > 0)] += 1
    groups = np.stack(list(thread_counts.values()))
    rng = np.random.default_rng(seed)
    deltas = []
    for start in range(0, 2000, 32):
        samples = rng.integers(len(groups), size=(min(32, 2000 - start), len(groups)))
        totals = groups[samples].sum(axis=1)
        deltas.extend(macro_f1(totals[:, 1]) - macro_f1(totals[:, 0]))
    reference_f1, candidate_f1 = macro_f1(groups.sum(axis=0))
    return {"count": len(reference), "threads": len(groups), "macro_f1_delta": float(candidate_f1 - reference_f1),
            "percentile_95_ci": np.percentile(deltas, (2.5, 97.5)).tolist(), "resamples": len(deltas), "seed": seed}


def evaluate(rows, sft_rows, checkpoints):
    test = [row for row in rows if row["split"] == "test"]
    test_identity = {"manifest_sha256": sha256_file(MANIFEST), "continuation_plan_sha256":
                     sha256_file(ROOT / "reports/goemotions_noul_continuation_plan.json")}
    outputs = simple_baselines(sft_rows, test)
    for mode, predictions in outputs.items():
        write_jsonl(ARTIFACTS / f"{mode}_test_predictions.jsonl", predictions)
    for mode, checkpoint in checkpoints.items():
        outputs[mode] = model_test(mode, checkpoint, test, test_identity)

    positions = {
        "overall": list(range(len(test))),
        "human_disagreement": [i for i, row in enumerate(test) if row["category"] == "difficult"],
        "human_unanimous": [i for i, row in enumerate(test) if row["category"] == "normal"],
        "one_vote_margin": [i for i, row in enumerate(test) if row["category"] == "difficult" and
                            abs(row["human_votes"]["true"] - row["human_votes"]["false"]) == 1],
    }
    sliced = {mode: {name: [predictions[i] for i in indices] for name, indices in positions.items()}
              for mode, predictions in outputs.items()}
    comparisons = {}
    for reference, candidate in (("base", "sft"), ("control", "hard"), ("sft", "hard")):
        comparisons[f"{candidate}_minus_{reference}"] = {
            name: paired_bootstrap(sliced[reference][name], sliced[candidate][name], SFT_SEED)
            for name in positions}
    results = {"identity": test_identity,
               "checkpoints": {mode: model_hashes(path) for mode, path in checkpoints.items()},
               "predictions_sha256": {mode: sha256_file(ARTIFACTS / f"{mode}_test_predictions.jsonl") for mode in outputs},
               "metrics": {mode: {name: metrics(data) for name, data in slices.items()} for mode, slices in sliced.items()},
               "paired_comparisons": comparisons}
    report = ROOT / "reports/goemotions_noul_results.json"
    write_json(report, results)
    print(f"Wrote {relative(report)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sft", "all"), default="all")
    args = parser.parse_args()
    rows, manifest = read_inputs()
    base, identity = model_identity("base")
    if identity != manifest["base_model"]:
        raise ValueError("Base model differs from data freeze")
    sft = [row for row in rows if row.get("train_pool") == "sft"]
    validation = [row for row in rows if row["split"] == "validation"]
    checkpoints = {"base": Path(base), "sft": train("sft", Path(base), sft, validation, SFT_SEED, 2,
                   (2.5e-5, 1e-4), manifest["files"][relative(DATA)])}
    cleanup_cuda()
    if args.stage == "sft":
        return
    arms, plan = read_or_mine(rows, checkpoints["sft"])
    for mode, split in arms.items():
        checkpoints[mode] = train(mode, checkpoints["sft"], split, validation, CONTINUATION_SEED,
                                  1, (1e-5, 4e-5), plan["files"][mode])
        cleanup_cuda()
    evaluate(rows, sft, checkpoints)


if __name__ == "__main__":
    main()
