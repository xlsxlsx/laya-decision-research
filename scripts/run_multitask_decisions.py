"""Compare specialist and balanced multi-task Laya under a frozen decision matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from laya.common import QTYPES, build_sequence, temp_bucket
from safetensors.torch import save_file
from scipy.special import logsumexp

from evaluate_helpsteer2 import model_identity, score_rows as score_metrics
from laya_research.core import read_jsonl, write_json, write_jsonl
from prepare_goemotions_noul import ROOT, relative, sha256_file
from run_goemotions_noul import cleanup_cuda, load_agent, macro_f1, model_hashes
from train_typed_decisions import collate

PROTOCOL = ROOT / "docs/multitask_decision_protocol.md"
CORPUS_MANIFEST = ROOT / "reports/expanded_decision_corpus_manifest.json"
PLAN = ROOT / "reports/multitask_decision_plan.json"
RESULTS = ROOT / "reports/multitask_decision_results.json"
RUN = ROOT / "artifacts/multitask_decisions"
CATALOGS = {"banking77": ROOT / "data/source/banking77-upstream/banking_data/categories.json",
            "clinc150": ROOT / "data/processed/clinc150_categories.json"}
SEED = 20261209
TRAIN_COUNT = 6144
MICRO_BATCH = 8
ACCUMULATION = 4
UPDATE_SIZE = MICRO_BATCH * ACCUMULATION
TASKS = ("choice", "score", "noul")
ARMS = (*TASKS, "mixed")
CELLS = {"banking77": ("banking77", "test", 3079),
         "clinc150": ("clinc150", "test", 4499),
         "helpsteer2_confirmation": ("helpsteer2", "confirmation", 528),
         "helpsteer2_challenge": ("helpsteer2", "test", 498),
         "goemotions": ("goemotions", "test", 14315)}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def ranked(rows, name):
    return sorted(rows, key=lambda row: digest([SEED, name, row["id"]]))


def read_corpus():
    manifest = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    path = ROOT / manifest["corpus"]
    if sha256_file(path) != manifest["corpus_sha256"]:
        raise ValueError("Expanded corpus differs from the frozen release")
    rows = read_jsonl(path)
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != manifest["decisions"] or len(by_id) != len(rows):
        raise ValueError("Unexpected corpus size or repeated IDs")
    return rows, by_id, manifest["corpus_sha256"]


def freeze_plan(rows, corpus_hash, base_identity):
    train = defaultdict(list)
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["dataset"], row["split"]].append(row)
        if row["split"] == "train":
            train[row["dataset"]].append(row)
    banking = ranked(train["banking77"], "banking77")[:TRAIN_COUNT // 2]
    clinc = ranked(train["clinc150"], "clinc150")[:TRAIN_COUNT // 2]
    score = ranked(train["helpsteer2"], "helpsteer2")[:TRAIN_COUNT]
    noul = ranked(train["goemotions"], "goemotions")[:TRAIN_COUNT]
    pools = {"choice": ranked(banking + clinc, "choice-order"), "score": score, "noul": noul}
    third = TRAIN_COUNT // 3
    mixed_choice = ranked(banking[:third // 2] + clinc[:third // 2], "mixed-choice-order")
    mixed = []
    rng = random.Random(SEED)
    for start in range(0, third, UPDATE_SIZE):
        window = mixed_choice[start:start+UPDATE_SIZE] + score[start:start+UPDATE_SIZE] + noul[start:start+UPDATE_SIZE]
        rng.shuffle(window)
        mixed.extend(window)
    pools["mixed"] = mixed
    if any(len(pool) != TRAIN_COUNT or len({row["id"] for row in pool}) != TRAIN_COUNT for pool in pools.values()):
        raise ValueError("Each training arm requires the same number of unique decisions")
    for task in TASKS:
        if not {row["id"] for row in mixed if row["type"] == task} <= {row["id"] for row in pools[task]}:
            raise ValueError("Mixed training examples must be nested in the specialist sample")
    cells = {}
    for cell, (dataset, split, count) in CELLS.items():
        selected = by_split[dataset, split]
        if len(selected) != count:
            raise ValueError(f"Unexpected frozen evaluation size: {cell}")
        cells[cell] = [row["id"] for row in selected]
    eval_groups = {row["group_id"] for cell in CELLS.values() for row in by_split[cell[:2]]}
    if any(row["group_id"] in eval_groups for pool in pools.values() for row in pool):
        raise ValueError("Training and evaluation groups overlap")

    plan = {"protocol_sha256": sha256_file(PROTOCOL), "corpus_sha256": corpus_hash, "base_model": base_identity,
            "catalog_sha256": {name: sha256_file(path) for name, path in CATALOGS.items()},
            "seed": SEED, "micro_batch": MICRO_BATCH, "accumulation": ACCUMULATION,
            "optimizer_updates": TRAIN_COUNT // UPDATE_SIZE,
            "train_counts": {arm: dict(Counter(row["dataset"] for row in pool)) for arm, pool in pools.items()},
            "train_ids": {arm: [row["id"] for row in pool] for arm, pool in pools.items()},
            "evaluation_ids": cells}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing multitask study plan is frozen and differs")
    else:
        write_json(PLAN, plan)
    return plan


def read_catalogs():
    return {dataset: json.loads(path.read_text(encoding="utf-8")) for dataset, path in CATALOGS.items()}


def native_question(row, aliases):
    kind = row["type"]
    question = {"t": kind, "ins": row["instructions"]}
    if kind == "choice":
        labels = [value["label"] for value in row["options"]]
        catalog = aliases.get(row["dataset"])
        question["crit"] = {catalog[option["label"]] if catalog is not None else option["label"]: option["description"]
                            for option in row["options"]}
    else:
        labels = list(range(5)) if kind == "score" else [False, True]
        if kind == "score":
            question["crit"] = row["options"]
    return question, labels


def encode(agent, rows):
    catalogs = read_catalogs()
    aliases = {name: {label: f"i{index:0{2 if name == 'banking77' else 3}d}"
                      for index, label in enumerate(labels)} for name, labels in catalogs.items()}
    items = {}
    prefix_cache = {}
    for start in range(0, len(rows), 512):
        batch = rows[start:start+512]
        states = [row["state"].replace(agent.tok.mask_token, " ") for row in batch]
        tokens = agent.tok(states, add_special_tokens=False, verbose=False)["input_ids"]
        for row, state_ids in zip(batch, tokens, strict=True):
            q, labels = native_question(row, aliases)
            key = digest(q)
            if key not in prefix_cache:
                prefix_cache[key] = build_sequence(agent.tok, "", q, agent.cfg["max_len"],
                                                   agent.cfg["head_max_len"], state_ids=[])
            prefix, markers = prefix_cache[key]
            if len(markers) != len(labels) or len(prefix) + len(state_ids) > agent.cfg["max_len"]:
                raise ValueError(f"Frozen decision does not fit native input: {row['id']}")
            target = [float(row["gold"] == label) for label in labels]
            if row["split"] == "train" and sum(target) != 1:
                raise ValueError(f"Training label missing from native options: {row['id']}")
            items[row["id"]] = {"ids": prefix[:-1] + state_ids + prefix[-1:], "markers": markers,
                                "qtype": QTYPES[row["type"]], "target": target, "labels": labels}
    return items


def checkpoint_path(arm, run=RUN):
    return run / arm / "checkpoint"


def save_checkpoint(agent, path, arm, parent_hash):
    path.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().to(dtype=torch.float16, device="cpu").contiguous()
             if value.is_floating_point() else value.detach().cpu().contiguous()
             for key, value in agent.model.state_dict().items()}
    pending = path / "model.safetensors.tmp"
    save_file(state, str(pending))
    pending.replace(path / "model.safetensors")
    agent.tok.save_pretrained(path / "tokenizer")
    agent.model.encoder.config.save_pretrained(path / "encoder")
    write_json(path / "rl_agent_config.json", dict(agent.cfg, fine_tuned=True,
               model_name=f"laya-decision-matrix-{arm}", parent_model_sha256=parent_hash))


def check_completed(arm, plan, *, run=RUN, plan_path=PLAN):
    report = run / arm / "training.json"
    if not report.exists():
        return None
    previous = json.loads(report.read_text(encoding="utf-8"))
    if (previous["plan_sha256"] != sha256_file(plan_path) or previous["arm"] != arm or
        previous["optimizer_updates"] != plan["optimizer_updates"] or
        previous["checkpoint_hashes"] != model_hashes(checkpoint_path(arm, run))):
        raise ValueError(f"Existing checkpoint or identity changed: {arm}")
    return previous


def ordered_microbatches(ids, items, *, sort_by_length=True):
    for start in range(0, len(ids), UPDATE_SIZE):
        window = ids[start:start+UPDATE_SIZE]
        if sort_by_length:
            window = sorted(window, key=lambda key: len(items[key]["ids"]))
        yield [window[i:i+MICRO_BATCH] for i in range(0, len(window), MICRO_BATCH)]


def train_arm(base, arm, plan, rows_by_id, *, run=RUN, plan_path=PLAN, learning_rates=(2.5e-5, 1e-4)):
    if check_completed(arm, plan, run=run, plan_path=plan_path):
        print(f"Verified completed training arm {arm}", flush=True)
        return
    torch.manual_seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    agent = load_agent(base)
    model = agent.model
    ids = plan["train_ids"][arm]
    items = encode(agent, [rows_by_id[row_id] for row_id in ids])
    pair_weights = plan.get("score_pair_mean_weights")
    if pair_weights is not None:
        if (len(ids) % UPDATE_SIZE or MICRO_BATCH % 2 or any(
                rows_by_id[i]["type"] != "score" or rows_by_id[i]["split"] != "train" for i in ids)
                or any(rows_by_id[a]["group_id"] != rows_by_id[b]["group_id"] for a, b in zip(ids[::2], ids[1::2]))):
            raise ValueError("Score-pair batches require adjacent complete training pairs")
        bucket = temp_bucket(QTYPES["score"], 5)
        score_temperature = agent.temperature_by_options.get(bucket, agent.temperature[QTYPES["score"]])
        levels = torch.arange(5, dtype=torch.float32, device=agent.device)
    if plan.get("noul_target") == "human_vote_share":
        for row_id in ids:
            row = rows_by_id[row_id]
            if row["type"] == "noul":
                votes = row["human_votes"]
                counts = [votes["false"], votes["true"]]
                total = sum(counts)
                if (row["split"] != "train" or items[row_id]["labels"] != [False, True]
                        or min(counts) < 0 or total < 1):
                    raise ValueError(f"Invalid binary training votes: {row_id}")
                items[row_id]["target"] = [count / total for count in counts]
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    encoder, head = [], []
    for name, parameter in model.named_parameters():
        (encoder if name.startswith("encoder.") else head).append(parameter)
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": learning_rates[0]},
                                  {"params": head, "lr": learning_rates[1]}], weight_decay=0.01)
    steps = plan["optimizer_updates"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    total_tokens = padded_tokens = 0
    losses, actual_order = [], []
    projected = plan.get("target_microbatches", {}).get(arm)
    if projected is not None:
        if (len(projected) != steps or any(len(window) != ACCUMULATION or not any(window) for window in projected)
                or any(len(batch) > MICRO_BATCH for window in projected for batch in window)
                or [key for window in projected for batch in window for key in batch] != ids):
            raise ValueError(f"Target microbatches do not match the frozen training rows: {arm}")
    windows = projected if projected is not None else ordered_microbatches(ids, items, sort_by_length=pair_weights is None)
    actual_steps, microbatch_sizes = [], []
    print(f"{arm}: {len(items)} decisions, {steps} optimizer updates; {plan['train_counts'][arm]}", flush=True)
    model.train()
    for step, batches in enumerate(windows, start=1):
        optimizer.zero_grad(set_to_none=True)
        step_batches = []
        for keys in batches:
            if projected is not None:
                step_batches.append(list(keys))
            if not keys:
                continue
            actual_order.extend(keys)
            batch = [items[key] for key in keys]
            tensors = collate(batch, agent.tok.pad_token_id, agent.device)
            tokens, attention, markers, marker_mask, types, targets = tensors
            total_tokens += sum(len(row["ids"]) for row in batch)
            padded_tokens += tokens.numel()
            with torch.autocast("cuda", dtype=agent.dtype, enabled=agent.dtype in (torch.float16, torch.bfloat16)):
                logits, _ = model(tokens, attention, markers, marker_mask, types)
            loss = -(targets * logits.float().log_softmax(dim=-1)).sum(dim=-1).mean()
            if pair_weights is not None and pair_weights[arm]:
                predicted = (logits.float() / score_temperature).softmax(dim=-1) @ levels
                residual = (predicted - targets @ levels).reshape(-1, 2).mean(dim=1)
                loss = loss + pair_weights[arm] * residual.square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss in {arm} at update {step}")
            contribution = loss / ACCUMULATION if projected is None else loss * (len(batch) / UPDATE_SIZE)
            scaler.scale(contribution).backward()
            losses.append(float(loss.detach()))
            if projected is not None:
                microbatch_sizes.append(len(batch))
        if projected is not None:
            actual_steps.append(step_batches)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if step % 24 == 0 or step == steps:
            metric_name = "objective" if pair_weights is not None else "CE"
            print(f"{arm}: {step}/{steps} {metric_name}={np.mean(losses[-96:]):.4f} "
                  f"elapsed={time.perf_counter()-started:.1f}s", flush=True)
    path = checkpoint_path(arm, run)
    save_checkpoint(agent, path, arm, plan["base_model"]["model_sha256"])
    checkpoint_label = relative(path) if path.is_relative_to(ROOT) else path.as_posix()
    write_json(run / arm / "training.json", {"arm": arm, "plan_sha256": sha256_file(plan_path),
               "optimizer_updates": steps, "train_counts": plan["train_counts"][arm],
               "actual_order_sha256": digest(actual_order), "non_padding_tokens": total_tokens,
               "tokens_with_padding": padded_tokens,
               ("train_objective" if pair_weights is not None else "train_cross_entropy"):
                   float(np.average(losses, weights=microbatch_sizes)) if projected is not None else float(np.mean(losses)),
               **({"actual_microbatches_sha256": digest(actual_steps), "sample_exposures": len(actual_order),
                   "loss_denominator_per_update": UPDATE_SIZE} if projected is not None else {}),
               "training_seconds": time.perf_counter() - started, "peak_gpu_gib": torch.cuda.max_memory_allocated()/2**30,
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "checkpoint": checkpoint_label,
               "checkpoint_hashes": model_hashes(path)})


def infer_cell(agent, rows, items):
    agent.model.eval()
    by_length = sorted(range(len(rows)), key=lambda i: len(items[rows[i]["id"]]["ids"]))
    predictions = [None] * len(rows)
    with torch.inference_mode():
        start = 0
        while start < len(rows):
            # Bound the longest sequence in a microbatch before choosing its size.
            window = by_length[start:start+64]
            longest = len(items[rows[window[-1]]["id"]]["ids"])
            indices = window[:max(8, min(64, 8192 // longest))]
            batch = [items[rows[i]["id"]] for i in indices]
            ids, attention, markers, mask, types, _ = collate(batch, agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype, enabled=agent.dtype in (torch.float16, torch.bfloat16)):
                logits, _ = agent.model(ids, attention, markers, mask, types)
            raw = logits.double().cpu().numpy()
            for i, position in enumerate(indices):
                row, item = rows[position], batch[i]
                labels = item["labels"]
                qtype = item["qtype"]
                temperature = agent.temperature_by_options.get(temp_bucket(qtype, len(labels)), agent.temperature[qtype])
                scaled = raw[i, :len(labels)] / temperature
                logp = scaled - logsumexp(scaled)
                if not np.isfinite(logp).all():
                    raise ValueError(f"Unexpected probability for {row['id']}")
                p = np.exp(logp)
                result = {"id": row["id"], "group_id": row["group_id"], "gold": row["gold"],
                          "prediction": labels[int(scaled.argmax())], "probabilities": p.tolist(),
                          "log_probabilities": logp.tolist()}
                if row["type"] == "score":
                    result.update(target_score=row["gold"], expected_score=float(p @ np.arange(5)))
                elif row["type"] == "choice":
                    result.update(candidate_contains_gold=row["gold"] in labels, candidate_labels=labels)
                else:
                    result["category"] = row["category"]
                predictions[position] = result
            start += len(indices)
    return predictions


def eval_cell(agent, rows, items, arm, cell, identity, *, run=RUN):
    path = run / arm / f"{cell}_predictions.jsonl"
    meta = path.with_suffix(".meta.json")
    key = dict(identity, cell=cell, ids_sha256=digest([row["id"] for row in rows]))
    if meta.exists():
        old = json.loads(meta.read_text(encoding="utf-8"))
        if old["identity"] != key or old["predictions_sha256"] != sha256_file(path):
            raise ValueError(f"Existing evaluation changed: {arm}/{cell}")
        predictions = read_jsonl(path)
    else:
        if agent is None:
            raise FileNotFoundError(f"Required frozen predictions are missing: {path}")
        predictions = infer_cell(agent, rows, items)
        write_jsonl(path, predictions)
        write_json(meta, {"identity": key, "predictions_sha256": sha256_file(path)})
    for row, prediction in zip(rows, predictions, strict=True):
        if (row["id"], row["group_id"], row["gold"]) != (prediction["id"], prediction["group_id"], prediction["gold"]):
            raise ValueError(f"Unpaired evaluation: {arm}/{cell}")
        if row["type"] == "choice" and row["candidate_contains_gold"] != prediction["candidate_contains_gold"]:
            raise ValueError(f"Candidate hit differs from frozen input: {row['id']}")
    return predictions, sha256_file(path)


def choice_metrics(rows, labels):
    indices = {label: index for index, label in enumerate(labels)}
    size = len(indices)
    actual = np.asarray([indices[row["gold"]] for row in rows])
    predicted = np.asarray([indices[row["prediction"]] for row in rows])
    hits = np.asarray([row["candidate_contains_gold"] for row in rows], dtype=bool)
    correct = actual == predicted
    table = np.bincount(size * actual + predicted, minlength=size*size).reshape(size, size)
    per_class = 2 * table.diagonal() / np.maximum(1, table.sum(axis=0) + table.sum(axis=1))
    return {"count": len(rows), "accuracy": float(correct.mean()), "macro_f1": float(per_class.mean()),
            "retrieval_recall": float(hits.mean()), "retrieval_misses": int((~hits).sum()),
            "accuracy_given_hit": float(correct[hits].mean())}


def binary_metrics(rows):
    indices = [2 * int(row["gold"]) + int(row["prediction"]) for row in rows]
    counts = np.bincount(indices, minlength=4)
    tn, fp, fn, tp = (int(value) for value in counts)
    return {"count": len(rows), "accuracy": (tn + tp) / len(rows), "macro_f1": float(macro_f1(counts)),
            "positive_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "positive_prediction_rate": (tp + fp) / len(rows), "confusion_tn_fp_fn_tp": counts.tolist()}


def cell_metrics(cell, rows, catalogs):
    if cell in catalogs:
        return choice_metrics(rows, catalogs[cell])
    if cell.startswith("helpsteer2"):
        metrics = score_metrics(rows)
        metrics.pop("latency_ms")
        return metrics
    metrics = binary_metrics(rows)
    metrics["human_disagreement"] = binary_metrics([r for r in rows if r["category"] == "difficult"])
    return metrics


def paired_interval(reference, candidate, kind):
    grouped = defaultdict(lambda: np.zeros(8 if kind == "noul" else 2, dtype=np.float64))
    for ref, other in zip(reference, candidate, strict=True):
        if (ref["id"], ref["gold"], ref["group_id"]) != (other["id"], other["gold"], other["group_id"]):
            raise ValueError("Cannot bootstrap unmatched cases")
        group = grouped[ref["group_id"]]
        if kind == "noul":
            label = int(ref["gold"])
            group[2 * label + int(ref["prediction"])] += 1
            group[4 + 2 * label + int(other["prediction"])] += 1
        elif kind == "choice":
            group[0] += int(other["prediction"] == ref["gold"]) - int(ref["prediction"] == ref["gold"])
            group[1] += 1
        else:
            group[0] += abs(other["expected_score"] - ref["gold"]) - abs(ref["expected_score"] - ref["gold"])
            group[1] += 1

    groups = np.stack(list(grouped.values()))
    if kind == "noul":
        def difference(totals):
            return macro_f1(totals[..., 4:]) - macro_f1(totals[..., :4])
    else:
        def difference(totals):
            return totals[..., 0] / totals[..., 1]

    rng = np.random.default_rng(SEED)
    resamples = 2000
    boot = []
    for start in range(0, resamples, 32):
        indices = rng.integers(len(groups), size=(min(32, resamples - start), len(groups)))
        boot.extend(difference(groups[indices].sum(axis=1)))
    return {"delta": float(difference(groups.sum(axis=0))), "paired_95_ci": np.percentile(boot, (2.5, 97.5)).tolist(),
            "count": len(reference), "groups": len(groups), "resamples": resamples, "seed": SEED}


def evaluate(base, plan, by_id, *, run=RUN, plan_path=PLAN, results_path=RESULTS, reuse_base=False):
    model_paths = {"base": base, **{arm: checkpoint_path(arm, run) for arm in ARMS}}
    training = {arm: check_completed(arm, plan, run=run, plan_path=plan_path) for arm in ARMS}
    if any(summary is None for summary in training.values()):
        raise RuntimeError("All four training arms must be complete before evaluating the frozen test matrix")
    eval_rows = {cell: [by_id[row_id] for row_id in ids] for cell, ids in plan["evaluation_ids"].items()}
    catalogs = read_catalogs()
    matrices, raw, files = {}, {}, {}
    checkpoints = {arm: model_hashes(path) for arm, path in model_paths.items()}
    items = None
    study_sha = sha256_file(plan_path)
    base_sha = sha256_file(PLAN) if reuse_base else study_sha
    for arm, path in model_paths.items():
        from_cache = reuse_base and arm == "base"
        agent = None if from_cache else load_agent(path)
        if items is None and agent is not None:
            items = encode(agent, [row for rows in eval_rows.values() for row in rows])
        matrices[arm], raw[arm], files[arm] = {}, {}, {}
        for cell, rows in eval_rows.items():
            predictions, checksum = eval_cell(agent, rows, items, arm, cell,
                                               {"plan_sha256": base_sha if from_cache else study_sha,
                                                "model": checkpoints[arm]}, run=RUN if from_cache else run)
            raw[arm][cell] = predictions
            files[arm][cell] = checksum
            matrices[arm][cell] = cell_metrics(cell, predictions, catalogs)
            print(f"Evaluated {arm}/{cell} ({len(predictions)} decisions)", flush=True)
        del agent
        cleanup_cuda()

    comparisons = {}
    for cell, rows in eval_rows.items():
        kind = rows[0]["type"]
        comparisons[cell] = {f"mixed_minus_{reference}": paired_interval(raw[reference][cell], raw["mixed"][cell], kind)
                             for reference in ("base", kind)}
        if kind == "noul":
            comparisons["goemotions_human_disagreement"] = {
                f"mixed_minus_{reference}": paired_interval(
                    [r for r in raw[reference][cell] if r["category"] == "difficult"],
                    [r for r in raw["mixed"][cell] if r["category"] == "difficult"], kind)
                for reference in ("base", kind)}
    result = {"plan_sha256": study_sha, "checkpoint_hashes": checkpoints, "training": training,
              "metrics": matrices, "paired_comparisons": comparisons, "predictions_sha256": files}
    if reuse_base:
        result["baseline_plan_sha256"] = base_sha
    write_json(results_path, result)
    print(f"Wrote {results_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    args = parser.parse_args()
    rows, by_id, corpus_hash = read_corpus()
    base, base_identity = model_identity("base")
    plan = freeze_plan(rows, corpus_hash, base_identity)
    if args.stage != "evaluate":
        for arm in ARMS:
            train_arm(Path(base), arm, plan, by_id)
            cleanup_cuda()
    if args.stage != "train":
        evaluate(Path(base), plan, by_id)


if __name__ == "__main__":
    main()
