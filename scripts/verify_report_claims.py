"""Bind the numeric statements in the Chinese project report to replayed measurements."""

import re
from statistics import mean

import calibrate_clinc150_oos as clinc
from verify_reproduction_bundle import ROOT, close, read, read_jsonl, read_saved, sha, study


def route(path):
    rows = read_jsonl(ROOT / path)
    return mean(r["gold_intent"] == r["prediction_intent"] for r in rows), [
        (r["id"], r["gold_intent"], r["candidate_intents"]) for r in rows]


def signed(n, digits):
    return f"{n:+.{digits}f}".replace("-", "−")


def check_report(v2, followups):
    path = ROOT / "reports/proposal_completion_report.md"
    body = path.read_text(encoding="utf8")
    matched = []
    def phrase(text):
        if text not in body:
            raise ValueError(f"Report disagrees with evidence: {text}")
        matched.append(text)

    for target in re.findall(r"\]\(([^)]+)\)", body):
        if not (path.parent / target.split("#")[0]).exists():
            raise FileNotFoundError(target)
    common = None
    for arm, prefix in (("base", "准确率 "), ("sft", "准确率 "), ("control", "同预算普通续训 "), ("hard", "困难候选续训 ")):
        record = read(f"reports/clinc150_{arm}_test.json")
        accuracy, cases = route(record["predictions_path"])
        if len(cases) != 4500 or common is not None and cases != common:
            raise ValueError(f"CLINC routing examples differ: {arm}")
        common = cases
        phrase(prefix + f"{accuracy:.2%}")
    logits = read_jsonl(clinc.ART / "id_test_logits.jsonl")
    cal = read(clinc.OUT / "results.json")
    eces = []
    for mode, t in (("raw", 1.), ("calibrated", cal["temperature"]["relative_temperature"])):
        predictions = clinc.probabilities(logits, t)
        metric = clinc.intent_metrics(predictions, study.read_catalogs()["clinc150"])
        close(metric["ece_15_end_to_end"], cal["modes"][mode]["id_test"]["ece_15_end_to_end"], mode)
        close(metric["end_to_end_accuracy"], accuracy, "calibration preserves intent")
        eces.append(metric["ece_15_end_to_end"])
    phrase(f"置信度误差从 {eces[0]:.4f} 降到 {eces[1]:.4f}")
    bank = [route(read(f"reports/banking77_retrieved8_{a}.json")["predictions_path"]) for a in ("base", "sft")]
    if bank[0][1] != bank[1][1]:
        raise ValueError("BANKING routing examples differ")
    phrase(f"{bank[0][0]:.2%} 提升到 {bank[1][0]:.2%}")
    gains = []
    bank_repeat = read("reports/banking77_multiseed/summary.json")
    for seed in bank_repeat["seeds"]:
        base = ROOT / f"artifacts/banking77/multiseed/seed_{seed}"
        ordinary, hard = [route(base / a / "test_predictions.jsonl") for a in ("control", "hard")]
        if ordinary[1] != hard[1]:
            raise ValueError("Unpaired BANKING comparison")
        gains.append(hard[0] - ordinary[0])
    close(mean(gains), bank_repeat["aggregate"]["test"]["paired_accuracy_gain"]["mean"], "BANKING four seeds")
    phrase(f"平均提高 **{100*mean(gains):.2f} 个百分点**")

    phrase(f"{len(v2):,} 条去重决策，其中 {sum(r['split'] == 'train' for r in v2):,} 条属于训练划分")
    difficult = sum(r["split"] == "test" and r.get("category") == "difficult" for r in v2)
    phrase(f"{difficult:,} 条困难测试样本，占 **{difficult/len(v2):.2%}**")
    ambiguity = read("reports/goemotions_ambiguity_plan.json")
    phrase(f"{len(ambiguity['ambiguous_ids'])} 条无可靠多数")
    phrase(f"{len(ambiguity['slices']['tied'])} 条平票题")
    scale = read("reports/decision_data_scale_replication_summary.json")["50k_minus_10k"]
    for k, label in (("banking77", "银行意图路由准确率"), ("goemotions", "二元判断宏 F1 ")):
        if min(x["delta"] for x in scale[k]["by_seed"].values()) <= 0:
            raise ValueError(f"Scale gain changed sign: {k}")
        phrase(f"{label}平均高 **{100*scale[k]['mean']:.2f} 个百分点**")
    comparison = read("reports/multitask_replication_summary.json")["metrics"]
    for cell in ("banking77", "clinc150", "goemotions", "helpsteer2_confirmation"):
        for seed, value in comparison["mixed"][cell]["by_seed"].items():
            base = comparison["base"][cell]["by_seed"][seed]
            if (base-value if cell.startswith("helpsteer") else value-base) <= 0:
                raise ValueError(f"Mixed versus original: {seed}/{cell}")

    history = read("reports/hard_cross_source_results.json")
    initial = ROOT / "artifacts/final_hard_continuation/evaluation"
    hard_repeat = read("reports/final_hard_continuation_replication_summary.json")
    hard_gaps = []
    for i, seed in enumerate(hard_repeat["training_seeds"]):
        folder = (initial if i == 0 else ROOT / f"artifacts/final_hard_continuation_replication/seed_{seed}/evaluation")
        data = [read_jsonl(folder / a / "goemotions_predictions.jsonl") for a in ("ordinary", "hard_mix")]
        if [(r["id"], r["gold"], r["category"]) for r in data[0]] != [(r["id"], r["gold"], r["category"]) for r in data[1]]:
            raise ValueError("Unpaired hard continuation")
        vals = [study.binary_metrics([r for r in rows if r["category"] == "difficult"])["macro_f1"] for rows in data]
        gap = vals[1] - vals[0]
        close(gap, hard_repeat["endpoints"]["goemotions_human_disagreement"]["by_seed"][str(seed)]["delta"], str(seed))
        hard_gaps.append(gap)
    plan = read("reports/final_hard_continuation_plan.json")
    if max(hard_gaps) >= 0 or len(plan["replacements"]["hard_mix"])*4 != plan["train_counts"]["hard_mix"]["goemotions"]:
        raise ValueError("Hard continuation statement differs")
    phrase(f"平均低 **{-100*mean(hard_gaps):.2f} 个百分点**")
    for cell in ("helpsteer1", "friends", "emotionpush"):
        values = []
        for a in ("base", "final"):
            rows = read_saved(initial / a / f"{cell}_predictions.jsonl", history["predictions_sha256"][a][cell])
            if cell == "helpsteer1":
                value = mean(abs(p["expected_score"] - p["gold"]) for p in rows)
            else:
                value = study.binary_metrics(rows)["macro_f1"]
            values.append(value)
        if cell == "helpsteer1":
            phrase(f"{values[0]:.3f} 增到 {values[1]:.3f}")
        elif values[1] <= values[0]:
            raise ValueError(f"Binary transfer direction changed: {cell}")
    reliability = read("reports/final_multitask_calibration.json")["metrics"]["banking77"]
    phrase(f"{100*reliability['before']['ece_15']:.1f} 个百分点降到 {100*reliability['after']['ece_15']:.1f} 个百分点")
    speed = read("reports/final_multitask_efficiency.json")["aggregated"]["final"]
    for key in ("p50", "p95"):
        phrase(f"**{speed['overall']['full_ms'][key]:.0f} 毫秒内**")
    phrase(f"**{speed['overall']['serial_requests_per_second']:.0f} 条**")
    phrase(f"**{speed['peak_allocated_gpu_bytes']/2**30:.2f} GiB**")

    blind = followups["scope_blind"]
    summary = blind["summary"]
    for mode, label in (("margin_lexical", "分类分差＋检索相似度差（主策略）"), ("max_probability", "最大意图概率（预设对照）")):
        a = summary["test"][mode]
        phrase(f"| {label} | {a['false_accepts']}/{a['oos_total']}（{a['false_accept_rate']:.2%}） | "
               f"{a['upper95_one_sided']:.2%} | {a['id_accepted']}/{a['id_total']}（{a['id_coverage']:.2%}） | "
               f"{a['accepted_errors']}/{a['id_accepted']} |")
    upper = [summary["extra"][k]["upper95_one_sided"] for k in ("margin_lexical", "max_probability")]
    phrase(f"上限分别为 {upper[0]:.2%} 和 {upper[1]:.2%}")
    if (blind["primary"] != "margin_lexical" or summary["test"]["margin_lexical"]["below_5pct_confirmed"] or
            not summary["test"]["max_probability"]["below_5pct_confirmed"] or min(upper) < .05):
        raise ValueError("Scope verdict differs")

    shared = followups["cross_source_rejection"]
    banking = followups["clinc_independent_blind"]
    massive = shared["panels"]["massive"]
    independent = banking["metrics"]
    phrase(f"最高概率严格大于 `{shared['threshold']!r}` 才接收")
    phrase(f"上限均低于 5%，范围内覆盖率分别为 **{massive['id_coverage']:.2%} 和 {independent['id_coverage']:.2%}**")
    for name, panel in (("MASSIVE 英文盲测", massive), ("CLINC 官方历史复测", shared["panels"]["clinc"]),
                        ("独立银行众包盲测，按 CLINC150 判定范围", independent)):
        if panel["upper95_one_sided"] >= .05:
            raise ValueError(f"Shared threshold verdict differs: {name}")
        lo, hi = panel["id_coverage_ci95"]
        phrase(f"| {name} | {panel['false_accepts']}/{panel['oos_total']:,}（{panel['false_accept_rate']:.2%}） | "
               f"{panel['upper95_one_sided']:.2%} | {panel['id_accepted']}/{panel['id_total']:,}"
               f"（{panel['id_coverage']:.2%}），{lo:.2%}–{hi:.2%} | {panel['accepted_errors']}/{panel['id_accepted']} |")
    slices = banking["by_source_intent"]
    if len(slices) != 6 or independent["false_accepts"] != 1 or slices["hours"]["false_accepts"] != 1:
        raise ValueError("Independent panel intent breakdown differs")
    phrase(f"共保留 **{banking['requests']} 条**，覆盖六类银行业务")
    counts = [f"{slices[k]['id_accepted']}/{slices[k]['id_total']}" for k in ("balance", "checks", "routing")]
    phrase(f"分别接收 **{'、'.join(counts)}**。唯一误接收来自网点营业时间查询")

    labels = {"banking77": "BANKING77 准确率", "clinc150": "CLINC150 准确率",
              "helpsteer2_confirmation": "HelpSteer2 同来源 MAE", "helpsteer2_challenge": "HelpSteer2 来源变化 MAE",
              "goemotions": "GoEmotions 总体宏 F1", "goemotions_human_disagreement": "GoEmotions 人工分歧宏 F1"}
    for cell, v in followups["target_exposure"]["endpoints"].items():
        score = cell.startswith("helpsteer")
        digits, factor = (4, 1) if score else (2, 100)
        phrase(f"| {labels[cell]} | {signed(factor*v['old_gap_mean'], digits)} | "
               f"{signed(factor*v['matched_gap_mean'], digits)} ± {factor*v['matched_gap_sd']:.{digits}f} |")
        for lo, hi in v["paired_95_ci_by_seed"]:
            if (score and not lo <= 0 <= hi) or (cell.startswith("goemotions") and hi >= 0):
                raise ValueError(f"Paired interval interpretation differs: {cell}")

    budget = followups["score_budget"]
    for model, label in (("base", "原始 Laya"), ("score_sft", "评分单任务"), ("final_mixed", "最终混训")):
        cells = []
        for source in ("prism", "oasst1"):
            minima = budget["minimum_stable_tested_budget"][source][model]
            cells.append(f"{minima['mae']} 题" if minima["mae"] is not None else "至 100 题未达到")
            if minima["within_prompt_accuracy"] is not None:
                raise ValueError("Ranking conclusion differs")
        phrase(f"| {label} | {cells[0]} | {cells[1]} | 两来源均未达到 |")
    for source in ("prism", "oasst1"):
        curves = budget["metrics"][source]
        old, new = [curves["final_mixed"][n]["mae"]["mean"] for n in ("0", "25")]
        phrase(f"{old:.4f} 降至 {new:.4f}")
        if curves["base"]["0"]["mae"]["mean"] >= new:
            raise ValueError(f"Zero-label model comparison differs: {source}")
    return {"report_sha256": sha(path), "matched_passages": matched, "banking_hard_gain_by_seed": gains,
            "binary_hard_gap_by_seed": hard_gaps, "clinc150_ece": eces}
