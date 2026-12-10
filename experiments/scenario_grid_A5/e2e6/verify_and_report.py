"""Audit the B6 paired comparison and publish its budget and first-hit curves."""

from collections import Counter
import csv
import math
from random import Random
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from run_b6 import B3, LOCK, ROOT, SAFE, SPEC, b0, set_status, verify_lock
from research_delivery.src.scenario_grid_admission import digest, read_json


def require(condition, label):
    if not condition:
        raise RuntimeError(f"B6 verification failed: {label}")


def first_match(history, target):
    return next((row["evaluation"] for row in history if row["valid"]
                 and row["node_deficit"] == 0 and row["twt"] <= target + 1e-8), None)


def verify():
    verify_lock()
    spec = read_json(SPEC)
    refs = read_json(LOCK)["references"]
    manifest_path = ROOT / "walks.json"
    listed = read_json(manifest_path)
    expected = {(case, seed, arm) for case in spec["cases"] for seed in spec["paired_seeds"] for arm in spec["starts"]}
    paired = {}
    hashes = {}
    reuse = {}
    runtime = []
    case_prior = {}
    for seed, ref in refs.items():
        case = b0.case_for(ref)
        lots = b0.catalog(case)
        case_prior[seed] = (
            sorted(lots), {"B3": read_json(B3 / "scorer" / f"{seed}_priority.json")["priority"],
                           **{arm: b0.initial_order(case, lots, arm) for arm in ("R0", "EDD")}}
        )
    for entry in listed:
        label = f"{entry['case']}/{entry['seed']}/{entry['canonical']}"
        file = ROOT / entry["path"]
        item = read_json(file)
        case, seed = entry["case"], entry["seed"]
        ref = refs[case]
        require(item["case"] == case and item["seed"] == seed and item["arm"] == entry["canonical"], label)
        require(item["lock_sha256"] == digest(LOCK) and item["case_sha256"] == ref["sha256"], f"{label} hashes")
        require(item["aliases"] == entry["logical_arms"], f"{label} aliases")
        require(set(item["curve"]) == {str(n) for n in spec["budgets"]}, f"{label} budgets")
        ids, priorities = case_prior[case]
        randomized = ids.copy()
        Random(f"B6/start/{case}/{seed}").shuffle(randomized)
        for arm in item["aliases"]:
            require(item["initial"] == (randomized if arm == "random" else priorities[arm]), f"{label} {arm} initial")
            key = case, seed, arm
            require(key not in paired, f"{label} duplicate arm")
            paired[key] = item
        history = item["history"]
        require([row["evaluation"] for row in history] == list(range(1, 301)), f"{label} evaluation sequence")
        seen = history[0]
        require(seen["mode"] == "initial" and seen["valid"] and seen["accepted"], f"{label} initial")
        for row in history[1:]:
            if row["valid"]:
                goal = row["twt"] + row["node_deficit"] * b0.m9.PENALTY
                require(abs(goal - row["objective"]) < 1e-8, f"{label} SA objective")
                if goal <= seen["objective"]:
                    require(row["accepted"], f"{label} acceptance of non-worsening move")
                if row["accepted"]:
                    seen = row
            else:
                require(not row["accepted"], f"{label} invalid accepted")
            require(row["temperature"] == b0.m9.temperature(row["evaluation"] - 1), f"{label} temperature")
        hit = first_match(history, ref["SA"] * 1.02)
        feasible = first_match(history, math.inf)
        require(item["first_target"] == hit and item["first_feasible"] == feasible, f"{label} first hit")
        for budget in spec["budgets"]:
            tally = item["curve"][str(budget)]
            chosen = min((row for row in history[:budget] if row["valid"]),
                         key=lambda row: (row["node_deficit"] != 0, row["objective"], row["makespan"], row["evaluation"]))
            require(chosen["evaluation"] == tally["winner_evaluation"] and
                    all(tally[k] == chosen[k] for k in tally if k != "winner_evaluation"), f"{label}/{budget} archive")
            require(chosen["evaluation"] in item["stock_verified_evaluations"], f"{label}/{budget} stock audit")
        hashes[entry["path"]] = digest(file)
        reuse[label] = sum(not row["resimulated"] for row in history[1:])
        runtime.append(item["elapsed_seconds_including_audits"])
    require(set(paired) == expected, "logical walk coverage")
    return spec, refs, paired, hashes, reuse, runtime


def write_csv(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def escaped_list(items):
    return "／".join("未达" if n is None else str(n) for n in items)


def rated_comparisons(spec, paired):
    case_checks = {}
    pair_rows = []
    for case in spec["cases"]:
        outcomes = []
        for seed in spec["paired_seeds"]:
            study = paired[case, seed, "B3"]
            reference = paired[case, seed, "R0"]["curve"]["300"]
            b3_100 = study["curve"]["100"]
            paired_hit = first_match(study["history"], reference["twt"])
            if (b3_100["node_deficit"] == 0 and reference["node_deficit"] == 0
                and b3_100["twt"] <= reference["twt"] + 1e-8):
                outcome = "tie" if abs(b3_100["twt"] - reference["twt"]) <= 1e-8 else "win"
            else:
                outcome = "loss_deficit" if b3_100["node_deficit"] else "loss_TWT"
            require(reference["node_deficit"] == 0, f"{case}/{seed} R0 feasible archive")
            outcomes.append(outcome)
            pair_rows.append({"case": case, "seed": seed, "B3_TWT_100": b3_100["twt"],
                              "B3_deficit_100": b3_100["node_deficit"], "R0_TWT_300": reference["twt"],
                              "R0_deficit_300": reference["node_deficit"], "B3_first_match_paired_R0_300": paired_hit,
                              "outcome": outcome})
        tally = Counter(outcomes)
        matches = tally["win"] + tally["tie"]
        case_checks[case] = {"paired_100_no_worse": matches, "wins": tally["win"], "ties": tally["tie"],
                             "loss_deficit": tally["loss_deficit"], "loss_TWT": tally["loss_TWT"],
                             "minimum": spec["paired_gate"]["minimum_pairs_per_case"],
                             "passed": matches >= spec["paired_gate"]["minimum_pairs_per_case"]}
    return case_checks, pair_rows


def plot(spec, refs, summaries):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(11.1, 5.8), sharex=True)
    colors = dict(B3="#315E49", EDD="#AB502D", R0="#534CA3", random="#627181")
    names = dict(B3="B3", EDD="EDD", R0="R0", random="随机")
    for index, case in enumerate(spec["cases"]):
        upper, lower = axes[:, index]
        budgets = spec["budgets"]
        for arm in spec["starts"]:
            points = summaries[case][arm]["budgets"]
            twt = [float("nan") if points[str(b)]["median_feasible_twt"] is None
                   else points[str(b)]["median_feasible_twt"] for b in budgets]
            counts = [points[str(b)]["feasible_count"] for b in budgets]
            line = "--" if arm == "EDD" else "-"
            upper.plot(budgets, twt, marker="o", linestyle=line, color=colors[arm], label=names[arm], linewidth=1.65)
            lower.plot(budgets, counts, marker="o", linestyle=line, color=colors[arm], linewidth=1.65)
        upper.axhline(refs[case]["SA"] * 1.02, color="#858B90", ls=":", label="SA × 1.02")
        upper.set_title(f"{case} · {refs[case]['load']} 单")
        lower.set_ylim(-0.25, 5.4)
        lower.yaxis.set_major_locator(MaxNLocator(integer=True))
        lower.set_xticks(budgets)
        lower.set_xlabel("评估次数（含起点）")
        for ax in (upper, lower):
            ax.grid(axis="y", color="#e6e7ec", linewidth=0.65)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("可行 TWT 中位数（加权分钟）")
    axes[1, 0].set_ylabel("零欠产种子数（共 5 个）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92), h_pad=1.65)
    fig.savefig(ROOT / "budget_twt.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def publish(spec, refs, paired, hashes, reuse, runtime):
    pair_checks, comparisons = rated_comparisons(spec, paired)
    curve_rows, hit_rows, summaries = [], [], {}
    report = [
        "# B6 学习排序初始化与模拟退火", "",
        "三份冻结 A5 开发留出、四种起点、五个配对 seed。起点计作第 1 次，"
        "各档复用同一条 300 次轨迹的前缀。采用相同 M9 邻域、惩罚、Metropolis 接受规则、降温与最快合法班组。"
        "只保存当前预算中评估过的零欠产解作为有效交付解。", "",
        "主判据要求同工况同 seed 的 B3 第 100 次预算档达到 R0 第 300 次档的零欠产 TWT，"
        "三个工况都至少达成 3/5。另记首次达到零欠产且 TWT ≤ 历史可行 SA 的 102% 的次数。", "",
        "| 案例 | 起点 | 50 次 零欠产／中位 TWT | 100 次 | 200 次 | 300 次 | 首次达到 SA × 1.02（按 seed） |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for case in spec["cases"]:
        summaries[case] = {}
        for arm in spec["starts"]:
            runs = [paired[case, seed, arm] for seed in spec["paired_seeds"]]
            hits = [item["first_target"] for item in runs]
            fields = []
            results = {}
            for budget in spec["budgets"]:
                feasible = []
                twt_all = []
                deficits = []
                for run in runs:
                    row = run["curve"][str(budget)]
                    twt_all.append(row["twt"])
                    deficits.append(row["node_deficit"])
                    if row["node_deficit"] == 0:
                        feasible.append(row["twt"])
                    curve_rows.append({"case": case, "arm": arm, "seed": run["seed"], "budget": budget,
                                       "TWT": row["twt"], "node_deficit": row["node_deficit"],
                                       "winner_evaluation": row["winner_evaluation"]})
                mid = median(feasible) if feasible else None
                results[str(budget)] = {"feasible_count": len(feasible), "median_feasible_twt": mid,
                                        "median_selected_twt": median(twt_all), "median_node_deficit": median(deficits)}
                fields.append(f"{len(feasible)}/5／{mid:,.2f}" if feasible else "0/5／—")
            for run in runs:
                hit_rows.append({"case": case, "arm": arm, "seed": run["seed"], "threshold_TWT": run["threshold_TWT"],
                                 "first_zero_deficit": run["first_feasible"], "first_target": run["first_target"],
                                 "censored_at": 300 if run["first_target"] is None else None})
            summaries[case][arm] = {"budgets": results, "first_target_counts": hits,
                                     "target_hits_by_300": sum(hit is not None for hit in hits)}
            report.append(f"| {case} | {arm} | {' | '.join(fields)} | {escaped_list(hits)} |")
    report += ["", "| 案例 | B3 100 次胜／平／因欠产未达／因 TWT 未达 | 通过 |",
               "|---|---:|---|"]
    for case, checks in pair_checks.items():
        fields = [checks[k] for k in ("wins", "ties", "loss_deficit", "loss_TWT")]
        report.append(f"| {case} | {escaped_list(fields)} | {'是' if checks['passed'] else '否'} |")
    report += ["", "| 案例 | 起点 | 300 次档全部种子 TWT 中位数 | 300 次档节点欠产中位数 |",
               "|---|---|---:|---:|"]
    for case in spec["cases"]:
        for arm in spec["starts"]:
            point = summaries[case][arm]["budgets"]["300"]
            report.append(f"| {case} | {arm} | {point['median_selected_twt']:,.2f} | {point['median_node_deficit']} |")
    report += ["", "可行 TWT 中位数只使用零欠产种子，图和表同时给出可行种子数。未达标的首次次数在 300 处右删失。",
               "380300 的 EDD 与 R0 起点相同，同 seed 的记录共用一条经验证的轨迹。",
               "所有预算档的入选排程均用原 A5 执行器独立复播。正式测试读取和训练回合均为 0。", ""]
    affinity = ROOT / "runtime_affinity.json"
    if affinity.exists():
        report.extend(["末批部分实验进程移到空闲性能核心。主判据使用评估次数，墙钟耗时反映本机两阶段的运行条件。", ""])
    write_csv("budget_curve.csv", curve_rows)
    write_csv("first_target.csv", hit_rows)
    write_csv("paired_100_vs_300.csv", comparisons)
    plot(spec, refs, summaries)
    report_path = ROOT / "report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    passed = len(pair_checks) == spec["paired_gate"]["required_cases"] and all(c["passed"] for c in pair_checks.values())
    decision = {
        "phase": "learning_prior_validated" if passed else "learning_prior_gate_failed",
        **SAFE, "passed": passed, "keep_B3_initialization_for_current_method": passed, "paired_gate": pair_checks,
        "curves_and_first_hit": summaries, "logical_walks": len(paired), "actual_walks": len(hashes),
        "logical_evaluations": len(paired) * 300, "canonical_evaluations": len(hashes) * 300,
        "schedule_reuses_within_walks": sum(reuse.values()), "walk_elapsed_seconds_median": median(runtime),
        "lock_sha256": digest(LOCK), "walks_sha256": digest(ROOT / "walks.json"), "walk_hashes": hashes,
        "artifact_sha256": {name: digest(ROOT / name) for name in ("budget_curve.csv", "first_target.csv",
                            "paired_100_vs_300.csv", "budget_twt.png", "report.md")},
    }
    if affinity.exists():
        decision["artifact_sha256"][affinity.name] = digest(affinity)
    b0.a4.seal(ROOT / "decision.json", decision)
    set_status(decision["phase"], decision_sha256=digest(ROOT / "decision.json"),
               logical_walks=len(paired), physical_walks=len(hashes), passed=passed)
    print(decision["phase"], pair_checks, flush=True)


if __name__ == "__main__":
    publish(*verify())
