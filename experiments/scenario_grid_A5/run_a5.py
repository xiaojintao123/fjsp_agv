"""Calibrate resources on fixed A4 development cases and replay the A4 probe."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
A4 = ROOT.parent / "scenario_grid_A4/sequence_setup"
M1 = ROOT.parent / "scenario_grid_M1_20261208"
sys.path[:0] = [str(A4), str(PROJECT)]

import run as a4
from factory_worker.atomic_io import atomic_json
from factory_worker.delivery_objective import score_deliveries
from factory_worker.environment import InfeasibleSchedule, work_segments
from factory_worker.workbook import SourceWorkbook
from research_delivery.src.scenario_grid_a3_input import read_a3
from research_delivery.src.scenario_grid_admission import digest, read_json
from research_delivery.src.scenario_grid_development import archive_trace, finish, fingerprint
from research_delivery.src.scenario_grid_setup import audit_setup_schedule, read_setup_matrix


LOCK = ROOT / "A5.lock.json"
SPEC = ROOT / "protocol.json"
SOURCE = A4 / "source_workbook.xlsx"
VARIANT = ROOT / "capacity_variant.xlsx"
SAFE = {"training_episodes": 0, "formal_test_cases_read": 0, "training_locked": True, "auto_resume": False}


def state(phase, **details):
    atomic_json(ROOT / "status.json", {"phase": phase, **SAFE, **details})


def sources():
    spec = a4.verify_lock()
    decision = read_json(A4 / "probe/decision.json")
    for name, key in (("scenario_freeze.json", "scenario_freeze_sha256"), ("probe/sites.lock.json", "sites_sha256")):
        if digest(A4 / name) != decision[key]:
            raise RuntimeError(f"A4 replay input changed: {name}")
    return spec, list(a4.load_cases(read_json(A4 / "scenario_freeze.json"), spec))


def register():
    _, cases = sources()
    plan = read_json(SPEC)
    if digest(a4.WORKBOOK) != digest(SOURCE):
        raise RuntimeError("Current desktop workbook and frozen A4 source differ")
    if read_json(M1 / "decision.json")["calibrated_device_counts"] != plan["equipment"]:
        raise RuntimeError("A5 device counts differ from M1")
    locks = [SPEC, Path(__file__), ROOT / "edit_workbook.mjs", SOURCE, A4 / "A4.setup.lock.json",
             A4 / "protocol.json", A4 / "probe/decision.json", A4 / "probe/sites.lock.json", A4 / "scenario_freeze.json",
             M1 / "binding.md", M1 / "decision.json"]
    a4.seal(LOCK, {"id": plan["id"], "source_workbook_sha256": digest(SOURCE), **SAFE,
                   "sha256": {p.relative_to(PROJECT).as_posix(): digest(p) for p in locks}})
    for filename, sha in read_json(LOCK)["sha256"].items():
        if digest(PROJECT / filename) != sha:
            raise RuntimeError(f"A5 locked input changed: {filename}")
    return cases


def staffing(data):
    roster = Counter(w["team"] for w in data["workers"])
    hard_minimum, pure_internal_max = Counter(), Counter()
    for op in data["operations"].values():
        for team, demand in op["crews"].items():
            hard_minimum[team] = max(hard_minimum[team], max(0, demand - op["external_cap"]))
            pure_internal_max[team] = max(pure_internal_max[team], demand)
    return dict(roster), dict(hard_minimum), dict(pure_internal_max)


def utilization_bound(case, counts):
    instance = case["instance"]
    nominal = Counter()
    mandatory = Counter()
    operations = {row["id"]: row for row in instance["operations"]}
    for order in case["orders"]:
        for oid, bom in instance["bom"][order["model"]].items():
            op = operations[oid]
            minutes = op["cycle_minutes"] * order["quantity"] * bom["runs_per_product"]
            for team, crew in op["crews"].items():
                nominal[team] += minutes * crew
                mandatory[team] += minutes * max(0, crew - instance["external_per_operation"][oid])
    if any(worker.get("duration_factor", 1) != 1 for worker in instance["workers"]):
        raise RuntimeError("The registered labor bound requires unit duration factors")
    day = instance["day_minutes"]
    shifts = max(math.ceil(minutes / (day * counts[team])) for team, minutes in mandatory.items())
    return {"crew_workload": nominal, "mandatory_internal": mandatory, "min_shifts": shifts,
            "upper_utilization": {team: nominal[team] / (shifts * day * size) for team, size in counts.items()}}


def keep_worker_ids(workers, counts, absent):
    teams = defaultdict(list)
    for worker in workers:
        if not worker.get("external"):
            teams[worker["team"]].append(worker["id"])
    kept = {worker for team, size in counts.items()
            for worker in sorted(teams[team], key=lambda wid: (wid not in absent, wid))[:size]}
    if len(kept) != sum(counts.values()) or not set(absent) <= kept:
        raise RuntimeError("The A5 roster cannot retain all frozen absences")
    return kept


def capacity_times(intervals, nominal, windows, span):
    events = defaultdict(lambda: [0, 0])
    events[0]
    events[span]
    busy = 0.
    for start, end, units in intervals:
        if end > start:
            events[start][0] += units
            events[end][0] -= units
            busy += (end-start)*units
    for start, end, lost in windows:
        if end > start:
            events[start][1] -= lost
            events[end][1] += lost
    current, capacity, peak, full = 0, nominal, 0, 0.
    times = sorted(events)
    for start, end in zip(times, times[1:]):
        use, change = events[start]
        current += use
        capacity += change
        peak = max(peak, current)
        if current == capacity and capacity > 0:
            full += end-start
    return {"busy_minutes": busy, "peak_concurrent": peak, "minutes_at_full_available_capacity": full}


def utilization(env, target_days):
    device_segments = defaultdict(list)
    crew_segments = defaultdict(list)
    for record in env.records:
        for segment in work_segments(record):
            start, end = segment["start"], segment["end"]
            crews = Counter("external" if env.workers[w].get("external") else env.workers[w]["team"]
                            for w in segment["workers"])
            for name, size in record["equipment"].items():
                device_segments[name].append((start, end, size))
            for team, size in crews.items():
                crew_segments[team].append((start, end, size))
    for row in env.setup_holds:
        device_segments[row["resource"]].append((row["start"], row["end"], len(row["units"])))
    device_rows, crew_rows = {}, {}
    days = math.ceil(env.t / env.day_minutes)
    for name, cap in env.full_instance["equipment"].items():
        outages = [(item.start, min(item.recovery, env.t), item.units) for item in env.outages if item.resource == name]
        available = cap * env.t - sum(n * max(0, b-a) for a,b,n in outages)
        row = capacity_times(device_segments[name], cap, outages, env.t)
        device_rows[name] = {**row, "count": cap, "available_minutes": available,
                             "utilization": row["busy_minutes"] / available}
    rosters = {team: people for team, people in env.role_workers.items()}
    rosters["external"] = env.external_ids
    for team, people in rosters.items():
        absence = [(start, min(end, env.t), 1) for w in people for start,end in env.workers[w].get("unavailable", [])]
        size = len(people)
        minutes = size * days * env.day_minutes
        row = capacity_times(crew_segments[team], size, absence, env.t)
        effective = minutes - sum(max(0, b-a) for a,b,_ in absence)
        crew_rows[team] = {**row, "count": size, "nominal_person_minutes": minutes, "effective_person_minutes": effective,
                           "utilization": row["busy_minutes"] / minutes,
                           "effective_utilization": row["busy_minutes"] / effective,
                           "work_over_45_day_capacity": row["busy_minutes"] / (size * target_days * env.day_minutes)}
    if not math.isclose(crew_rows["external"]["busy_minutes"], env.external_minutes, abs_tol=1e-7):
        raise RuntimeError("A5 independent external work accounting differs")
    return {"days": days, "crews": crew_rows, "equipment": device_rows}


def derive(job):
    group, original, plan, counts, kept, stage = job
    case = deepcopy(original)
    seed = case["data_seed"]
    instance = case["instance"]
    instance["equipment"] = plan["equipment"].copy()
    instance["workers"] = [worker for worker in instance["workers"] if worker.get("external") or worker["id"] in kept]
    if instance["external_daily_limit"] != plan["external_limit"]:
        raise RuntimeError("A5 external limit differs from the source")
    folder = ROOT / "development" / stage / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        env = finish(a4.environment(case))
    except InfeasibleSchedule as error:
        return {"seed": seed, "group": group, "valid": False, "error": str(error)}
    audit = audit_setup_schedule(env)
    score = score_deliveries(case["orders"], env.receipts, env.t)
    if not audit["valid"] or not score["all_registered_orders_complete"]:
        return {"seed": seed, "group": group, "valid": False, "error": audit["errors"]}
    trace = folder / "witness.jsonl.gz"
    setup_trace = folder / "witness_setup.jsonl.gz"
    if not trace.exists():
        archive_trace(trace, env.records)
    if not setup_trace.exists():
        archive_trace(setup_trace, env.setup_intervals + [{**row, "kind": "setup_hold"} for row in env.setup_holds])
    metrics = utilization(env, plan["window_reference_days"])
    existing = original["neutral_reference"]
    case.update(protocol=plan["id"], a4_reference={"span": existing["resource_audit"]["makespan_productive_minutes"],
                                                  "TWT": existing["delivery"]["weighted_tardiness_minutes"]})
    case["neutral_reference"] = {"resource_audit": audit, "delivery": score, "outages": env.outage_log, "assessed_arm": False,
                                 "nodes": env.node_metrics(case["nodes"]), "schedule_sha256": fingerprint(env.records),
                                 "trace_sha256": digest(trace), "setup_trace_sha256": digest(setup_trace)}
    case["change_manifest"].append({"origin": "A5 capacity calibration", "resources": counts, "equipment": plan["equipment"]})
    case_path = folder / "case.json"
    a4.seal(case_path, case)
    row = {"seed": seed, "group": group, "valid": True, "case": case_path.relative_to(ROOT).as_posix(),
           "case_sha256": digest(case_path), "witness_sha256": digest(trace), "setup_trace_sha256": digest(setup_trace),
           "resource_audit": audit, "utilization": metrics, "labor_bound": utilization_bound(case, counts),
           "TWT": score["weighted_tardiness_minutes"], "late_orders": score["deadline_violation_count"],
           "node_deficit": sum(row["deficit"] for row in case["neutral_reference"]["nodes"]),
           "a4_reference": case["a4_reference"]}
    a4.seal(folder / "receipt.json", row)
    print(f"A5 {seed}: valid, {metrics['days']} shifts, 005={metrics['crews']['005']['utilization']:.1%}", flush=True)
    return row


def edit_workbook(data, plan, kept, result, log):
    model = SourceWorkbook(SOURCE)
    notes = [
        ("A5 人力标定", f"正式工序用工不变。总装 {result['headcounts']['005']} 人，冲压 {result['headcounts']['002']} 人，三电 {result['headcounts']['006']} 人。"),
        ("人数回退", log),
        ("能力下限", "002 的 38 道工序至少 3 人。006 的 13 道工序至少 4 人。两类工序均无外协替代。"),
        ("产线可用池", "04 表采用校准可用台数。设备12异常数清零，仍使用两台。"),
        ("日期与窗口", "01 原日期保留。45 个工作日作为对照，单列是否超出。"),
        ("利用率验收", "前三组 80–90% 目标与当前负荷及用工下限不相容。探针只用于诊断。"),
    ]
    edits = []

    def add(sheet, address, after):
        previous = model.value(sheet, address)
        if previous != after:
            edits.append({"sheet": sheet, "address": address, "before": previous, "after": after})

    for number, row in enumerate(model.rows("04设备表")[1:], 2):
        add("04设备表", f"D{number}", plan["equipment"][row[0]])
        if row[0] == "设备12":
            add("04设备表", f"E{number}", plan["equipment_12_abnormal"])
    removed = set()
    for number, row in enumerate(model.rows("05班组库", max_columns=5)[1:], 2):
        if row[2] and row[2] not in kept:
            removed.add(row[2])
            for col in "ABCDE":
                add("05班组库", f"{col}{number}", None)
    first_row = len(model.rows("08说明")) + 1
    for number, (label, note) in enumerate(notes, first_row):
        add("08说明", f"A{number}", label)
        add("08说明", f"B{number}", note)
    a4.seal(ROOT / "workbook_changes.json", {"edits": edits, "simulation_roster_removed": sorted(removed)})

    if not VARIANT.exists():
        node = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
        previews = ROOT / "workbook_preview"
        previews.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="a5_book_", dir=ROOT) as temp:
            request = Path(temp) / "edits.json"
            output = Path(temp) / "variant.xlsx"
            a4.seal(request, edits)
            subprocess.run([str(node / "bin/node.exe"), str(ROOT / "edit_workbook.mjs"), str(node / "node_modules"),
                            str(SOURCE), str(request), str(output), str(previews)], check=True)
            verify_workbook(output, model, data, plan, edits, kept)
            output.replace(VARIANT)
    verify_workbook(VARIANT, model, data, plan, edits, kept)


def verify_workbook(path, model, data, plan, edits, kept):
    new = SourceWorkbook(path)
    if list(new.cells) != list(model.cells):
        raise RuntimeError("A5 workbook changed sheet order")
    expected = deepcopy(model.cells)
    for row in edits:
        expected[row["sheet"]][row["address"]] = row["after"]
    for sheet in expected:
        desired = {name: value for name,value in expected[sheet].items() if value is not None}
        actual = {name: value for name,value in new.cells[sheet].items() if value is not None}
        if actual != desired or new.formulas[sheet] != model.formulas[sheet]:
            differences = [key for key in actual.keys() | desired.keys() if actual.get(key) != desired.get(key)]
            raise RuntimeError(f"A5 workbook changed unexpected cells in {sheet}: {differences}")
    active = read_a3(path)
    if (active["equipment"] != plan["equipment"] or read_setup_matrix(path) != read_setup_matrix(SOURCE)
            or active["workers"] != [w for w in data["workers"] if w["id"] in kept]
            or any(active[key] != value for key,value in data.items() if key not in ("equipment", "workers", "source"))):
        raise RuntimeError("A5 workbook and calibrated simulator inputs differ")


def probe_worker(job, spec):
    with a4.patch.object(a4, "ROOT", ROOT):
        return a4.run_site(job, spec)


def summarize_sites(rows):
    return {"totals": a4.totals(rows),
            "by_load": {str(load): a4.totals([row for row in rows if row["site"]["load"] == load]) for load in (12, 24)}}


def report(result, rows, calibration):
    t = result["totals"]
    lines = ["# A5 人力绑定标定", "",
             f"**诊断探针 {t['votes']}／{t['states']} 票（2／3），3／3 为 {t['strict_3_of_3_votes']}／{t['states']}。**",
             f"标定验收 {'通过' if result['calibration_accepted'] else '未通过'}，训练资格 {'解锁' if result['training_eligible'] else '保持锁定'}。",
             "冻结 A4 全部订单、交期、节点和事件。工期超过 45 个工作日的情况按原值报告。", "",
             "## 班组与班组工时下界", "",
             "利用率采用 M1 名义整班分母。班组缺勤扣除后的分母、45 天参考分母及满载时间见逐场景回执。", "",
             "| 班组 | 原人数 | 工序内部最低人数 | 标定人效分母人数 | 12 单 | 24 单 380400 | 24 单 380500 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for team, original in sorted(calibration["original_headcounts"].items()):
        util = [f"{c['utilization']['crews'][team]['utilization']:.1%}" for c in calibration["cases"]]
        lines.append(f"| {team} | {original} | {calibration['internals_floor'][team]} | {calibration['headcounts'][team]} | "
                     + " | ".join(util) + " |")
    lines.extend(["", "| 开发种子 | A4 工期（有效分钟） | A5 工期（有效分钟） | 45 天内完成 | 005 内部工时下限 | 最少工作日 | 002／006 利用率上界 | TWT／迟交单 |",
                  "|---:|---:|---:|---|---:|---:|---:|---:|"])
    for c in calibration["cases"]:
        bound = c["labor_bound"]
        span = c["resource_audit"]["makespan_productive_minutes"]
        lines.append(f"| {c['seed']} | {c['a4_reference']['span']:,.1f} | {span:,.1f} | {'是' if span<=21600 else '否'} | "
                     f"{bound['mandatory_internal']['005']:,.0f} | {bound['min_shifts']} | {bound['upper_utilization']['002']:.1%}／"
                     f"{bound['upper_utilization']['006']:.1%} | {c['TWT']:,.2f}／{c['late_orders']} |")
    lines.extend(["", "## 设备利用率", "",
                  "占用包括加工和换型预约，中途停机从可用容量扣除。括号内为达到可用台数上限的有效分钟。", "",
                  "| 设备 | 台数 | 12 单 | 24 单 380400 | 24 单 380500 |", "|---|---:|---:|---:|---:|"])
    for name, cap in read_json(SPEC)["equipment"].items():
        cells = []
        for c in calibration["cases"]:
            n = c["utilization"]["equipment"][name]
            cells.append(f"{n['utilization']:.1%}（{n['minutes_at_full_available_capacity']:,.1f}）")
        lines.append(f"| {name} | {cap} | " + " | ".join(cells) + " |")
    lines.extend(["", "## 探针与 A4 对照", "",
                  "| 负荷 | A5 2／3 | A5 3／3 | high | low | tie0 | 非零平局 | 无效 | 反向站点 | 完工相同 A4 → A5 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for label, row, old in [*( (name, row, result["a4"]["by_load"][name]) for name,row in result["by_load"].items()),
                             ("合计", t, result["a4"]["totals"])]:
        draws = row["draw_classes"]
        same = "—" if row["completion_equal_rate"] is None else f"{row['completion_equal']}/{row['valid_pairs']}（{row['completion_equal_rate']:.1%}）"
        hist = f"{old['completion_equal']}/{old['valid_pairs']}（{old['completion_equal_rate']:.1%}）"
        lines.append(f"| {label} | {row['votes']}/{row['states']} | {row['strict_3_of_3_votes']}/{row['states']} | "
                     f"{draws['high']} | {draws['low']} | {draws['tie0']} | {draws['tie_nonzero']} | {draws['invalid']} | "
                     f"{row['site_classes']['conflict']} | {hist} → {same} |")
    lines.extend(["", "| 站点 | 负荷 | 种子 | 三次分类 | 多数票 | 严格票 | 站点分类 |", "|---:|---:|---:|---|---|---|---|"])
    for row in sorted(rows, key=lambda item: item["site"]["ordinal"]):
        site = row["site"]
        draws = "／".join(d["class"] for d in row["draws"])
        lines.append(f"| {site['ordinal']:02} | {site['load']} | {site['case_seed']} | {draws} | "
                     f"{row['vote'] or '—'} | {row['strict_3_of_3_vote'] or '—'} | {row['site_class']} |")
    lines.extend(["", "A4 与 A5 使用相同生成实例和探针算法。资源调整改变了前缀，所选站点随之改变。设备台数和班组人数同时变更。", ""])
    out = ROOT / "report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return digest(out)


def execute():
    cases = register()
    plan = read_json(SPEC)
    aud = read_a3(SOURCE)
    base_counts, floors, pure = staffing(aud)
    raw = SourceWorkbook(SOURCE)
    original_dates = [(row["id"], (date.fromisoformat(row["due"]) - date.fromisoformat(row["release"])).days + 1)
                      for row in aud["orders"]]
    stages = [("proposed", plan["proposed_internal_headcounts"]), ("rollback", plan["maximum_rollback_headcounts"])]
    absences = sorted({w["id"] for _, case in cases for w in case["instance"]["workers"] if w.get("unavailable")})
    if any(n < floors[team] or n > base_counts[team] for _, counts in stages for team,n in counts.items()):
        raise RuntimeError("A5 roster configuration exceeds the registered limits")
    with ProcessPoolExecutor(max_workers=8) as pool:
        attempts = []
        for stage, counts in stages:
            state("calibration", stage=stage)
            kept = keep_worker_ids(aud["workers"], counts, absences)
            receipts = list(pool.map(derive, ((g,c,plan,counts,kept,stage) for g,c in cases)))
            attempts.append({"stage": stage, "headcounts": counts, "witnesses": receipts})
            if all(row["valid"] for row in receipts):
                break
        else:
            a4.seal(ROOT / "calibration.json", {"attempts": attempts, "accepted": False})
            state("witness_failed")
            return
        low, high = plan["crew_target_top_three"]
        utilization_ok = {}
        for row in receipts:
            ranked = sorted((val["utilization"] for name,val in row["utilization"]["crews"].items() if name != "external"), reverse=True)
            utilization_ok[str(row["seed"])] = all(low <= x <= high for x in ranked[:3]) and max(ranked) <= plan["crew_upper_bound"]
        accepted = all(utilization_ok.values())
        result = {"accepted": accepted, "headcounts": counts, "original_headcounts": base_counts, "internals_floor": floors,
                  "max_pure_crew_request": pure, "retained_absence_workers": absences, "utilization_accepted": utilization_ok,
                  "source_order_windows_days": original_dates, "attempts": attempts, "cases": receipts,
                  "equipment_12_original_abnormal": next(row[4] for row in raw.rows("04设备表")[1:] if row[0]=="设备12")}
        a4.seal(ROOT / "calibration.json", result)
        note = ("见证在可行人数下通过资源审计。未触发回退。006 保持工序用工下限。"
                if stage == "proposed" else "初选见证未通过资源审计，002 回退至 4 人，005 回退至 6 人。")
        edit_workbook(aud, plan, kept, result, note)
        freeze = {"lock_sha256": digest(LOCK), "workbook_sha256": digest(VARIANT),
                  "calibration_sha256": digest(ROOT / "calibration.json"), "cases": {str(r["seed"]):r["case_sha256"] for r in receipts}}
        a4.seal(ROOT / "scenario_freeze.json", freeze)
        state("screening", calibration_accepted=accepted)
        new_cases = []
        for receipt, (group, frozen) in zip(receipts, cases, strict=True):
            path = ROOT / receipt["case"]
            assert digest(path) == freeze["cases"][str(receipt["seed"])]
            case = read_json(path)
            assert all(case[key] == frozen[key] for key in ("orders", "equipment_outages", "nodes", "data_seed"))
            new_cases.append((group,case))
        probe_spec = read_json(A4 / "protocol.json")
        outcomes = list(pool.map(a4.collect, (case for _,case in new_cases)))
        sites = a4.sample(new_cases, outcomes, probe_spec)
        folder = ROOT / "probe"
        folder.mkdir(exist_ok=True)
        a4.seal(folder / "sites.lock.json", {"scenario_freeze_sha256": digest(ROOT / "scenario_freeze.json"), "sites": sites,
                  "qualifying_by_case": {str(case["data_seed"]): len(found) for (_,case),found in zip(new_cases,outcomes,strict=True)}})
        jobs = [pool.submit(probe_worker, job, probe_spec) for (_,case), chosen in zip(new_cases,sites,strict=True)
                for job in a4.snapshots(case, chosen)]
        rows = []
        state("development_probe", calibration_accepted=accepted, states=len(jobs), states_done=0)
        for pending in as_completed(jobs):
            rows.append(pending.result())
            state("development_probe", calibration_accepted=accepted, states=len(jobs), states_done=len(rows))
    totals = summarize_sites(rows)
    old_decision = read_json(A4 / "probe/decision.json")
    probe_pass = totals["totals"]["votes"] >= probe_spec["threshold"]
    eligible = probe_pass and accepted
    result = {**SAFE, "training_locked": not eligible, "training_eligible": eligible,
              "phase": "training_eligible" if eligible else "probe_failed" if not probe_pass else "calibration_failed",
              "calibration_accepted": accepted, "probe_pass": probe_pass, "probe_threshold": probe_spec["threshold"], **totals,
              "a4": {"totals": old_decision["totals"], "by_load": old_decision["by_load"]},
              "lock_sha256": digest(LOCK), "scenario_freeze_sha256": digest(ROOT / "scenario_freeze.json"),
              "sites_sha256": digest(folder / "sites.lock.json"), "workbook_sha256": digest(VARIANT),
              "file_sha256": {path.name: digest(path) for path in sorted(folder.glob("site_*.json"))}}
    if digest(a4.WORKBOOK) != digest(SOURCE):
        raise RuntimeError("Original workbook changed during A5")
    result["report_sha256"] = report(result, rows, read_json(ROOT / "calibration.json"))
    a4.seal(ROOT / "decision.json", result)
    atomic_json(ROOT / "status.json", result)
    print(json.dumps({"phase": result["phase"], "calibration_accepted": accepted, **totals}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if (ROOT / "decision.json").exists():
        print("A5 probe is already sealed.")
    else:
        try:
            execute()
        except Exception as error:
            state("stopped", error=str(error))
            raise
