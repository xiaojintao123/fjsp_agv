# -*- coding: utf-8 -*-
import glob
import json
import os
import re

PAPER = {
    "SCORE_AGG": "minmax",
    "SIGMOID_SCOPE": "task_only",
    "TASK_CANDIDATES_READY_ONLY": "False",
    "REQUIRE_READY_TASK": "False",
    "TASK_RELEASE_MOMENT": "transport_done",
}


def grab(t, pat):
    m = re.search(pat, t)
    return m.group(1).strip() if m else "?"


def sp_val(t, name):
    m = re.search(re.escape(name) + r"\s+TTC=\s*(\d+)\s+SP=\s*([+\-][\d.]+)%", t)
    return (m.group(2), m.group(1)) if m else ("-", "-")


print("=== A. logs_sweep 各日志的口径 + Table III 结果 ===")
print("{0:<8} {1:<12} {2:<10} {3:<7} {4:<15} {5:<9} {6:<9} {7:<9} {8:<9} {9}".format(
    "log", "SCORE_AGG", "SIGMOID", "ready", "RELEASE", "X_TTC", "TS", "MS", "AS", "paper口径"))
for p in sorted(glob.glob("logs_sweep/*.log")):
    try:
        t = open(p, encoding="gbk", errors="replace").read()
    except Exception:
        continue
    if "Table III" not in t:
        continue
    agg = grab(t, r"SCORE_AGG\s*=\s*(\S+)")
    sig = grab(t, r"SIGMOID_SCOPE\s*=\s*(\S+)")
    ro = grab(t, r"TASK_CANDIDATES_READY_ONLY\s*=\s*(\S+)")
    rm = grab(t, r"TASK_RELEASE_MOMENT\s*=\s*(\S+)")
    xt = grab(t, r"X TTC\s*=\s*(\S+)")
    ts = sp_val(t, "TS")[0]
    ms = sp_val(t, "MS")[0]
    asv = sp_val(t, "AS")[0]
    hit = all(grab(t, k + r"\s*=\s*(\S+)") == v for k, v in PAPER.items())
    print("{0:<8} {1:<12} {2:<10} {3:<7} {4:<15} {5:<9} {6:<9} {7:<9} {8:<9} {9}".format(
        os.path.basename(p)[:-4], agg, sig, ro, rm, xt, ts, ms, asv, "YES" if hit else "no"))

print()
print("=== B. models_* 目录落盘的 caliber.json ===")
seen = set()
for p in sorted(glob.glob("models_*/caliber.json")):
    d = os.path.dirname(p)
    try:
        c = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print(d, "读取失败", e)
        continue
    key = (c.get("SCORE_AGG"), c.get("SIGMOID_SCOPE"), c.get("TASK_CANDIDATES_READY_ONLY"))
    hit = all(str(c.get(k)) == v for k, v in PAPER.items() if k != "TASK_RELEASE_MOMENT")
    flag = "PAPER" if hit else ""
    if key in seen and not flag:
        continue
    seen.add(key)
    print("{0:<52} agg={1:<11} sigmoid={2:<10} ready_only={3:<6} {4}".format(
        d, c.get("SCORE_AGG"), c.get("SIGMOID_SCOPE"),
        c.get("TASK_CANDIDATES_READY_ONLY"), flag))
