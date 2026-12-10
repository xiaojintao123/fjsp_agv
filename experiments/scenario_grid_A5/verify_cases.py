# -*- coding: utf-8 -*-
"""校验 A5 三工况及其冻结依赖的 sha256。

对照三份清单：
  * ``A5.lock.json``          —— A4 输入 + A5 配置/脚本
  * ``e2e6/lock.json``        —— B6 批处理冻结的全部依赖
  * ``scenario_freeze.json``  —— 三份工况 ``case.json`` 的哈希

用法（在仓库根目录或任意位置）：``python experiments/scenario_grid_A5/verify_cases.py``
缺失的文件会单独计数（完整本地工作区中应为 0），哈希不符直接判失败。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # fjsp_agv/
A5 = ROOT / "experiments" / "scenario_grid_A5"
CASES = ("380300", "380400", "380500")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(label: str, entries: dict[str, str]) -> int:
    ok = missing = bad = 0
    for rel, expected in sorted(entries.items()):
        path = ROOT / rel
        if not path.exists():
            missing += 1
            print(f"[MISSING ] {rel}")
            continue
        actual = sha256(path)
        if actual == expected.lower():
            ok += 1
        else:
            bad += 1
            print(f"[MISMATCH] {rel}\n           expect {expected}\n           actual {actual}")
    print(f"{label}: ok={ok}  missing={missing}  mismatch={bad}")
    return bad


def main() -> int:
    bad = 0
    for lock in (A5 / "A5.lock.json", A5 / "e2e6" / "lock.json"):
        entries = json.loads(lock.read_text("utf-8"))["sha256"]
        bad += check(lock.relative_to(ROOT).as_posix(), entries)

    freeze = json.loads((A5 / "scenario_freeze.json").read_text("utf-8"))
    entries = {
        f"experiments/scenario_grid_A5/development/proposed/{case}/case.json": digest
        for case, digest in freeze["cases"].items()
        if case in CASES
    }
    bad += check("scenario_freeze.json (case.json)", entries)

    print("\nPASS" if bad == 0 else f"\nFAIL: {bad} 个文件哈希不符")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
