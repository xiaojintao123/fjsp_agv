"""Isolated contracts for the explicitly improved (not exact-replica) method."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/candidate_improvement_20261118'
RESEARCH = STAGE / 'research'
ARMS = ('original', 'direct_pdr', 'attention', 'Lei')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(100):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(.03)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def folder(arm, seed, phase='training'):
    return STAGE / phase / arm / f'seed_{seed}'


def verify():
    plan = read(STAGE / 'plan.json')
    assert sha(STAGE / 'plan.json') == read(STAGE / 'plan_lock.json')['sha256']
    for name, digest in plan['source_sha256'].items():
        assert sha(ROOT / name) == digest == sha(STAGE / 'source' / name), name
    import eatp_full_common_v25 as old
    old.verify()
    return plan


def refs(records, start=200, end=300):
    eligible = [r for r in records if start <= r['episode'] <= end]
    return dict(selected=min(eligible, key=lambda r: (r['mean_ttc'], r['episode'])) if eligible else None,
                final=next((r for r in records if r['episode'] == end), None))
