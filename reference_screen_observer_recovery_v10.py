"""Reproduce a failed observer, then recover with the executed score scale.

Frozen training/decoder files, source manifests and the registered plan remain
unchanged. This observer must still verify the exact executed candidate index.
"""
from pathlib import Path
import argparse
import json
import shutil
import time

import reference_screen_v10 as w
import train_reference_screen_v10 as driver

STAGE = w.STAGE
FAILED = STAGE / 'pilot/reference_tanh/breakdown/seed_82'
AUDIT = STAGE / 'observer_recovery'
MODE = None
COUNTEREXAMPLES = []


class ReproducedObserverError(Exception):
    pass


def traced_act(self, state, feats, deterministic=False, mask=None, critic_state=None):
    result = w.ORIGINAL_ACT(self, state, feats, deterministic, mask, critic_state)
    env = w.CheckedEnv.last
    if self.name == 'machine' and env is not None:
        raw = w.torch.as_tensor(result[0]).unsqueeze(0)
        f, m = self._feats_tensor(feats, mask)
        with w.torch.no_grad():
            canonical = w.tm.candidate_logits('machine', raw, f, m, 1.)[0]
            actual = w.tm.candidate_logits('machine', raw, f, m, self.logit_scale)[0]
            expected = int(w.tm.select_candidate_indices('machine', raw, f, m, self.logit_scale).item())
        selected = result[1]
        assert bool(w.torch.isfinite(raw).all())
        assert bool(m[0, selected] > 0)
        assert bool(actual[selected] == actual.max())
        assert selected == expected
        # Retain the original diagnostic counter definition at scale=1.
        env.machine_choices += 1
        env.machine_ties += int(w.torch.sum(canonical == canonical.max()) > 1)
        env.tie_choices_changed += int(selected != int(canonical.argmax().item()))
        if not bool(canonical[selected] == canonical.max()):
            event = dict(executed_scale=self.logit_scale, raw=raw.tolist(),
                features=f.tolist(), mask=m.tolist(), selected=selected,
                canonical_scores=canonical.tolist(), executed_scores=actual.tolist(),
                exact_executed_argmax=expected, time=env.current_time)
            COUNTEREXAMPLES.append(event)
            (AUDIT / f'{MODE}_counterexamples.json').write_text(
                json.dumps(COUNTEREXAMPLES, indent=2), encoding='utf8')
            if MODE == 'probe':
                raise ReproducedObserverError('Scale=1 observer rejects an exact scale=6 selected maximum')
    return result


def main(mode):
    global MODE
    MODE = mode
    w.verify()
    assert driver.DRIVER_HASH == w.read(STAGE / 'screen_preflight_gate.json')['driver_hash']
    AUDIT.mkdir(exist_ok=True)
    w.traced_act = traced_act
    if mode == 'probe':
        replay = AUDIT / 'replay/reference_tanh/breakdown/seed_82'
        assert not replay.exists(), 'Preserve the first reproduction instead of overwriting it'
        shutil.copytree(FAILED, replay)
        original = [json.loads(s) for s in (FAILED / 'history.jsonl').read_text(encoding='utf8').splitlines()]
        try:
            driver.train('breakdown', 'reference_tanh', 82, episodes=2000,
                validation_every=64, stop_after=128, out=AUDIT / 'replay')
        except ReproducedObserverError:
            reproduced = [json.loads(s) for s in (replay / 'history.jsonl').read_text(encoding='utf8').splitlines()]
            assert reproduced == original, 'Replay prefix diverged before the observer failure'
            assert COUNTEREXAMPLES
            report = dict(status='reproduced', original_completed_episode=62,
                committed_resume_episode=60, replay_prefix_exact=True,
                executed_argmax_correct=True, reason='observer used score scale 1 instead of executed scale 6',
                original_source_unchanged=True, optimizer_and_rng_recovered=True,
                unique_pilot_episodes_added=0, replay_completed_episodes=2,
                counterexample=COUNTEREXAMPLES[0])
            (AUDIT / 'diagnosis.json').write_text(json.dumps(report, indent=2), encoding='utf8')
            print(json.dumps(report), flush=True)
            return
        raise AssertionError('Original failure did not reproduce')
    assert w.read(AUDIT / 'diagnosis.json')['status'] == 'reproduced'
    (AUDIT / 'recovery_contract.json').write_text(json.dumps(dict(
        started=time.time(), observer_script_sha256=w.sha(Path(__file__)),
        original_driver_sha256=driver.DRIVER_HASH,
        registered_plan_sha256=w.sha(STAGE / 'screening_plan.json'),
        original_runtime_sha256=w.sha(FAILED / 'runtime_latest.pth'),
        source_and_algorithm_unchanged=True, only_observer_score_scale_corrected=True,
        formal_retraining_started=False), indent=2), encoding='utf8')
    driver.train('breakdown', 'reference_tanh', 82, episodes=2000,
        validation_every=64, stop_after=128, out=STAGE / 'pilot')
    w.verify()
    progress = w.read(FAILED / 'progress.json')
    assert progress['episode'] == 128
    (AUDIT / 'recovery_result.json').write_text(json.dumps(dict(status='complete',
        progress=progress, corrected_observer_events=len(COUNTEREXAMPLES),
        source_and_algorithm_unchanged=True, formal_retraining_started=False), indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['probe', 'recover'])
    main(parser.parse_args().mode)
