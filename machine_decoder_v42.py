"""Frozen policy inference, trajectory instrumentation and resumable job worker."""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import decoder_audit_v42 as c
import joint_machine_policy_v41 as policy
import train_candidate_v32 as driver
from check_candidate_v32 import equal

torch, np = policy.torch, policy.np


def bank():
    return torch.as_tensor(c.read(c.STAGE / 'noise_bank.json')['z'], dtype=torch.float32)


def probabilities(agent, raw, f, m, decoder, noise):
    if not bool((m > 0).any(-1).all()):
        raise ValueError('No feasible machine candidate')
    if decoder == 'mean' or int((m > 0).sum()) <= 1:
        return torch.distributions.Categorical(logits=policy.logits(agent, raw, f, m)).probs
    assert decoder == 'mc32' and noise.shape == (32, 3)
    weights = raw[:, :3] + noise.to(raw.device)
    fm = f.expand(32, -1, -1)
    mm = m.expand(32, -1)
    prior = policy.base.ORIGINAL_LOGITS('machine', weights, fm, mm, agent.logit_scale)
    # Query and residual are conditional on the one current state, not on w.
    residual = agent.actor.residual(raw[:, 3:], f, m)
    valid = mm > 0
    scores = (prior + residual).masked_fill(~valid, policy.w.tm.MASKNEG)
    lp = torch.log_softmax(scores, -1)
    uniform = -valid.sum(-1, keepdim=True).to(raw.dtype).log()
    mixed = torch.logaddexp(lp + math.log1p(-policy.base.UNIFORM_MIX),
        uniform + math.log(policy.base.UNIFORM_MIX)).masked_fill(~valid, policy.w.tm.MASKNEG)
    return torch.distributions.Categorical(logits=mixed).probs.mean(0, keepdim=True)


def infer(agent, state, feats, mask, critic_state, decoder, noise):
    """The same clean actor+critic path for both decoders; no RNG/environment IO."""
    state_t = torch.as_tensor(np.asarray(state, dtype=np.float32), device=agent.device)[None]
    with torch.no_grad():
        raw, _ = agent.actor(state_t)
        f, m = agent._feats_tensor(feats, mask)
        cs = np.asarray(state if critic_state is None else critic_state, dtype=np.float32)
        if cs.size != agent.critic_state_dim:
            cs = np.zeros(agent.critic_state_dim, dtype=np.float32)
        value = agent.critic(agent._critic_in(torch.as_tensor(cs, device=agent.device)[None]))
        if policy.w.tm.POPART_ENABLED:
            value = value * agent.popart.rms.std + agent.popart.rms.mean
        probs = probabilities(agent, raw, f, m, decoder, noise)
        index = int(probs.argmax(-1).item())
    return (raw[0].cpu().numpy(), index, 0., float(value.item())), probs


def signature(state, feats, mask, critic_state):
    digest = hashlib.sha256()
    for item in (state, feats, mask, critic_state):
        if item is None:
            digest.update(b'none')
        else:
            a = np.asarray(item, dtype=np.float32)
            digest.update(str(a.shape).encode())
            digest.update(a.tobytes())
    return digest.hexdigest()


class Observer:
    def __init__(self, model, agents, arm, decoder, noise):
        self.model, self.agents, self.arm = model, agents, arm
        self.decoder, self.noise = decoder, noise
        self.records = []
        self.ns = []
        self.strata = Counter()
        self.changed = Counter()
        self.nonforced = 0

    def __enter__(self):
        self.previous = self.model.old.base.light_trace
        self.model.old.base.light_trace = self
        return self

    def __exit__(self, *_):
        self.model.old.base.light_trace = self.previous

    def __call__(self, agent, state, feats, deterministic=False, mask=None, critic_state=None):
        assert deterministic, 'This observer is inference only'
        env = self.model.legacy.prior.old.CheckedEnv.last
        record = dict(role=agent.name, clock=float(env.current_time), input_sha256=signature(state, feats, mask, critic_state))
        if agent.name != 'machine':
            result = self.previous(agent, state, feats, deterministic, mask, critic_state)
        else:
            start = time.perf_counter_ns()
            result, actual = infer(agent, state, feats, mask, critic_state, self.decoder, self.noise)
            self.ns.append(time.perf_counter_ns() - start)
            f, m = agent._feats_tensor(feats, mask)
            assert bool(m[0, result[1]] > 0)
            raw = torch.as_tensor(result[0], device=agent.device)[None]
            with torch.no_grad():
                probs = {self.decoder: actual}
                other = 'mc32' if self.decoder == 'mean' else 'mean'
                probs[other] = probabilities(agent, raw, f, m, other, self.noise)
            choices = {mode: int(value.argmax(-1).item()) for mode, value in probs.items()}
            native = (policy.act if self.arm == 'gaussian_joint' else policy.base.CORE_ACT)(agent, state, feats, True, mask, critic_state)
            np.testing.assert_array_equal(native[0], result[0])
            assert native[1] == choices['mean'] and native[2] == 0. and native[3] == result[3]
            for value in probs.values():
                assert bool(torch.isfinite(value).all())
                assert bool((value[m <= 0] == 0).all())
                assert abs(float(value.sum()) - 1) < 2e-6
            nvalid = int((m > 0).sum())
            stratum = f'{nvalid}/{int((m != 0).sum())}'
            disagree = choices['mean'] != choices['mc32']
            self.strata[stratum] += 1
            self.changed[stratum] += int(disagree)
            self.nonforced += int(nvalid > 1)
            env.machine_choices += 1
            env.machine_ties += int(((actual == actual.max()) & (m > 0)).sum() > 1)
            record.update(state=np.asarray(state, dtype=np.float32).tolist(), features=f[0].cpu().tolist(), mask=m[0].cpu().tolist(),
                critic_state=None if critic_state is None else np.asarray(critic_state, dtype=np.float32).tolist(),
                mean_weights=result[0][:3].tolist(), mean_probabilities=probs['mean'][0].cpu().tolist(),
                mc32_probabilities=probs['mc32'][0].cpu().tolist(), mean_choice=choices['mean'], mc32_choice=choices['mc32'],
                stratum=stratum, inference_ns=self.ns[-1])
        record.update(index=int(result[1]), raw=np.asarray(result[0], dtype=np.float32).tolist(), value=float(result[3]))
        self.records.append(record)
        return result

    def metrics(self):
        a = np.asarray(self.ns)
        return dict(inference_timing=dict(calls=len(a), total_ns=int(a.sum()), mean_ms=float(a.mean() / 1e6),
                p50_ms=float(np.percentile(a, 50) / 1e6), p95_ms=float(np.percentile(a, 95) / 1e6)),
            shadow=dict(nonforced=self.nonforced, disagreements=sum(self.changed.values()), strata=dict(self.strata), by_stratum_disagreements=dict(self.changed)))


def prefix_check(mean, mc):
    keys = ('role', 'clock', 'input_sha256', 'index', 'raw', 'value')
    first = None
    for i, (a, b) in enumerate(zip(mean, mc)):
        if all(a[k] == b[k] for k in keys):
            continue
        assert a['role'] == b['role'] == 'machine'
        assert all(a[k] == b[k] for k in ('clock', 'input_sha256', 'raw', 'value'))
        assert a['index'] == a['mean_choice'] and b['index'] == b['mc32_choice']
        first = i
        break
    if first is None:
        assert len(mean) == len(mc)
    return dict(status='passed', shared_role_actions_before_first_difference=first if first is not None else len(mean),
        first_difference_role='machine' if first is not None else None, complete_actions_equal=first is None)


def matched_timing(agent, records, noise):
    eligible = [r for r in records if r['role'] == 'machine' and sum(x > 0 for x in r['mask']) > 1]
    indices = sorted(set(int(i) for i in np.linspace(0, len(eligible) - 1, min(8, len(eligible))))) if eligible else []
    output = []
    for i in indices:
        r = eligible[i]
        values = {m: [] for m in c.DECODERS}
        # Clean identical-input timing excludes all shadow assertions/trace IO.
        for mode in c.DECODERS:
            infer(agent, r['state'], r['features'], r['mask'], r['critic_state'], mode, noise)
        for repeat in range(5):
            order = c.DECODERS if repeat % 2 == 0 else tuple(reversed(c.DECODERS))
            for mode in order:
                start = time.perf_counter_ns()
                out, _ = infer(agent, r['state'], r['features'], r['mask'], r['critic_state'], mode, noise)
                values[mode].append(time.perf_counter_ns() - start)
                assert out[1] == r[mode + '_choice']
        output.append(dict(eligible_state_index=i, stratum=r['stratum'], duration_ns=values))
    return output


def write_trace(path, records):
    temp = path.with_name(path.name + f'.next_{os.getpid()}')
    with gzip.open(temp, 'wt', encoding='utf8') as stream:
        json.dump(records, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    os.replace(temp, path)


def load_trace(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def worker(key, limit_pairs=None):
    plan = c.verify()
    job = next(j for j in plan['jobs'] if j['key'] == key)
    w, agents, cycle, episode, prepare = policy.setup(job['arm'], job['training_seed'])
    dest = c.STAGE / 'results' / key
    dest.mkdir(parents=True, exist_ok=True)
    saved = torch.load(Path(job['checkpoint']) / 'model.pth', map_location='cpu', weights_only=False)
    driver.restore(w, agents, saved)
    prepare()
    w.sa.set_norm_training(False)
    before = copy.deepcopy(driver.capture(w, agents))
    original_rng = driver.rng(w)
    noise = bank()
    validation = next(json.loads(line) for line in (c.old.folder(job['arm'], job['training_seed']) / 'validation.jsonl').read_text(encoding='utf8').splitlines()
        if json.loads(line)['episode'] == job['episode'])
    completed_pairs = 0
    for ci, case in enumerate(plan['cases']):
        for instance in plan['validation_instances']:
            pair = {}
            for decoder in c.DECODERS:
                path = dest / f'c{ci}_i{instance}_{decoder}.json'
                if path.exists():
                    value = c.read(path)
                    assert value['plan_sha256'] == c.sha(c.STAGE / 'plan.json') and value['job'] == job
                    assert c.sha(c.STAGE / value['trace_path']) == value['trace_sha256']
                    pair[decoder] = value
                    continue
                driver.restore_rng(w, original_rng)
                prepare()
                with Observer(w, agents, job['arm'], decoder, noise) as observer:
                    start = time.perf_counter()
                    cpu_start = time.process_time()
                    result = episode(agents, case, instance, training=False, collect=False)
                    cpu_elapsed = time.process_time() - cpu_start
                    elapsed = time.perf_counter() - start
                equal(before, driver.capture(w, agents), torch, np)
                info = result[-1]
                assert info['done'] and abs(result[0] - info['independent_ttc']) < 1e-7
                assert len(observer.ns) == info['machine_choices']
                trace = path.with_suffix('.json.gz')
                write_trace(trace, observer.records)
                value = dict(status='complete', job=job, case_index=ci, case=case, instance=instance, decoder=decoder,
                    ttc=result[0], reward=info['reward_total'], independent_ttc=info['independent_ttc'], decisions=result[1],
                    makespan=info['makespan'], done=True, workload_fingerprint=info['workload_fingerprint'],
                    plan_sha256=c.sha(c.STAGE / 'plan.json'), result_path=path.relative_to(c.STAGE).as_posix(),
                    trace_path=trace.relative_to(c.STAGE).as_posix(), trace_sha256=c.sha(trace),
                    instrumented_wall_seconds=elapsed, instrumented_CPU_seconds=cpu_elapsed,
                    models_optimizers_norms_noise_PopArt_frozen=True, **observer.metrics())
                if decoder == 'mean':
                    old = next(r for r in validation['rows'] if r['case_index'] == ci and r['seed'] == instance)
                    assert abs(value['ttc'] - old['ttc']) < 1e-7 and abs(value['reward'] - old['reward']) < 1e-7
                    assert value['workload_fingerprint'] == old['workload_fingerprint']
                    value['original_validation_exact'] = True
                    value['matched_timing'] = matched_timing(agents['machine'], observer.records, noise)
                else:
                    mean = pair['mean']
                    assert value['workload_fingerprint'] == mean['workload_fingerprint']
                    reference = load_trace(c.STAGE / mean['trace_path'])
                    value['paired_prefix_check'] = prefix_check(reference, observer.records)
                    if value['paired_prefix_check']['complete_actions_equal']:
                        assert abs(mean['ttc'] - value['ttc']) < 1e-7 and abs(mean['reward'] - value['reward']) < 1e-7
                equal(before, driver.capture(w, agents), torch, np)
                c.atomic(path, value)
                pair[decoder] = value
                c.atomic(dest / 'progress.json', dict(status='running', completed=len(c.rows(job)), total=24,
                    job=key, case_index=ci, instance=instance, decoder=decoder, ttc=result[0]))
                print(f'{key} case{ci} instance{instance} {decoder} TTC={result[0]:.3f} wall={elapsed:.2f}s', flush=True)
            completed_pairs += 1
            if limit_pairs and completed_pairs >= limit_pairs:
                return
    driver.restore_rng(w, original_rng)
    equal(before, driver.capture(w, agents), torch, np)
    c.verify()
    c.atomic(dest / 'progress.json', dict(status='complete', completed=24, total=24, job=key, training_episodes=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--limit-pairs', type=int)
    args = parser.parse_args()
    worker(args.job, args.limit_pairs)
