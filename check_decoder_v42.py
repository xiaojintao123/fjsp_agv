"""Synthetic checks for marginal probabilities and unchanged native inference."""
import copy

import decoder_audit_v42 as c
import machine_decoder_v42 as d
import joint_machine_policy_v41 as p
from check_candidate_v32 import equal


def run():
    plan = c.verify()
    torch, np = p.torch, p.np
    noise = d.bank()
    assert tuple(noise.shape) == (32, 3) and torch.equal(noise[:16], -noise[16:])
    max_error = 0.
    count = 0
    for arm in plan['arms']:
        w, agents, _, _, _ = p.setup(arm, 410)
        agent = agents['machine']
        gen = np.random.default_rng(143043)
        rng = d.driver.rng(w)
        before = copy.deepcopy(d.driver.capture(w, agents))
        for mask in ([1., 1., 1.], [1., 1., 0.], [1., -1., 1.], [1., 0., 0.], [-1., 1., -1.]):
            for _ in range(4):
                state = gen.standard_normal(agent.state_dim).astype(np.float32) if hasattr(agent, 'state_dim') else gen.standard_normal(w.sa.get_state_dims()['machine']).astype(np.float32)
                features = gen.random((3, 4), dtype=np.float32)
                critic = gen.standard_normal(agent.critic_state_dim).astype(np.float32)
                mean_result, mean = d.infer(agent, state, features, mask, critic, 'mean', noise)
                native = (p.act if arm == 'gaussian_joint' else p.base.CORE_ACT)(agent, state, features, True, mask, critic)
                equal(mean_result, native, torch, np)
                mc_result, mc = d.infer(agent, state, features, mask, critic, 'mc32', noise)
                f, m = agent._feats_tensor(features, mask)
                with torch.no_grad():
                    raw = agent.actor(torch.as_tensor(state)[None])[0]
                    serial = []
                    for point in noise:
                        used = torch.cat((raw[:, :3] + point, raw[:, 3:]), -1)
                        serial.append(torch.distributions.Categorical(logits=p.logits(agent, used, f, m)).probs)
                    serial = torch.stack(serial).mean(0)
                error = float((serial - mc).abs().max())
                max_error = max(max_error, error)
                torch.testing.assert_close(mc, serial, rtol=0, atol=2e-6)
                assert bool((mc[m <= 0] == 0).all()) and abs(float(mc.sum()) - 1) < 2e-6
                assert bool((mc[m > 0] >= .05 / int((m > 0).sum()) - 1e-6).all())
                if int((m > 0).sum()) == 1:
                    assert float(mc.max()) == 1. and mean_result[1] == mc_result[1]
                again, again_prob = d.infer(agent, state, features, mask, critic, 'mc32', noise)
                equal(mc_result, again, torch, np)
                assert torch.equal(mc, again_prob)
                with torch.no_grad():
                    zeros = d.probabilities(agent, raw, f, m, 'mc32', torch.zeros_like(noise))
                    torch.testing.assert_close(zeros, mean, rtol=0, atol=2e-6)
                    perm = torch.tensor([2, 0, 1])
                    shifted = d.probabilities(agent, raw, f[:, perm], m[:, perm], 'mc32', noise)
                    torch.testing.assert_close(shifted, mc[:, perm], rtol=0, atol=2e-6)
                    padded = torch.cat((f, torch.zeros(1, 2, 4)), 1)
                    pmask = torch.cat((m, torch.zeros(1, 2)), 1)
                    pp = d.probabilities(agent, raw, padded, pmask, 'mc32', noise)
                    torch.testing.assert_close(pp[:, :3], mc, rtol=0, atol=2e-6)
                count += 1
        equal(rng, d.driver.rng(w), torch, np)
        equal(before, d.driver.capture(w, agents), torch, np)
    c.atomic(c.STAGE / 'preflight/policy_checks.json', dict(status='passed', synthetic_states=count,
        native_mean_actor_value_action_exact=True, vectorized_mc32_vs_serial_max_error=max_error,
        average_probabilities_not_logits=True, masked_zero_uniform_floor_single_delta=True,
        candidate_permutation_and_zero_padding=True, deterministic_repeat=True,
        antithetic_bank_locked=True, all_global_RNG_unchanged=True,
        all_networks_optimizers_RMS_noise_PopArt_unchanged=True, training_episodes=0, optimizer_steps=0,
        plan_sha256=c.sha(c.STAGE / 'plan.json')))
    print('decoder policy checks passed', count, max_error, flush=True)


if __name__ == '__main__':
    run()
