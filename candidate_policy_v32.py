"""Rule-prior MAPPO with direct masked candidates and optional attention residual.

Independent implementation inspired by DAN/L2D candidate scoring and HGS staged
selection. This is not DAN, HGS, Lei, or a claim of exact Li2025 reproduction.
Only currently observed original candidate attributes are supplied. No oracle,
future event stream, reference action, or held-out outcome enters the actor.
"""
import math
import train_eatp_full_main_v25 as w

tm, sa, torch, np, config = w.tm, w.sa, w.torch, w.np, w.config
nn = torch.nn
BASE_AGENT = tm.PPOAgent
ORIGINAL_LOGITS = tm.candidate_logits
ORIGINAL_SELECT = tm.select_candidate_indices
CORE_ACT = w.legacy.prior.old.ORIGINAL_ACT
MODE = 'original'
AGENTS = {}
UNIFORM_MIX = .05


class AttentionActor(nn.Module):
    def __init__(self, rule, state_dim, feature_dim):
        super().__init__()
        self.rule = rule
        self.state_query = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 32))
        self.embed = nn.Sequential(nn.Linear(feature_dim, 32), nn.Tanh(), nn.Linear(32, 32))
        self.score = nn.Sequential(nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.score[-1].weight, gain=.01)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, state):
        rule, _ = self.rule(state)
        raw = torch.cat((rule, self.state_query(state)), -1)
        return raw, torch.ones_like(raw)

    def residual(self, query, feats, mask):
        # Linear-cost set attention. Padding/broken resources do not contribute
        # to context; original priority normalization still uses its own scope.
        embedded = self.embed(feats)
        energy = (embedded * query.unsqueeze(1)).sum(-1) / math.sqrt(32)
        alpha = torch.softmax(energy.masked_fill(mask <= 0, tm.MASKNEG), -1)
        context = (alpha.unsqueeze(-1) * embedded).sum(1, keepdim=True)
        joined = torch.cat((embedded, context.expand_as(embedded),
                            query.unsqueeze(1).expand_as(embedded)), -1)
        return self.score(joined).squeeze(-1)


def logits(role, raw, feats, mask, scale):
    k = sa.CAND_PDR_K[role]
    prior = ORIGINAL_LOGITS(role, raw[:, :k], feats, mask, scale)
    if MODE == 'original':
        return prior
    scores = prior
    if MODE == 'attention':
        scores = scores + AGENTS[role].actor.residual(raw[:, k:], feats, mask)
    # This mixture is part of the actual categorical policy, including PPO
    # log probabilities and entropy, rather than unrecorded epsilon actions.
    valid = mask > 0
    if not bool(valid.any(-1).all()):
        raise ValueError('No feasible candidate')
    log_policy = torch.log_softmax(scores.masked_fill(~valid, tm.MASKNEG), -1)
    log_uniform = -valid.sum(-1, keepdim=True).to(scores.dtype).log()
    mixed = torch.logaddexp(log_policy + math.log1p(-UNIFORM_MIX),
                           log_uniform + math.log(UNIFORM_MIX))
    return mixed.masked_fill(~valid, tm.MASKNEG)


def select(role, raw, feats, mask, scale=1.):
    if MODE == 'original':
        return ORIGINAL_SELECT(role, raw, feats, mask, scale)
    return logits(role, raw, feats, mask, scale).argmax(-1)


def candidate_trace(self, state, feats, deterministic=False, mask=None, critic_state=None):
    out = CORE_ACT(self, state, feats, deterministic, mask, critic_state)
    if self.name == 'machine':
        f, m = self._feats_tensor(feats, mask)
        assert bool(m[0, out[1]] > 0)
        with torch.no_grad():
            scores = logits(self.name, torch.as_tensor(out[0])[None], f, m, self.logit_scale)
        if deterministic:
            assert out[1] == int(scores.argmax(-1).item())
        env = w.legacy.prior.old.CheckedEnv.last
        env.machine_choices += 1
        env.machine_ties += int(((scores == scores.max()) & (m > 0)).sum() > 1)
        # A sampled categorical choice is not a paper tie-break change.
    return out


class CandidateAgent(BASE_AGENT):
    def __init__(self, state_dim, action_dim, device='cpu', name='task'):
        super().__init__(state_dim, action_dim, device, name)
        self.action_dist = 'categorical'
        self.logit_scale = 1.
        if MODE == 'attention':
            self.actor = AttentionActor(self.actor, state_dim, sa.CAND_FEAT_DIM[name]).to(device)
            self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=tm.LR_ACTOR,
                                             eps=config.MACHINE_ADAM_EPS if name == 'machine' else 1e-8)
        AGENTS[name] = self


def install(mode):
    global MODE
    assert mode in ('original', 'direct_pdr', 'attention')
    MODE = mode
    w.prepare('pickup_prefix')
    if mode != 'original':
        tm.PPOAgent = CandidateAgent
        tm.candidate_logits = logits
        tm.select_candidate_indices = select
        # Keep the existing EATP/channel wrapper; replace only its Gaussian
        # machine-priority assertion, which is inapplicable to direct sampling.
        w.old.base.light_trace = candidate_trace
    return w
