import copy
import pytest
import torch
from torch import nn

from x_mlps_pytorch import MLP
from x_jepa import Agent, WorldModelAnchor, encode_wm_pair
from x_jepa.x_jepa import Transformer

def make_agent(
    *,
    dim = 16,
    state_dim = 4,
    action_dim = 2,
    continuous = True,
    multimodal = False,
    mlp_transition = False,
    probabilistic = False,
    use_anchor = True,
    anchor_loss_weight = 2.,
    anchor_every = 1,
    anchor_kwargs = None
):
    if multimodal:
        state_encoder = [nn.Linear(state_dim, dim), nn.Linear(3, dim)]
    else:
        state_encoder = nn.Sequential(MLP(state_dim, 32, dim), nn.RMSNorm(dim))

    action_encoder = nn.Linear(action_dim, dim) if continuous else nn.Embedding(action_dim, dim)
    action_decoder = None if continuous else nn.Linear(8, action_dim)
    transition = MLP(dim + (action_dim if continuous else 8), 32, dim * (2 if probabilistic else 1)) if mlp_transition else None

    return Agent(
        state_encoder = state_encoder,
        action_encoder = action_encoder,
        action_decoder = action_decoder,
        model = Transformer(dim = dim, depth = 1, causal = True),
        state_transition = transition,
        probabilistic_state_transition = probabilistic,
        probabilistic_plan_state_transition = probabilistic,
        dim_action = action_dim,
        dim_action_latent = 8,
        continuous_actions = continuous,
        transition_action_space = 'raw' if continuous else 'local',
        reg_next_state_weight = 0.05,
        reg_loss_kwargs = dict(num_slices = 32),
        transition_horizon = 4,
        transition_lookahead = 2,
        use_usf = True,
        usf_loss_weight = 0.5,
        use_anchor = use_anchor,
        anchor_loss_weight = anchor_loss_weight,
        anchor_every = anchor_every,
        anchor_kwargs = anchor_kwargs
    )

def test_agent_anchor_disabled_by_default():
    torch.manual_seed(0)
    agent = make_agent(use_anchor = False)
    assert agent.anchor is None

    s = torch.randn(4, 6, 4)
    a = torch.randn(4, 5, 2).tanh()
    loss, bd = agent(s, a, behavior_clone = False)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert bd.anchor.item() == 0.

    with pytest.raises(AssertionError, match = 'use_anchor'):
        agent.update_anchors(s, a)

def test_agent_anchor_reset_accrete_and_gradients():
    torch.manual_seed(0)
    agent = make_agent(
        dim = 16,
        use_anchor = True,
        anchor_loss_weight = 2.,
        anchor_every = 4,
        anchor_kwargs = dict(anchor_every = 1, batch_size = 8, max_anchors = 20, anchor_seq_len = 4)
    )
    assert agent.anchor.anchor_every == 1

    s = torch.randn(32, 6, 4)
    a = torch.randn(32, 5, 2).tanh()

    # before anchors are populated, anchor loss is exactly zero

    _, bd0 = agent(s[:4], a[:4], behavior_clone = False)
    assert bd0.anchor.item() == 0.

    # reset with sync_ema -> initial anchor loss is ~0 (zero optimizer shock)

    added = agent.update_anchors(s, a, num = 12, reset = True, sync_ema = True)
    assert added == 12
    assert agent.anchor.num_anchors == 12
    assert agent.anchor.num_anchor_points == 48
    assert agent.anchor.anchor_rank > 1.

    with torch.no_grad():
        agent.eval()
        assert agent.anchor.loss(agent).item() < 1e-6

    first_anchor_z = agent.anchor._latents.clone()

    # accretive growth preserves existing anchors bit-identically and respects max_anchors

    added2 = agent.update_anchors(torch.randn(32, 6, 4), torch.randn(32, 5, 2).tanh(), num = 16, reset = False)
    assert added2 == 8
    assert agent.anchor.num_anchors == 20
    assert torch.equal(agent.anchor._latents[:12], first_anchor_z)

    # perturb weights slightly and verify anchor loss > 0 with gradients across full stack

    with torch.no_grad():
        for p in agent.state_encoder.parameters():
            p.add_(0.05 * torch.randn_like(p))
        for p in agent.to_state_latent.parameters():
            p.add_(0.05 * torch.randn_like(p))

    agent.train()
    agent.zero_grad()
    anc_loss = agent.anchor.loss(agent)
    assert anc_loss.item() > 0.
    anc_loss.backward()

    for mod in (agent.state_encoder, agent.state_linear_rnn, agent.world_model.model, agent.to_state_latent):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())

    # full Agent.forward includes weighted anchor loss cleanly

    agent.zero_grad()
    total, bd = agent(s[:4], a[:4], behavior_clone = False)
    assert bd.anchor.item() > 0. and torch.isfinite(total)
    total.backward()

def test_anchor_lazy_cadence_single_step_and_fast_path():
    torch.manual_seed(1)
    agent = make_agent(
        dim = 16,
        use_anchor = True,
        anchor_every = 4,
        anchor_kwargs = dict(batch_size = 8, max_anchors = 32, anchor_seq_len = 1)
    )

    # vector (n, d) auto-expands to (n, 1, d)

    obs = torch.randn(32, 4)
    added = agent.update_anchors(obs, num = 24, reset = True, sync_ema = True)
    assert added == 24
    assert agent.anchor._actions is None

    with torch.no_grad():
        for p in agent.state_encoder.parameters():
            p.add_(0.1 * torch.randn_like(p))

    agent.train()
    losses = [agent.anchor.loss(agent).item() for _ in range(8)]
    assert losses[0] > 0. and losses[4] > 0.
    assert all(losses[i] == 0. for i in (1, 2, 3, 5, 6, 7))

    # encoded-only fast path (latent_weight = 0) only touches state_encoder

    enc_only = WorldModelAnchor(encoded_weight = 1., latent_weight = 0., anchor_every = 1)
    enc_only.update_anchors(agent, obs, num = 24, reset = True)

    with torch.no_grad():
        for p in agent.state_encoder.parameters():
            p.add_(0.1 * torch.randn_like(p))

    agent.zero_grad()
    loss_e = enc_only.loss(agent)
    assert loss_e.item() > 0.
    loss_e.backward()

    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in agent.state_encoder.parameters())
    assert all(p.grad is None for p in agent.to_state_latent.parameters())

@pytest.mark.parametrize('probabilistic', (False, True))
def test_anchor_multimodal_discrete_and_mlp_transition(probabilistic):
    torch.manual_seed(2)
    agent = make_agent(
        dim = 16,
        continuous = False,
        action_dim = 4,
        multimodal = True,
        mlp_transition = True,
        probabilistic = probabilistic,
        use_anchor = True,
        anchor_every = 1,
        anchor_kwargs = dict(batch_size = 8, max_anchors = 32, anchor_seq_len = 4, selection = 'random')
    )

    states = [torch.randn(24, 6, 4), torch.randn(24, 6, 3)]
    actions = torch.randint(0, 4, (24, 5))

    added = agent.update_anchors(states, actions, num = 12, reset = True, sync_ema = True)
    assert added == 12

    added2 = agent.update_anchors(
        [torch.randn(24, 6, 4), torch.randn(24, 6, 3)],
        torch.randint(0, 4, (24, 5)),
        num = 6,
        reset = False
    )
    assert added2 == 6
    assert agent.anchor.num_anchors == 18

    loss, _ = agent([states[0][:4], states[1][:4]], actions[:4], behavior_clone = False)
    assert torch.isfinite(loss)
    loss.backward()

def test_anchor_reduces_latent_drift_under_shift():
    torch.manual_seed(42)
    base = make_agent(dim = 16, use_anchor = False)
    s_old = torch.randn(40, 8, 4)
    a_old = torch.randn(40, 7, 2).tanh()
    s_new = torch.randn(40, 8, 4) + 2.5
    a_new = torch.randn(40, 7, 2).tanh()

    opt = torch.optim.Adam(base.parameters(), lr = 3e-3)
    for _ in range(15):
        loss, _ = base(s_old[:16], a_old[:16], behavior_clone = False)
        opt.zero_grad()
        loss.backward()
        opt.step()
        base.update()

    base.sync_ema_()

    with torch.no_grad():
        base.eval()
        _, z_ref = encode_wm_pair(base, s_old[:12], a_old[:12], use_ema = True)

    sd = copy.deepcopy(base.state_dict())
    drifts = {}

    for use_anchor in (False, True):
        torch.manual_seed(7)
        wm = make_agent(
            dim = 16,
            use_anchor = use_anchor,
            anchor_loss_weight = 4.,
            anchor_every = 2,
            anchor_kwargs = dict(batch_size = 12, max_anchors = 64, anchor_seq_len = 4)
        )
        wm.load_state_dict(copy.deepcopy(sd))

        if use_anchor:
            wm.update_anchors(s_old, a_old, num = 24, reset = True)

        opt2 = torch.optim.Adam(wm.parameters(), lr = 3e-3)
        wm.train()

        for _ in range(25):
            loss, _ = wm(s_new[:16], a_new[:16], behavior_clone = False)
            opt2.zero_grad()
            loss.backward()
            opt2.step()
            wm.update()

        with torch.no_grad():
            wm.eval()
            _, z_cur = encode_wm_pair(wm, s_old[:12], a_old[:12], use_ema = True)

        drifts[use_anchor] = float((z_cur - z_ref).norm() / z_ref.norm().clamp_min(1e-6))

    assert drifts[True] < drifts[False] * 0.5, f'expected anchored drift ({drifts[True]:.3f}) << unanchored ({drifts[False]:.3f})'
