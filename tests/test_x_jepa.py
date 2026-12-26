from copy import deepcopy
import pytest
param = pytest.mark.parametrize

import torch
from torch import nn, tensor, cat
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.testing import assert_close

from einops import reduce, rearrange
from einops.layers.torch import Rearrange
from torch_einops_utils.shape import size, is_shape

from x_mlps_pytorch import MLP

from x_jepa.x_jepa import Agent, WorldModel, Transformer, Actor, exists, AgentRolloutWrapper, TTTMetaLearningLoss, PrefixStateTransition, compressed_lane_bounds
from x_jepa.log_depth_recurrent import LogDepthRecurrentModel
from x_jepa.min_gru import minGRUBlocks
from x_jepa.regularizers import SigReg, VISReg, LeVJEPA, WeightStandardizedLinear, sigreg_loss, visreg_loss, uniform_wasserstein_loss
from x_jepa.goals import GoalGenerator
from x_jepa.flow_matching import FlowMatching
from x_jepa.latent_action_model import LatentActionModel
from x_jepa.utils import store_experience_in_replay_buffer, Experience, exists
from x_jepa.rl import ppo_loss, tpo_loss, coerce_experience

@param('plan_type', ('no_goal', 'goal', 'custom_goal'))
@param('transition_action_space', ('raw', 'local', 'global'))
@param('use_reg', (False, True))
@param('reg_type', ('sigreg', 'visreg'))
@param('probabilistic', (False, True))
@param('align_pre_state_action_repr', (False, True))
def test_world_model(
    plan_type,
    transition_action_space,
    use_reg,
    reg_type,
    probabilistic,
    align_pre_state_action_repr
):
    model = Transformer(
        dim = 32,
        depth = 1,
        causal = True
    )

    transition_action_is_raw = transition_action_space == 'raw'

    reg = SigReg() if reg_type == 'sigreg' else VISReg()

    world_model = Agent(
        state_encoder = nn.Linear(16, 32),
        action_encoder = nn.Linear(4, 32),
        action_decoder = nn.Linear(8, 4) if not transition_action_is_raw else None,
        transition_action_space = transition_action_space,
        dim_action = 4,
        dim_action_latent = 8,
        model = model,
        reg = reg,
        reg_next_state_weight = float(use_reg),
        reg_next_encoded_weight = float(use_reg),
        action_latent_wasserstein_loss_weight = float(use_reg and not transition_action_is_raw),
        probabilistic_state_transition = probabilistic,
        probabilistic_plan_state_transition = probabilistic,
        state_latent_clamp_value = 10.,
        align_pre_state_action_repr_loss_weight = 1. if align_pre_state_action_repr else 0.,
        align_pre_state_action_repr_sigreg_weight = 1. if align_pre_state_action_repr else 0.
    )

    states = torch.randn(2, 4, 16)
    actions = torch.randn(2, 3, 4).tanh()
    returns = torch.randn(2, 4)

    loss, loss_breakdown = world_model(states, actions, returns = returns)

    assert loss.ndim == 0
    loss.backward()

    # optimizer code

    world_model.update() # maybe update ema

    # planning

    if plan_type == 'goal':
        goal_state = torch.randn(2, 16)
        plan_kwargs = dict(goal_state = goal_state)

    elif plan_type == 'custom_goal':
        goal_state = torch.randn(2, 16)

        def custom_fitness_fn(pred_values, pred_next_encoded_states, encoded_goal):
            dist = torch.nn.functional.mse_loss(pred_next_encoded_states, encoded_goal.expand_as(pred_next_encoded_states), reduction = 'none')
            dist = reduce(dist, 'b p h d -> b p', 'sum')
            values = reduce(pred_values, 'b p h -> b p', 'sum')
            return values - dist

        plan_kwargs = dict(goal_state = goal_state, fitness_fn = custom_fitness_fn)

    else:
        fitness_fn = lambda pred_state_latents: reduce(pred_state_latents, 'b p ... -> b p', 'sum')
        plan_kwargs = dict(fitness_fn = fitness_fn)

    planned_actions = world_model.plan(states[:, :2], actions[:, :1], horizon = 2, **plan_kwargs)

    assert planned_actions.shape == (2, 2, 4)

def test_world_model_train_without_rewards_or_dones():
    """training must work without rewards/dones - the reward and continuation heads are optional,
    and their losses must be exactly zero when no targets are provided"""

    model = Transformer(dim = 32, depth = 1, causal = True)

    wm = Agent(
        state_encoder = nn.Linear(16, 32),
        action_encoder = nn.Linear(4, 32),
        action_decoder = nn.Linear(8, 4),
        transition_action_space = 'local',
        dim_action = 4,
        dim_action_latent = 8,
        model = model
    )

    states = torch.randn(2, 5, 16)
    actions = torch.randn(2, 4, 4).tanh()

    loss, lb = wm(states, actions)

    assert loss.ndim == 0
    assert lb.reward_pred == 0., 'reward head loss must be zero when no rewards are passed'
    assert lb.discount_pred == 0., 'continuation head loss must be zero when no dones are passed'

    loss.backward()
    wm.update()

    # with targets, both heads receive a loss and training still works

    rewards = torch.randn(2, 4)
    dones = torch.randint(0, 2, (2, 4)).bool()
    returns = torch.randn(2, 5)

    loss2, lb2 = wm(states, actions, returns = returns, rewards = rewards, dones = dones)

    assert torch.isfinite(loss2)
    assert lb2.reward_pred.item() > 0., 'reward head must receive a loss when rewards are passed'
    assert lb2.discount_pred.item() > 0., 'continuation head must receive a loss when dones are passed'

    loss2.backward()

def test_plan_rollout_fitness_requires_reward_and_discount_heads():
    """the rollout-return fitness (discounted sum of predicted rewards + bootstrap value) depends on
    the reward / continuation heads - a fitness requesting them from a world model without the heads
    must fail loudly, not silently inject None"""

    def make_wm():
        model = Transformer(dim = 32, depth = 1, causal = True)
        return Agent(
            state_encoder = nn.Linear(16, 32),
            action_encoder = nn.Linear(4, 32),
            action_decoder = nn.Linear(8, 4),
            transition_action_space = 'local',
            dim_action = 4,
            dim_action_latent = 8,
            model = model
        )

    def rollout_fitness(pred_rewards, pred_discounts, pred_values):
        ret = pred_values[:, :, -1]
        for t in range(pred_rewards.shape[-1] - 1, -1, -1):
            ret = pred_rewards[:, :, t] + pred_discounts[:, :, t] * ret
        return ret

    states = torch.randn(2, 3, 16)
    actions = torch.randn(2, 2, 4).tanh()

    # with the default world model (heads present) the rollout-return fitness works

    wm = make_wm()
    planned = wm.plan(states, actions, horizon = 2, pop_size = 8, generations = 2, fitness_fn = rollout_fitness)
    assert planned.shape == (2, 2, 4)

    # a world model without the reward head must be rejected

    wm_no_reward = make_wm()
    wm_no_reward.world_models[0].to_reward_pred = None

    with pytest.raises(AssertionError, match = 'pred_rewards'):
        wm_no_reward.plan(states, actions, horizon = 2, pop_size = 8, generations = 2, fitness_fn = rollout_fitness)

    # a world model without the continuation head must be rejected

    wm_no_discount = make_wm()
    wm_no_discount.world_models[0].to_discount_pred = None

    with pytest.raises(AssertionError, match = 'pred_discounts'):
        wm_no_discount.plan(states, actions, horizon = 2, pop_size = 8, generations = 2, fitness_fn = rollout_fitness)

def test_rollout_fitness_termination_gating():
    """the rollout-return fitness must hard-stop at a predicted termination - rewards after the
    termination flag and the bootstrap value must not be incorporated"""

    from train_montezuma import make_fitness

    fitness_fn = make_fitness(mode = 'rollout', gamma = 0.99)

    b, p, h = 2, 3, 8

    rewards = torch.full((b, p, h), 10.0)
    values = torch.full((b, p, h), 100.0)
    discounts = torch.full((b, p, h), 0.99)

    # no termination anywhere - fitness is the exact discounted sum of rewards + discounted bootstrap

    no_done = fitness_fn(rewards, discounts, values)
    expected = sum(10.0 * 0.99 ** t for t in range(h)) + 100.0 * 0.99 ** h
    assert_close(no_done, torch.full((b, p), expected), atol = 1e-4, rtol = 1e-4)

    # termination predicted at step 3 - rewards at steps 4..7 and the bootstrap must not contribute

    discounts_done = torch.full((b, p, h), 0.99)
    discounts_done[:, :, 3] = 0.1

    done_early = fitness_fn(rewards, discounts_done, values)
    expected_done = sum(10.0 * 0.99 ** t for t in range(4))
    assert_close(done_early, torch.full((b, p), expected_done), atol = 1e-4, rtol = 1e-4)

    # termination on the very first step - only the first reward counts, no bootstrap

    discounts_first = torch.full((b, p, h), 0.99)
    discounts_first[:, :, 0] = 0.1

    done_first = fitness_fn(rewards, discounts_first, values)
    assert_close(done_first, torch.full((b, p), 10.0), atol = 1e-4, rtol = 1e-4)

    # termination on the final step - the last reward still counts, the bootstrap does not

    discounts_last = torch.full((b, p, h), 0.99)
    discounts_last[:, :, -1] = 0.1

    done_last = fitness_fn(rewards, discounts_last, values)
    expected_last = sum(10.0 * 0.99 ** t for t in range(h))
    assert_close(done_last, torch.full((b, p), expected_last), atol = 1e-4, rtol = 1e-4)

@param('transition_action_space', ('raw', 'local', 'global'))
@param('search_space', ('raw', 'local_global', None))
def test_plan_search_spaces(
    transition_action_space,
    search_space
):
    if transition_action_space == 'raw' and search_space == 'local_global':
        pytest.skip('raw transition action space requires raw search space')

    if transition_action_space == 'global' and search_space == 'raw':
        pytest.skip('latent transition action space can only be searched in encoded_latent space for now')

    model = Transformer(
        dim = 32,
        depth = 1,
        causal = True
    )

    transition_action_is_raw = transition_action_space == 'raw'

    world_model = Agent(
        state_encoder = nn.Linear(16, 32),
        action_encoder = nn.Linear(4, 32),
        action_decoder = nn.Linear(8, 4) if not transition_action_is_raw else None,
        transition_action_space = transition_action_space,
        dim_action = 4,
        dim_action_latent = 8,
        model = model,
    )

    states = torch.randn(2, 4, 16)
    actions = torch.randn(2, 3, 4).tanh()

    planned_actions = world_model.plan(
        states[:, :2],
        actions[:, :1],
        horizon = 2,
        search_space = search_space,
        fitness_fn = lambda pred_state_latents: reduce(pred_state_latents, 'b p ... -> b p', 'sum')
    )

    assert planned_actions.shape == (2, 2, 4)

    planned_actions_mppi = world_model.plan(
        states[:, :2],
        actions[:, :1],
        horizon = 2,
        cem_temperature = 1.,
        search_space = search_space,
        fitness_fn = lambda pred_state_latents: reduce(pred_state_latents, 'b p ... -> b p', 'sum')
    )

    assert planned_actions_mppi.shape == (2, 2, 4)

@param('continuous_actions', (True, False))
@param('action_len', (3, 4))
@param('transition_action_space', ('raw', 'local', 'global'))
@param('pass_world_model_hiddens_to_actor', (True, False))
def test_behavior_cloning(
    continuous_actions,
    action_len,
    transition_action_space,
    pass_world_model_hiddens_to_actor
):
    transition_action_is_raw = transition_action_space == 'raw'

    if transition_action_is_raw and not continuous_actions:
        pytest.skip('raw state transition action space requires continuous actions')

    model = Transformer(
        dim = 32,
        depth = 1,
        causal = True
    )

    actor_model = Transformer(
        dim = 32,
        depth = 1,
        causal = True
    )

    dim_action = 4 if continuous_actions else 4
    dim_action_latent = 8

    world_model = Agent(
        state_encoder = nn.Linear(16, 32),
        action_encoder = nn.Linear(dim_action, 32) if continuous_actions else nn.Embedding(dim_action, 32),
        action_decoder = None if transition_action_is_raw else nn.Linear(dim_action_latent, dim_action),
        transition_action_space = transition_action_space,
        dim_action_latent = dim_action_latent,
        model = model,
        add_transformer_actor = True,
        actor_model = actor_model,
        pass_world_model_hiddens_to_actor = pass_world_model_hiddens_to_actor,
        dim_action = dim_action,
        continuous_actions = continuous_actions,
        actor_loss_weights = 1.
    )

    states = torch.randn(2, 4, 16)

    if continuous_actions:
        actions = torch.randn(2, action_len, dim_action).tanh()
    else:
        actions = torch.randint(0, dim_action, (2, action_len))

    loss, _ = world_model(states, actions)

    assert loss.ndim == 0
    loss.backward()

def test_weighted_behavior_cloning():
    """per-trajectory Float['batch'] weight on the behavior-clone loss, generalizing a mask -
    a 0./1. weight recovers masking; the weighted actor loss is returned per-batch (b,) for the
    caller to reduce, and is excluded from the total loss"""

    dim = 32
    dim_action = 2
    horizon = 4
    batch = 4

    model = Transformer(dim = dim, depth = 2, dim_head = 16, heads = 2, causal = True)

    agent = Agent(
        state_encoder = nn.Linear(3, dim),
        action_encoder = nn.Linear(dim_action, dim),
        model = model,
        dim_action = dim_action,
        add_reflexive_actor = True,
        continuous_actions = True
    )

    states = torch.randn(batch, horizon + 1, 3)
    actions = torch.randn(batch, horizon, dim_action)
    rewards = torch.randn(batch, horizon)

    loss_all, lb_all = agent(states, actions, rewards = rewards)
    loss_ones, lb_ones = agent(states, actions, rewards = rewards, behavior_clone_weight = torch.ones(batch))

    assert lb_ones.actor == 0.
    assert lb_ones.actor_losses['reflexive'].shape == (batch,)

    # the per-batch actor loss is excluded from the total loss, equals the ungated one

    assert_close(loss_ones, loss_all - lb_all.actor, atol = 1e-5, rtol = 1e-5)
    assert_close(lb_all.actor, lb_ones.actor_losses['reflexive'].mean(), atol = 1e-4, rtol = 1e-4)

    # 0./1. weights recover masking - only the weighted-in trajectories are behavior cloned

    cumulative_rewards = torch.linspace(0., 1., batch)
    bc_mask = cumulative_rewards >= cumulative_rewards.quantile(0.75)
    bc_mask_float = bc_mask.float()

    loss_partial, lb_partial = agent(states, actions, rewards = rewards, behavior_clone_weight = bc_mask_float)

    assert (lb_partial.actor_losses['reflexive'][~bc_mask] == 0.).all()
    assert (lb_partial.actor_losses['reflexive'][bc_mask] > 0.).all()
    assert_close(lb_partial.actor_losses['reflexive'][bc_mask], lb_ones.actor_losses['reflexive'][bc_mask], atol = 1e-7, rtol = 1e-7)

    # continuous weights scale the per-batch loss exactly

    bc_weight = torch.rand(batch)

    _, lb_weighted = agent(states, actions, rewards = rewards, behavior_clone_weight = bc_weight)

    assert_close(lb_weighted.actor_losses['reflexive'], lb_ones.actor_losses['reflexive'] * bc_weight, atol = 1e-7, rtol = 1e-7)

    # zero-weighted trajectories are excluded from backward - backprop only through the weighted-in

    actor_param = next(agent.actors['reflexive'].parameters())

    agent.zero_grad()
    loss_partial.backward()
    assert not exists(actor_param.grad)

    agent.zero_grad()
    lb_weighted.actor_losses['reflexive'].sum().backward()
    assert exists(actor_param.grad)

def test_prefix_transition_mtp():
    # fast-lewm prefix transition with mtp lookahead, end-to-end: each prefix predicts the next
    # `lookahead` state latents during training, planning still consumes the immediate next latent,
    # and can fall back to a shorter plan-time lookahead via re-anchored re-prediction

    dim = 32
    dim_action = 4
    lookahead = 3

    model = Transformer(
        dim = dim,
        depth = 1,
        causal = True
    )

    agent = Agent(
        state_encoder = nn.Linear(16, dim),
        action_encoder = nn.Linear(dim_action, dim),
        model = model,
        dim_action = dim_action,
        continuous_actions = True,
        transition_action_space = 'raw',
        transition_horizon = 8,
        transition_lookahead = lookahead,
        reg_next_state_weight = 0.1,
        add_reflexive_actor = True
    )

    transition = agent.world_models[0].state_transition

    assert isinstance(transition, PrefixStateTransition)
    assert transition.lookahead == lookahead

    # positional info for the prefix transformer - pope (rotary / polar positions)

    assert exists(transition.transformer.pope)

    # plan-time lookahead is clamped to the trained one - fewer offsets can be requested

    pred = transition.predict(torch.randn(2, 1, dim), torch.randn(2, 4, dim_action), lookahead = 1)
    assert pred.shape == (2, 4, dim)

    pred = transition.predict(torch.randn(2, 1, dim), torch.randn(2, 4, dim_action), lookahead = lookahead)
    assert pred.shape == (2, 4, lookahead, dim)

    states = torch.randn(2, 64, 16)
    actions = torch.randn(2, 63, dim_action).tanh()
    returns = torch.randn(2, 64)
    lens = torch.full((2,), 64, dtype = torch.long)

    optimizer = torch.optim.Adam(agent.parameters(), lr = 3e-3)

    losses = []

    for _ in range(3):
        loss, _ = agent(states, actions, returns = returns, lens = lens, behavior_clone = True)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        agent.update()
        losses.append(loss.item())

    assert losses[-1] < losses[0]

    # planning rolls out with the immediate next latent after each prefix - full parallel pass by
    # default, single-step re-anchored fallback with plan_lookahead = 1

    goal_state = torch.randn(2, 16)

    for plan_lookahead in (1, None):
        planned_actions = agent.plan(
            states[:, :2],
            actions[:, :1],
            goal_state = goal_state,
            horizon = 8,
            pop_size = 16,
            generations = 2,
            plan_lookahead = plan_lookahead
        )

        assert planned_actions.shape == (2, 8, dim_action)

    # ema transition used for planning must share the lookahead

    planned_ema_transition = agent.world_models[0].ema_state_transition_for_planning.online_model

    assert planned_ema_transition.lookahead == lookahead

def test_prefix_transition_temporal_compression():
    # fast-lewm prefix transition under temporal compression, end-to-end: each compressed state step
    # is driven by a chunk of `temporal_compression` raw actions flattened into one token - training
    # on the chunked lane, then planning with chunked predicts, and degenerate short windows that
    # fall back to flat per-step actions

    dim = 32
    dim_action = 4

    for temporal_compression in (2, 4):
        model = Transformer(
            dim = dim,
            depth = 1,
            causal = True
        )

        agent = Agent(
            state_encoder = nn.Linear(16, dim),
            action_encoder = nn.Linear(dim_action, dim),
            model = model,
            dim_action = dim_action,
            continuous_actions = True,
            transition_action_space = 'raw',
            transition_horizon = 8,
            transition_lookahead = 2,
            temporal_compression = temporal_compression
        )

        transition = agent.world_models[0].state_transition

        assert isinstance(transition, PrefixStateTransition)
        assert transition.temporal_compression == temporal_compression
        assert transition.to_action_tokens_chunked.in_features == temporal_compression * dim_action

        seq_len = temporal_compression * 3 + 1
        states = torch.randn(2, seq_len, 16)
        actions = torch.randn(2, seq_len - 1, dim_action).tanh()
        lens = torch.full((2,), seq_len, dtype = torch.long)

        optimizer = torch.optim.Adam(agent.parameters(), lr = 3e-3)

        losses = []

        for _ in range(3):
            loss, _ = agent(states, actions, lens = lens, behavior_clone = True)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            agent.update()
            losses.append(loss.item())

        assert losses[-1] < losses[0]

        # chunked predict - consumes (h, c, d) actions, returns the immediate next latent per step

        pred = transition.predict(
            torch.randn(2, 1, dim),
            torch.randn(2, 2, temporal_compression, dim_action)
        )

        assert pred.shape == (2, 2, dim)

        # planning searches raw actions; horizon must be divisible by the compression

        horizon = temporal_compression * 2
        planned_actions = agent.plan(
            states[:, :temporal_compression + 1],
            actions[:, :temporal_compression],
            goal_state = torch.zeros(2, 16),
            horizon = horizon,
            pop_size = 16,
            generations = 2
        )

        assert planned_actions.shape == (2, horizon, dim_action)

        # a sequence too short for a full compressed lane (fewer than 2 compression steps) falls
        # back to flat per-step actions for the prefix transition - must not crash

        short_seq_len = temporal_compression + 1
        short_states = torch.randn(2, short_seq_len, 16)
        short_actions = torch.randn(2, short_seq_len - 1, dim_action).tanh()
        short_lens = torch.full((2,), short_seq_len, dtype = torch.long)

        loss, _ = agent(short_states, short_actions, lens = short_lens, behavior_clone = True)

        assert torch.isfinite(loss)
        loss.backward()

@param('reg_type', ('sigreg', 'visreg'))
def test_reg_loss(reg_type):
    from x_jepa.regularizers import sigreg_loss, visreg_loss

    loss_fn = sigreg_loss if reg_type == 'sigreg' else visreg_loss

    x = torch.randn(256, 64).requires_grad_()

    loss = loss_fn(x)

    assert loss.ndim == 0
    loss.backward()

@param('samples', (tensor([[0.]]), tensor([[-0.5], [0.5]])))
def test_uniform_wasserstein_uses_bin_midpoints(samples):
    loss = uniform_wasserstein_loss(samples)
    assert_close(loss, torch.tensor(0.))

def test_linear_rnn_parallel_matches_sequential():
    from x_jepa.min_gru import minGRUBlocks

    batch_size = 2
    seq_len = 10
    dim = 32

    model = minGRUBlocks(dim = dim, depth = 2)

    x = torch.randn(batch_size, seq_len, dim)

    # get parallel

    out = model(x)
    assert out.shape == x.shape

    # get sequential

    out_seqs = []

    kwargs = {}
    for i in range(seq_len):
        x_i = x[:, i:i+1, :]
        out_i, memories = model(x_i, return_memories = True, **kwargs)

        out_seqs.append(out_i)
        kwargs.update(memories = memories)

    out_seq = cat(out_seqs, dim = 1)

    assert torch.allclose(out, out_seq, atol = 1e-5)

def test_goal_flow_match():
    dim = 64
    batch_size = 2

    goal_gen = GoalGenerator(dim = dim)

    flow_matching = FlowMatching(
        model = goal_gen,
        noise_std = 10.
    )

    mock_state_latents = torch.randn(batch_size, dim)
    mock_returns = torch.randn(batch_size)

    loss = flow_matching(
        mock_state_latents,
        returns = mock_returns
    )

    assert loss.ndim == 0

    sampled_goals = flow_matching.sample(
        batch_size = batch_size,
        data_shape = (dim,),
        returns = mock_returns
    )

    assert sampled_goals.shape == (batch_size, dim)

@param('use_pope', (False, True))
@param('use_pseudo_queries', (False, True))
@param('attn_res_dim_head', (1, 64, 512))
def test_transformer(use_pope, use_pseudo_queries, attn_res_dim_head):
    model = Transformer(
        dim = 512,
        depth = 2,
        causal = True,
        use_pope = use_pope,
        use_pseudo_queries = use_pseudo_queries,
        attn_res_dim_head = attn_res_dim_head
    )

    tokens = torch.randn(2, 10, 512)
    out = model(tokens)

    assert out.shape == (2, 10, 512)

    loss = out.sum()
    loss.backward()

@param('use_pope', (False, True))
def test_transformer_sequential_vs_parallel(use_pope):
    model = Transformer(dim = 128, depth = 4, causal = True, use_pope = use_pope)
    model.eval()

    tokens = torch.randn(2, 10, 128)

    parallel_out, parallel_layer_hiddens = model(tokens, return_hiddens = True)

    sequential_out = []
    memories = None

    for step_tokens in rearrange(tokens, 'b n d -> n b 1 d'):
        (step_out, step_layer_hiddens), memories = model(
            step_tokens,
            return_hiddens = True,
            memories = memories,
            return_memories = True
        )
        sequential_out.append(step_out)

    sequential_out = cat(sequential_out, dim = -2)

    assert_close(parallel_out, sequential_out, atol = 1e-4, rtol = 1e-4)

    for parallel_hidden, sequential_hidden in zip(parallel_layer_hiddens, step_layer_hiddens):
        assert_close(parallel_hidden[:, -1:], sequential_hidden, atol = 1e-4, rtol = 1e-4)

@torch.no_grad()
def test_world_model_sequential_vs_parallel():
    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 4,
        state_encoder = nn.Linear(128, 128),
        action_encoder = nn.Linear(4, 128),
        action_decoder = nn.Linear(128, 4),
        transition_action_space = 'local',
        continuous_actions = True
    )

    world_model.eval()

    states = torch.randn(2, 10, 128)
    actions = torch.randn(2, 10, 4)

    parallel_out = world_model(states, actions, return_loss = False)
    parallel_embeds = parallel_out['embeds']

    sequential_embeds = []
    memories = None

    for step_states, step_actions in zip(rearrange(states, 'b n d -> n b 1 d'), rearrange(actions, 'b n d -> n b 1 d')):
        step_out, memories = world_model(
            step_states,
            step_actions,
            return_loss = False,
            memories = memories,
            return_memories = True
        )
        sequential_embeds.append(step_out['embeds'])

    sequential_embeds = cat(sequential_embeds, dim = 1)

    assert_close(parallel_embeds, sequential_embeds, atol = 1e-4, rtol = 1e-4)

@torch.no_grad()
def test_world_model_plan_with_memories():
    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 4,
        state_encoder = nn.Linear(128, 128),
        action_encoder = nn.Linear(4, 128),
        action_decoder = nn.Linear(128, 4),
        transition_action_space = 'local',
        continuous_actions = True
    )

    world_model.eval()

    batch_size = 2
    memories = None
    empty_actions = torch.empty(batch_size, 0, 4)

    def fitness_fn(pred_state_latents):
        return torch.randn(pred_state_latents.shape[:2]) # (b, p)

    for _ in range(5):
        step_state = torch.randn(batch_size, 1, 128)

        planned_actions, memories = world_model.plan(
            states = step_state,
            actions = empty_actions,
            fitness_fn = fitness_fn,
            horizon = 2,
            memories = memories,
            return_memories = True
        )

        assert planned_actions.shape == (batch_size, 2, 4)

        first_action = planned_actions[:, :1]
        assert first_action.shape == (batch_size, 1, 4)

@param('model_type', ('transformer', 'log-depth'))
@torch.no_grad()
def test_plan_memory_replays_executed_actions(model_type):
    torch.manual_seed(0)

    dim = 32

    model = Transformer(dim = dim, depth = 2, causal = True) if model_type == 'transformer' else LogDepthRecurrentModel(dim = dim, depth = 2, max_seq_len = 128)

    agent = Agent(
        state_encoder = nn.Linear(4, dim),
        action_encoder = nn.Linear(1, dim),
        model = model,
        dim_action = 1,
        continuous_actions = True,
        transition_action_space = 'raw',
        state_linear_rnn_depth = 0,
        action_linear_rnn_depth = 0
    ).eval()

    states = torch.randn(2, 6, 4)
    actions = torch.randn(2, 5, 1).tanh()
    seed_action = torch.randn(2, 1, 1, 1)
    empty_actions = torch.empty(2, 0, 1)

    fitness_fn = lambda pred_state_latents: reduce(pred_state_latents, 'b p h d -> b p', 'sum')

    def plan(states, actions, memories = None, return_memories = False):
        return agent.plan(
            states = states,
            actions = actions,
            fitness_fn = fitness_fn,
            horizon = 1,
            pop_size = 1,
            generations = 1,
            seed_action = seed_action,
            memories = memories,
            return_memories = return_memories,
            return_pred_state_latents = True
        )

    memories = None

    for t in range(5):
        out, memories = plan(states[:, t:t + 1], empty_actions, memories, return_memories = True)
        full_history = plan(states[:, :t + 1], actions[:, :t])[1]

        assert_close(out[1], full_history, atol = 1e-5, rtol = 1e-5)

        memories = agent.update_memories_with_action(actions[:, t], memories)

@torch.no_grad()
def test_interact_with_environment():
    import gymnasium as gym

    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 2,
        state_encoder = nn.Linear(4, 128),
        action_encoder = nn.Linear(2, 128),
        action_decoder = nn.Linear(128, 2),
        transition_action_space = 'local',
        continuous_actions = False,
        value_loss_weight = 1.,
        discount_factor = 0.99
    )

    world_model.eval()

    env = gym.make('CartPole-v1')

    def fitness_fn(pred_state_latents):
        return torch.randn(pred_state_latents.shape[:2])

    experience = world_model.interact_with_environment(
        env = env,
        max_steps = 10,
        fitness_fn = fitness_fn,
        horizon = 2
    )

    assert experience.states.shape[1] > 0
    assert experience.actions.shape[1] == experience.states.shape[1]
    assert experience.rewards.shape[1] == experience.states.shape[1]
    assert exists(experience.returns)
    _, returns_tensor = experience.returns
    assert returns_tensor.shape[1] == experience.states.shape[1]

@torch.no_grad()
def test_interact_with_environment_commit_k_steps():
    import gymnasium as gym

    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 2,
        state_encoder = nn.Linear(4, 128),
        action_encoder = nn.Linear(2, 128),
        action_decoder = nn.Linear(128, 2),
        transition_action_space = 'local',
        continuous_actions = False,
        value_loss_weight = 1.,
        discount_factor = 0.99
    )

    world_model.eval()

    class TerminatingOnFirstStep(gym.Wrapper):
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            return obs, reward, True, truncated, info

    env = gym.vector.SyncVectorEnv([
        lambda: TerminatingOnFirstStep(gym.make('CartPole-v1')),
        lambda: gym.make('CartPole-v1')
    ])

    plan_count = 0
    orig_plan = world_model.plan

    def tracking_plan(*args, **kwargs):
        nonlocal plan_count
        plan_count += 1
        return orig_plan(*args, **kwargs)

    world_model.plan = tracking_plan

    def fitness_fn(pred_state_latents):
        return torch.randn(pred_state_latents.shape[:2])

    experience = world_model.interact_with_environment(
        env = env,
        max_steps = 4,
        fitness_fn = fitness_fn,
        commit_k_steps = 2
    )

    assert experience.states.shape[1] == 4
    # With commit_k_steps = 2 for 4 steps, plan is called once per commit boundary (steps 0 and
    # 2); a dead env freezes and consumes the remaining committed plan, so there is no mid-commit
    # replan on termination
    assert plan_count == 2


@param('complex_sensory', (False, True))
def test_multimodal(complex_sensory):
    image_encoder = nn.Sequential(Rearrange('... c h w -> ... (c h w)'), nn.Linear(48, 256))
    vector_encoder = nn.Linear(128, 256)

    model = Transformer(dim = 256, depth = 2)

    actor_model = Transformer(dim = 256, depth = 2)
    if complex_sensory:
        state_encoders = [image_encoder, image_encoder, vector_encoder, vector_encoder]
    else:
        state_encoders = [image_encoder, vector_encoder]

    world_model = Agent(
        state_encoder = state_encoders,
        action_encoder = nn.Linear(64, 256),
        model = model,
        dim_action = 64,
        add_transformer_actor = True,
        actor_model = actor_model,
        pass_sensory_hiddens_to_world_model = True
    )

    if complex_sensory:
        images1 = torch.randn(2, 5, 3, 4, 4)
        images2 = torch.randn(2, 5, 3, 4, 4)
        vectors1 = torch.randn(2, 5, 128)
        vectors2 = torch.randn(2, 5, 128)
        states = [images1, images2, vectors1, vectors2]
    else:
        images = torch.randn(2, 5, 3, 4, 4)
        vectors = torch.randn(2, 5, 128)
        states = [images, vectors]

    actions = torch.randn(2, 4, 64)

    loss, losses = world_model(states, actions, behavior_clone = True)
    loss.backward()

    assert losses.actor > 0.

    if complex_sensory:
        goal_images1 = torch.randn(2, 3, 4, 4)
        goal_images2 = torch.randn(2, 3, 4, 4)
        goal_vectors1 = torch.randn(2, 128)
        goal_vectors2 = torch.randn(2, 128)
        goal_states = [goal_images1, goal_images2, goal_vectors1, goal_vectors2]
        states_plan = [s[:, :2] for s in states]
    else:
        goal_images = torch.randn(2, 3, 4, 4)
        goal_vectors = torch.randn(2, 128)
        goal_states = [goal_images, goal_vectors]
        states_plan = [images[:, :2], vectors[:, :2]]

    planned_actions = world_model.plan(
        states = states_plan,
        actions = actions[:, :1],
        goal_state = goal_states,
        horizon = 2
    )

    assert planned_actions.shape[-1] == 64

def test_vljepa_cross_sensory_alignment():
    # eyes, ears, proprioception

    eyes = nn.Linear(3, 256)
    ear = nn.Linear(5, 256)
    proprioception = nn.Linear(8, 256)

    model = Transformer(
        dim = 256,
        depth = 2
    )

    world_model = Agent(
        model = model,
        state_encoder = nn.ModuleList([eyes, ear, proprioception]),
        action_encoder = nn.Linear(4, 256),
        dim_action = 4,
        num_sensory_views = (2, 1, 1),
        cross_sensory_align_pairs = [(0, 1), (0, 2)],
        cross_sensory_align_loss_weight = 1.,
        cross_sensory_align_sigreg_weight = 1.
    )

    states = (
        (torch.randn(2, 2, 3), torch.randn(2, 2, 3)),
        torch.randn(2, 2, 5),
        torch.randn(2, 2, 8)
    )

    actions = torch.randn(2, 2, 4)

    loss, losses = world_model(
        states = states,
        actions = actions
    )

    assert len(losses.cross_sensory_align_breakdown) == 2

    loss.backward()

@torch.no_grad()
def test_interact_with_environment_multimodal():
    import gymnasium as gym

    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 2,
        state_encoder = nn.ModuleList([
            nn.Linear(4, 128),
            nn.Sequential(Rearrange('... c h w -> ... (c h w)'), nn.Linear(48, 128))
        ]),
        action_encoder = nn.Linear(2, 128),
        action_decoder = nn.Linear(128, 2),
        transition_action_space = 'local',
        continuous_actions = False,
        value_loss_weight = 1.,
        discount_factor = 0.99
    )

    world_model.eval()

    class MultimodalEnvWrapper(gym.ObservationWrapper):
        def observation(self, obs):
            return [torch.tensor(obs).float(), torch.randn(3, 4, 4)]

    env = MultimodalEnvWrapper(gym.make('CartPole-v1'))

    def fitness_fn(pred_state_latents):
        return torch.randn(pred_state_latents.shape[:2])

    experience = world_model.interact_with_environment(
        env = env,
        max_steps = 10,
        fitness_fn = fitness_fn,
        horizon = 2
    )

    assert experience.states[0].shape[1] > 0
    assert experience.actions.shape[1] == experience.states[0].shape[1]
    assert experience.rewards.shape[1] == experience.states[0].shape[1]
    assert exists(experience.returns)
    _, returns_tensor = experience.returns
    assert returns_tensor.shape[1] == experience.states[0].shape[1]

@param('has_actions', (False, True))
def test_world_model_with_intrinsics(has_actions):
    from copy import deepcopy
    from x_jepa.intrinsic import CoinFlipNetwork

    dim = 256
    action_dim = 4
    model = Transformer(
        dim = dim,
        depth = 2,
        causal = True
    )

    in_dim = (dim + action_dim) if has_actions else dim
    cfn_net = MLP(in_dim, 64, dim)
    coin_flip_network = CoinFlipNetwork(net = cfn_net, dim = dim, accepts_actions = has_actions)

    world_model = Agent(
        model = model,
        dim_action = action_dim,
        state_encoder = nn.Linear(128, dim),
        action_encoder = nn.Linear(action_dim, dim),
        action_decoder = nn.Linear(dim, action_dim),
        transition_action_space = 'local',
        continuous_actions = True,
        intrinsics = [coin_flip_network],
        intrinsic_loss_weight = 1.0,
        intrinsic_frac_gradient = 0.1
    )

    world_model.eval()

    states = torch.randn(2, 5, 128)
    actions = torch.randn(2, 4, action_dim)

    # Test forward pass with intrinsics loss
    loss, loss_breakdown = world_model(states, actions)
    assert loss.dim() == 0
    assert loss_breakdown.intrinsics.dim() == 0
    assert len(loss_breakdown.intrinsics_breakdown) == 1

    # Test planning pass with intrinsic bonus dependency injection
    def fitness_fn(pred_intrinsic_bonuses):
        bonus = pred_intrinsic_bonuses[0]
        return bonus.sum(dim = -1)

    planned_actions = world_model.plan(
        states,
        actions,
        fitness_fn = fitness_fn,
        horizon = 3,
        pop_size = 4,
        generations = 1
    )

    assert planned_actions.shape == (2, 3, action_dim)

def test_reflexive_actor_and_planning():
    dim = 128
    dim_action = 4
    model = Transformer(
        dim = dim,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = dim_action,
        state_encoder = nn.Linear(64, dim),
        action_encoder = nn.Linear(dim_action, dim),
        action_decoder = nn.Linear(dim, dim_action),
        transition_action_space = 'local',
        continuous_actions = True,
        add_reflexive_actor = True,
        actor_loss_weights = 1.
    )

    world_model.eval()

    states = torch.randn(2, 5, 64)
    actions = torch.randn(2, 4, dim_action)

    # Test forward pass with reflexive actor loss
    loss, loss_breakdown = world_model(states, actions, behavior_clone = True)
    assert loss.dim() == 0
    assert loss_breakdown.actor_losses['reflexive'] > 0.

    def fitness_fn(pred_state_latents):
        return torch.randn(pred_state_latents.shape[:2])

    planned_actions = world_model.plan(
        states = states[:, :1],
        actions = torch.empty(2, 0, dim_action),
        fitness_fn = fitness_fn,
        horizon = 3,
        pop_size = 4,
        generations = 2,
        seed_with_actor = 'reflexive',
        actor_temperature = 0.5
    )

    assert planned_actions.shape == (2, 3, dim_action)

@param('temporal_compression', (1, 2))
def test_q_filtered_actor_seeding(temporal_compression):
    dim = 128
    dim_action = 4

    world_model = Agent(
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = dim_action,
        state_encoder = nn.Linear(64, dim),
        action_encoder = nn.Linear(dim_action, dim),
        action_decoder = nn.Linear(dim, dim_action),
        transition_action_space = 'local',
        continuous_actions = True,
        add_reflexive_actor = True,
        actor_loss_weights = 1.,
        temporal_compression = temporal_compression
    )

    world_model.eval()

    states = torch.randn(2, 5, 64)
    horizon = 2 * temporal_compression

    def fitness_fn(pred_state_latents):
        return torch.randn(pred_state_latents.shape[:2])

    plan_kwargs = dict(
        states = states[:, :1],
        actions = torch.empty(2, 0, dim_action),
        fitness_fn = fitness_fn,
        horizon = horizon,
        pop_size = 4,
        generations = 1,
        seed_with_actor = 'reflexive',
        actor_temperature = 0.5
    )

    plain_actions = world_model.plan(**plan_kwargs)
    filtered_actions = world_model.plan(**plan_kwargs, value_filter_samples = 8)

    assert plain_actions.shape == (2, horizon, dim_action)
    assert filtered_actions.shape == (2, horizon, dim_action)
    assert not torch.allclose(plain_actions, filtered_actions)

def test_transformer_actor_sequential_vs_parallel():
    dim = 128
    dim_action = 4

    world_model = Agent(
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = dim_action,
        state_encoder = nn.Linear(64, dim),
        action_encoder = nn.Linear(dim_action, dim),
        action_decoder = nn.Linear(dim, dim_action),
        transition_action_space = 'local',
        continuous_actions = True,
        add_transformer_actor = True,
        actor_model = Transformer(dim = dim, depth = 2, causal = True),
        pass_world_model_hiddens_to_actor = False,
        actor_loss_weights = 1.
    )

    world_model.eval()

    transformer_actor = world_model.actors['transformer']

    states = torch.randn(2, 5, 64)
    actions = torch.randn(2, 4, dim_action)

    state_tokens, _, _ = world_model.encode_states(world_model.state_encoder, states)
    state_latents = world_model.to_state_latent(state_tokens)

    action_tokens = world_model.action_encoder(actions)
    action_cond = world_model.to_action_latent(action_tokens)

    # parallel forward - states and actions must have matching seq len for interleaving

    num_steps = actions.shape[1]

    parallel_preds, parallel_memories = transformer_actor.get_action_preds(
        state_latents = state_latents[:, :num_steps],
        state_tokens = state_tokens[:, :num_steps],
        action_cond = action_cond,
        action_tokens = action_tokens,
        return_memories = True
    )

    # sequential forward

    sequential_preds = []
    memories = None

    for i in range(num_steps):
        step_preds, memories = transformer_actor.get_action_preds(
            state_latents = state_latents[:, i:i + 1],
            state_tokens = state_tokens[:, i:i + 1],
            action_cond = action_cond[:, i:i + 1],
            action_tokens = action_tokens[:, i:i + 1],
            memories = memories,
            return_memories = True
        )

        sequential_preds.append(step_preds[:, 0])

    sequential_preds = torch.stack(sequential_preds, dim = 1)

    assert torch.allclose(parallel_preds, sequential_preds, atol = 1e-4)

class MinGRUActor(Actor):
    def __init__(self, dim_state_latent, dim_action, continuous_actions, depth = 2, action_eps = 1e-5):
        super().__init__(continuous_actions, dim_action, action_eps = action_eps)
        dim_out = dim_action * 2 if continuous_actions else dim_action
        self.gru = minGRUBlocks(dim = dim_state_latent, depth = depth)
        self.to_action_pred = nn.Linear(dim_state_latent, dim_out)

    def get_action_preds(self, state_latents, memories = None, return_memories = False, **kwargs):
        out, next_memories = self.gru(state_latents, memories = memories, return_memories = True)
        pred = self.to_action_pred(out)

        if not return_memories:
            return pred

        return pred, next_memories

def test_custom_mingru_actor():
    dim = 128
    dim_action = 4

    mingru_actor = MinGRUActor(
        dim_state_latent = dim,
        dim_action = dim_action,
        continuous_actions = True,
        depth = 2
    )

    world_model = Agent(
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = dim_action,
        state_encoder = nn.Linear(64, dim),
        action_encoder = nn.Linear(dim_action, dim),
        action_decoder = nn.Linear(dim, dim_action),
        transition_action_space = 'local',
        continuous_actions = True,
        actors = dict(mingru = mingru_actor),
        actor_loss_weights = 1.
    )

    states = torch.randn(2, 5, 64)
    actions = torch.randn(2, 4, dim_action)

    # behavior clone

    loss, loss_breakdown = world_model(states, actions, behavior_clone = 'mingru')
    assert loss.dim() == 0
    assert loss_breakdown.actor_losses['mingru'] > 0.

    # planning

    world_model.eval()

    planned_actions = world_model.plan(
        states = states[:, :1],
        actions = torch.empty(2, 0, dim_action),
        fitness_fn = lambda pred_state_latents: torch.randn(pred_state_latents.shape[:2]),
        horizon = 3,
        pop_size = 4,
        generations = 2,
        seed_with_actor = 'mingru',
        actor_temperature = 0.5
    )

    assert planned_actions.shape == (2, 3, dim_action)

@param('use_perception_film', [True, False])
@param('episodic_mem_len', [0, 4])
def test_world_model_ttt(use_perception_film, episodic_mem_len):
    dim = 256

    # transformer

    model = Transformer(
        dim = dim,
        depth = 2,
        causal = True
    )

    # world model

    wm = Agent(
        model = model,
        state_encoder = nn.Linear(32, dim),
        action_encoder = nn.Linear(8, dim),
        dim_action = 8,
        transition_action_space = 'raw',
        continuous_actions = True,
        use_perception_film = use_perception_film,
        episodic_mem_len = episodic_mem_len
    )

    # ttt meta learning loss

    ttt_loss = TTTMetaLearningLoss(
        dim = dim,
        num_classes = 64,
        depth = 1,
        heads = 4
    )

    # wrap with rollout wrapper

    # targeting the first Linear projection of the feedforward block in the first transformer layer
    ttt_module_paths = ('model.layers.0.2.1',)

    wrapper = AgentRolloutWrapper(
        agent = wm,
        chunk_size = 16,
        tbptt_steps = 2,
        ttt_module_paths = ttt_module_paths,
        ttt_loss_module = ttt_loss,
        ttt_update_perception_film = use_perception_film,
        ttt_lr = 1e-3
    )

    # simulate rollout

    batch_size = 2

    # step 1

    states_step1 = torch.randn(batch_size, 2, 32)
    actions_step1 = torch.randn(batch_size, 2, 8)

    out1, memories = wrapper(states_step1, actions_step1, return_memories = True, return_loss = True)

    # ensure ttt params initialized

    check_module_name = 'perception_film' if use_perception_film else 'world_models.0.model.layers.0.2.1'
    ttt_wrapper = wrapper.ttt_trainer.ttt_wrappers[check_module_name]
    assert exists(ttt_wrapper.batch_params)

    # step 2

    states_step2 = torch.randn(batch_size, 2, 32)
    actions_step2 = torch.randn(batch_size, 2, 8)

    # save params for comparison

    params_before_step2 = {k: v.clone() for k, v in ttt_wrapper.batch_params.items()}

    out2, memories = wrapper(states_step2, actions_step2, memories = memories, return_memories = True, return_loss = True)

    # ensure ttt params updated

    params_after_step2 = ttt_wrapper.batch_params

    updated = False
    for k in params_before_step2.keys():
        if not torch.allclose(params_before_step2[k], params_after_step2[k]):
            updated = True
            break

    assert updated

def test_agent_temporal_compression_tuple():
    dim = 32
    model = Transformer(dim = dim, depth = 2, heads = 4, dim_head = 8)

    agent = Agent(
        model = model,
        state_encoder = nn.Linear(32, dim),
        action_encoder = nn.Linear(8, dim),
        dim_action = 8,
        transition_action_space = 'raw',
        continuous_actions = True,
        temporal_compression = (1, 2, 4)
    )

    assert len(agent.world_models) == 3
    assert agent.world_models[0].temporal_compression == 1
    assert agent.world_models[1].temporal_compression == 2
    assert agent.world_models[2].temporal_compression == 4

def test_plan_with_gradient_descent():
    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 4,
        state_encoder = nn.Linear(128, 128),
        action_encoder = nn.Linear(4, 128),
        action_decoder = nn.Linear(128, 4),
        transition_action_space = 'local',
        continuous_actions = True
    )

    world_model.eval()

    batch_size = 2
    empty_actions = torch.empty(batch_size, 0, 4)
    step_state = torch.randn(batch_size, 1, 128)
    goal_state = torch.randn(batch_size, 128)

    planned_actions = world_model.plan(
        states = step_state,
        actions = empty_actions,
        goal_state = goal_state,
        horizon = 2,
        pop_size = 1,
        generations = 1,
        gradient_steps = 5,
        gradient_lr = 0.1
    )

    assert planned_actions.shape == (batch_size, 2, 4)

def test_plan_mixed_cem_and_gradient_descent():
    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 4,
        state_encoder = nn.Linear(128, 128),
        action_encoder = nn.Linear(4, 128),
        action_decoder = nn.Linear(128, 4),
        transition_action_space = 'local',
        continuous_actions = True
    )

    world_model.eval()

    batch_size = 2
    empty_actions = torch.empty(batch_size, 0, 4)
    step_state = torch.randn(batch_size, 1, 128)
    goal_state = torch.randn(batch_size, 128)

    planned_actions = world_model.plan(
        states = step_state,
        actions = empty_actions,
        goal_state = goal_state,
        horizon = 2,
        pop_size = 256,
        generations = 2,
        gradient_steps = 10,
        gradient_lr = 0.1
    )

    assert planned_actions.shape == (batch_size, 2, 4)

@param('sensory_dropout', (0., 0.5))
def test_sensory_dropout(sensory_dropout):
    model = Transformer(
        dim = 128,
        depth = 2,
        causal = True
    )

    world_model = Agent(
        model = model,
        dim_action = 4,
        state_encoder = nn.ModuleList([nn.Linear(64, 128), nn.Linear(64, 128)]),
        action_encoder = nn.Linear(4, 128),
        action_decoder = nn.Linear(128, 4),
        transition_action_space = 'local',
        continuous_actions = True,
        pass_sensory_hiddens_to_world_model = True,
        sensory_dropout_prob = sensory_dropout
    )

    states = [torch.randn(2, 5, 64), torch.randn(2, 5, 64)]
    actions = torch.randn(2, 4, 4)

    world_model.train()
    loss, _ = world_model(states, actions)
    loss.backward()

    world_model.eval()
    with torch.no_grad():
        out = world_model(states, actions, return_loss = False)
        assert out['embeds'].shape == (2, 10, 128)

@param('seq_len', (None, 4, 10))
def test_action_flow_matching(seq_len):
    dim_action = 8
    dim_state_latent = 16

    model = LatentActionModel(
        dim_action,
        dim_state_latent = dim_state_latent
    )
    flow_matching = model

    batch_size = 16

    # train the model on dummy continuous actions

    optimizer = torch.optim.Adam(flow_matching.parameters(), lr = 1e-2)

    # create some dummy expert actions

    if exists(seq_len):
        expert_actions = torch.rand(batch_size, seq_len, dim_action) * 2 - 1
        expert_state_latents = torch.randn(batch_size, seq_len, dim_state_latent)
    else:
        expert_actions = torch.rand(batch_size, dim_action) * 2 - 1
        expert_state_latents = torch.randn(batch_size, dim_state_latent)

    for _ in range(50):
        optimizer.zero_grad()
        loss = flow_matching(
            expert_actions,
            state_latent = expert_state_latents,
            cond_drop_prob = 0.25
        )
        loss.backward()
        optimizer.step()

    # embed real actions back to gaussian noise using invert method

    test_actions = expert_actions[:4]
    test_state_latents = expert_state_latents[:4]

    # invert the actions back to noise

    latent_noise = flow_matching.invert(
        test_actions,
        state_latent = test_state_latents,
        steps = 32
    )

    # sample back from that noise (conditioned on state_latent)

    reconstructed_actions = flow_matching.sample(
        steps = 32,
        batch_size = test_actions.shape[0],
        noise = latent_noise,
        state_latent = test_state_latents
    )

    assert reconstructed_actions.shape == test_actions.shape

    # sample back unconditionally (null state_latent)

    uncond_reconstructed_actions = flow_matching.sample(
        steps = 32,
        batch_size = test_actions.shape[0],
        noise = latent_noise
    )

    assert uncond_reconstructed_actions.shape == test_actions.shape

    # demonstrate that LatentActionModel can take in variable length sequences

    if exists(seq_len):
        seq_actions = torch.randn(batch_size, seq_len, dim_action)
        seq_times = torch.rand(batch_size)
        seq_state_latents = torch.randn(batch_size, seq_len, dim_state_latent)

        seq_out = model.model(seq_actions, seq_times, state_latent = seq_state_latents)
        assert seq_out.shape == (batch_size, seq_len, dim_action)

@param('seq_len', (4, 10))
def test_latent_action_model_prepend_and_causal(seq_len):
    dim_action = 8
    dim_state_latent = 16

    model = LatentActionModel(
        dim_action,
        dim_state_latent = dim_state_latent,
        prepend_state_latent = True,
        causal_mask = True
    )

    batch_size = 2
    actions = torch.randn(batch_size, seq_len, dim_action)
    state_latents = torch.randn(batch_size, dim_state_latent)

    loss = model(
        actions,
        state_latent = state_latents
    )

    assert loss.ndim == 0
    loss.backward()

    noise = torch.randn(batch_size, seq_len, dim_action)
    sampled_actions = model.sample(
        steps = 2,
        batch_size = batch_size,
        noise = noise,
        state_latent = state_latents
    )

    assert sampled_actions.shape == (batch_size, seq_len, dim_action)

@param('rl_type', ('ppo', 'tpo'))
@param('is_vector_env', (False, True))
@param('use_var_lens', (False, True))
def test_end_to_end_bc_rl_finetune_flow(rl_type, is_vector_env, use_var_lens):
    import tempfile
    import gymnasium as gym
    from torch.optim import Adam

    obs_dim = 4
    action_dim = 2
    dim_model = 16
    horizon = 5

    env = gym.vector.SyncVectorEnv([lambda: gym.make('CartPole-v1')] * 2) if is_vector_env else gym.make('CartPole-v1')

    # instantiate world model with transformer backbone and reflexive actor

    model = Transformer(
        dim = dim_model,
        depth = 1,
        causal = True
    )

    world_model = Agent(
        state_encoder = nn.Linear(obs_dim, dim_model),
        action_encoder = nn.Embedding(action_dim, dim_model),
        action_decoder = nn.Linear(dim_model, action_dim),
        transition_action_space = 'local',
        dim_action = action_dim,
        model = model,
        add_reflexive_actor = True,
        continuous_actions = False
    )

    wm_optimizer = Adam(world_model.parameters(), lr = 1e-3)

    # system 2 exploration / trial & error rollouts using cem planning

    planning_experience = world_model.interact_with_environment(
        env,
        max_steps = horizon,
        actor_module = None, # cem planning
        fitness_fn = lambda pred_state_latents: pred_state_latents.sum(dim = (-1, -2)),
        pop_size = 32,
        generations = 2
    )

    assert planning_experience.states.ndim == 3

    # store in memmap replay buffer & train world model

    with tempfile.TemporaryDirectory() as tmpdir:
        buffer = store_experience_in_replay_buffer(
            planning_experience,
            1000,
            100000,
            folder = tmpdir,
            overwrite = True
        )

        reloaded_exp = coerce_experience(buffer.get_all_data())
        assert reloaded_exp.states.shape == planning_experience.states.shape

        lens = reloaded_exp.episode_len if use_var_lens else None
        wm_loss, _ = world_model(reloaded_exp.states, reloaded_exp.actions, lens = lens)
        assert wm_loss.ndim == 0
        wm_loss.backward()
        wm_optimizer.step()

    # behavior clone planned actions into reflexive actor

    actor_optimizer = Adam(world_model.actors['reflexive'].parameters(), lr = 1e-3)

    lens = planning_experience.episode_len if use_var_lens else None
    bc_loss, _ = world_model(
        planning_experience.states,
        planning_experience.actions,
        lens = lens,
        behavior_clone = True
    )
    assert bc_loss.ndim == 0
    bc_loss.backward()
    actor_optimizer.step()

    # roll out bc actor against environment, gathering log probabilities

    bc_experience = world_model.interact_with_environment(
        env,
        max_steps = horizon,
        actor_module = 'reflexive'
    )

    assert exists(bc_experience.actor_log_probs)

    # store bc rollout experience in memmap replay buffer

    with tempfile.TemporaryDirectory() as tmpdir:
        bc_buffer = store_experience_in_replay_buffer(
            bc_experience,
            1000,
            100000,
            folder = tmpdir,
            overwrite = True
        )
        if not is_vector_env:
            store_experience_in_replay_buffer(
                bc_experience,
                1000,
                100000,
                folder = tmpdir,
                buffer = bc_buffer
            )
        fetched_bc_exp = coerce_experience(bc_buffer.get_all_data())
        assert exists(fetched_bc_exp.actor_log_probs)

    if not use_var_lens:
        fetched_bc_exp = fetched_bc_exp._replace(episode_len = None)

    # rl fine-tuning step

    actor = world_model.actors['reflexive']

    if rl_type == 'ppo':
        optimizer = Adam(list(actor.parameters()) + list(world_model.value_network.parameters()), lr = 1e-3)
        loss_fn = ppo_loss
    else:
        optimizer = Adam(actor.parameters(), lr = 1e-3)
        loss_fn = tpo_loss

    optimizer.zero_grad()
    loss = loss_fn(world_model, fetched_bc_exp, actor_module = 'reflexive')
    assert loss.ndim == 0
    loss.backward()
    optimizer.step()

    # continue to do rollouts with fine-tuned actor and strengthen world model

    fine_tuned_exp = world_model.interact_with_environment(
        env,
        max_steps = horizon,
        actor_module = 'reflexive'
    )

    wm_optimizer.zero_grad()
    lens = fine_tuned_exp.episode_len if use_var_lens else None
    fine_tuned_wm_loss, _ = world_model(fine_tuned_exp.states, fine_tuned_exp.actions, lens = lens, behavior_clone = False)
    assert fine_tuned_wm_loss.ndim == 0
    fine_tuned_wm_loss.backward()
    wm_optimizer.step()

    # train latent action model on fine-tuned actions

    init_state_latent = fine_tuned_exp.state_latents[:, 0]

    latent_action_model = LatentActionModel(
        dim = dim_model,
        dim_state_latent = dim_model,
        prepend_state_latent = True,
        causal_mask = True
    )

    lam_optimizer = Adam(latent_action_model.parameters(), lr = 1e-3)

    fine_tuned_action_latents = world_model.to_action_latent(world_model.encode_actions(fine_tuned_exp.actions))

    lam_loss = latent_action_model(
        fine_tuned_action_latents,
        state_latent = init_state_latent
    )
    assert lam_loss.ndim == 0
    lam_loss.backward()
    lam_optimizer.step()

    # plan with latent action model generating candidate proposal actions

    planned_actions = world_model.plan(
        fine_tuned_exp.states[:, :2],
        fine_tuned_exp.actions[:, :1],
        horizon = horizon,
        latent_action_model = latent_action_model,
        latent_action_model_steps = 2,
        latent_action_model_chunk_size = (3, 2),
        fitness_fn = lambda pred_state_latents: pred_state_latents.sum(dim = (-1, -2)),
        pop_size = 64,
        generations = 2
    )

    assert planned_actions.shape == (fine_tuned_exp.states.shape[0], horizon)

@param('has_actor_log_probs', (True, False))
@param('has_rewards', (True, False))
@param('has_returns', (True, False))
@param('has_state_latents', (True, False))
def test_replay_buffer_serialization(has_actor_log_probs, has_rewards, has_returns, has_state_latents):
    import tempfile
    batch_size = 2
    horizon = 5
    states = torch.randn(batch_size, horizon, 16)
    actions = torch.randn(batch_size, horizon, 4)

    exp = Experience(
        states = states,
        actions = actions,
        actor_log_probs = torch.randn(batch_size, horizon) if has_actor_log_probs else None,
        rewards = torch.randn(batch_size, horizon) if has_rewards else None,
        returns = torch.randn(batch_size, horizon) if has_returns else None,
        state_latents = torch.randn(batch_size, horizon, 32) if has_state_latents else None,
        cumulative_rewards = torch.randn(batch_size),
        episode_len = torch.randint(1, horizon, (batch_size,))
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        buffer = store_experience_in_replay_buffer(exp, 1000, 100000, folder = tmpdir, overwrite = True)
        reloaded_exp = coerce_experience(buffer.get_all_data())

        assert torch.allclose(reloaded_exp.states, exp.states)
        assert torch.allclose(reloaded_exp.actions, exp.actions)

        if has_actor_log_probs:
            assert torch.allclose(reloaded_exp.actor_log_probs, exp.actor_log_probs)
        else:
            assert not exists(reloaded_exp.actor_log_probs)

        if has_state_latents:
            assert torch.allclose(reloaded_exp.state_latents, exp.state_latents)
        else:
            assert not exists(reloaded_exp.state_latents)

def test_replay_buffer_schema_evolution():
    import tempfile
    batch_size = 2
    horizon = 5

    states = torch.randn(batch_size, horizon, 16)
    actions = torch.randn(batch_size, horizon, 4)

    exp_phase1 = Experience(
        states = states,
        actions = actions,
        actor_log_probs = None,
        cumulative_rewards = torch.tensor([1.0, 2.0]),
        episode_len = torch.tensor([5, 5])
    )

    exp_phase2 = Experience(
        states = states,
        actions = actions,
        actor_log_probs = torch.randn(batch_size, horizon),
        cumulative_rewards = torch.tensor([3.0, 4.0]),
        episode_len = torch.tensor([5, 5])
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        buffer = store_experience_in_replay_buffer(exp_phase1, 100, 50, folder = tmpdir, overwrite = True)
        assert 'actor_log_probs' not in buffer.fieldnames

        buffer = store_experience_in_replay_buffer(exp_phase2, 100, 50, folder = tmpdir, buffer = buffer)
        reloaded_exp = coerce_experience(buffer.get_all_data())

        assert reloaded_exp.states.shape[0] == 4
        assert not exists(reloaded_exp.actor_log_probs)

def test_actor_residual_state_encoder():
    dim = 64
    obs_dim = 8
    action_dim = 2

    wm = Agent(
        state_encoder = nn.Linear(obs_dim, dim),
        action_encoder = nn.Linear(action_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        add_reflexive_actor = True
    )

    states = torch.randn(2, 5, obs_dim)
    actions = torch.randn(2, 5, action_dim)

    params = wm.get_actor_parameters('reflexive')
    assert len(params) > 0
    assert 'reflexive' in wm.actor_state_encoders
    assert exists(wm.value_state_encoder)

    exp = Experience(
        states = states,
        actions = actions,
        cumulative_rewards = torch.tensor([1.0, 2.0]),
        episode_len = torch.tensor([5, 5])
    )

    loss = tpo_loss(wm, exp, actor_module = 'reflexive')
    assert loss.ndim == 0 and not torch.isnan(loss)
    loss.backward()

def test_detach_base_state_encoder():
    dim = 64
    obs_dim = 8
    action_dim = 2

    wm = Agent(
        state_encoder = nn.Linear(obs_dim, dim),
        action_encoder = nn.Linear(action_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        add_reflexive_actor = True
    )

    states = torch.randn(2, 5, obs_dim)
    actions = torch.randn(2, 5, action_dim)

    exp = Experience(
        states = states,
        actions = actions,
        cumulative_rewards = torch.tensor([1.0, 2.0]),
        episode_len = torch.tensor([5, 5])
    )

    for mode in ('mean', 'sum', 'log_timestep', 'sqrt_timestep'):
        l = tpo_loss(wm, exp, actor_module = 'reflexive', log_score_average_mode = mode)
        assert torch.isfinite(l)

    loss = tpo_loss(wm, exp, actor_module = 'reflexive', detach_base_state_encoder = True)
    loss.backward()

    for p in wm.state_encoder.parameters():
        assert not exists(p.grad)

    for p in wm.actors['reflexive'].parameters():
        assert exists(p.grad)

    for p in wm.actor_state_encoders['reflexive'].parameters():
        assert exists(p.grad)

def test_tpo_batch_size_warning():
    dim = 64
    obs_dim = 8
    action_dim = 2

    wm = Agent(
        state_encoder = nn.Linear(obs_dim, dim),
        action_encoder = nn.Linear(action_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        add_reflexive_actor = True
    )

    states = torch.randn(4, 5, obs_dim)
    actions = torch.randn(4, 5, action_dim)

    exp = Experience(
        states = states,
        actions = actions,
        cumulative_rewards = torch.tensor([1.0, 2.0, 3.0, 4.0]),
        episode_len = torch.tensor([5, 5, 5, 5])
    )

    loss = tpo_loss(wm, exp, actor_module = 'reflexive')
    assert loss.ndim == 0

def test_ppo_value_state_encoder_gradients():
    dim = 64
    obs_dim = 8
    action_dim = 2

    wm = Agent(
        state_encoder = nn.Linear(obs_dim, dim),
        action_encoder = nn.Linear(action_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        add_reflexive_actor = True
    )

    states = torch.randn(2, 5, obs_dim)
    actions = torch.randn(2, 5, action_dim)

    exp = Experience(
        states = states,
        actions = actions,
        returns = torch.randn(2, 5),
        episode_len = torch.tensor([5, 5])
    )

    loss = ppo_loss(wm, exp, actor_module = 'reflexive', detach_base_state_encoder = True)
    loss.backward()

    for p in wm.state_encoder.parameters():
        assert not exists(p.grad)

    for p in wm.actor_state_encoders['reflexive'].parameters():
        assert exists(p.grad)

    for p in wm.value_state_encoder.parameters():
        assert exists(p.grad)

def test_residual_state_encoder_sum():
    dim = 64
    obs_dim = 8
    action_dim = 2

    wm_res = Agent(
        state_encoder = nn.Linear(obs_dim, dim),
        action_encoder = nn.Linear(action_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        add_reflexive_actor = True,
        actor_residual_state_encoder = True
    )

    states = torch.randn(2, 5, obs_dim)

    base_tokens, _, _ = wm_res.encode_states(wm_res.state_encoder, states)
    actor_res_tokens, _, _ = wm_res.encode_states(wm_res.actor_state_encoders['reflexive'], states)
    val_res_tokens, _, _ = wm_res.encode_states(wm_res.value_state_encoder, states)

    actor_state_tokens, _ = wm_res.get_actor_state_tokens('reflexive', states)
    val_state_tokens, _ = wm_res.get_value_state_tokens(states)

    assert_close(actor_state_tokens, base_tokens + actor_res_tokens)
    assert_close(val_state_tokens, base_tokens + val_res_tokens)

    wm_sep = Agent(
        state_encoder = nn.Linear(obs_dim, dim),
        action_encoder = nn.Linear(action_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        add_reflexive_actor = True,
        actor_residual_state_encoder = False
    )

    actor_sep_tokens, _, _ = wm_sep.encode_states(wm_sep.actor_state_encoders['reflexive'], states)
    val_sep_tokens, _, _ = wm_sep.encode_states(wm_sep.value_state_encoder, states)

    actor_state_tokens, _ = wm_sep.get_actor_state_tokens('reflexive', states)
    val_state_tokens, _ = wm_sep.get_value_state_tokens(states)

    assert_close(actor_state_tokens, actor_sep_tokens)
    assert_close(val_state_tokens, val_sep_tokens)

def test_multiple_world_models():
    dim = 256
    model = Transformer(dim = dim, depth = 2, causal = True)

    agent = Agent(
        model = model,
        num_world_models = 3,
        state_encoder = nn.Linear(32, dim),
        action_encoder = nn.Linear(8, dim),
        dim_action = 8,
        transition_action_space = 'raw',
        continuous_actions = True
    )

    assert len(agent.world_models) == 3

    states = torch.randn(2, 5, 32)
    actions = torch.randn(2, 4, 8)

    loss0, _ = agent(states, actions, world_model_index = 0)
    loss1, _ = agent(states, actions, world_model_index = 1)
    loss2, _ = agent(states, actions, world_model_index = 2)

    assert exists(loss0) and exists(loss1) and exists(loss2)

    planned0 = agent.plan(states, actions, goal_state = torch.randn(2, 32), horizon = 1, world_model_index = 0)
    planned2 = agent.plan(states, actions, goal_state = torch.randn(2, 32), horizon = 1, world_model_index = 2)

    assert planned0.shape == (2, 1, 8)
    assert planned2.shape == (2, 1, 8)

    wrapper = AgentRolloutWrapper(agent = agent, world_model_index = 1)
    assert wrapper.world_model_index == 1

    with pytest.raises(AssertionError):
        agent.get_world_model(world_model_index = 5)

    with pytest.raises(AssertionError):
        AgentRolloutWrapper(agent = agent, world_model_index = 5)

@param('temporal_compression', (1, 2, 4))
def test_world_model_temporal_compression(temporal_compression):
    dim = 64
    dim_action = 8
    model = Transformer(dim = dim, depth = 2, causal = True)

    agent = Agent(
        state_encoder = nn.Linear(32, dim),
        action_encoder = nn.Linear(dim_action, dim),
        model = model,
        dim_action = dim_action,
        continuous_actions = True,
        transition_action_space = 'raw',
        temporal_compression = temporal_compression
    )

    seq_len = temporal_compression * 3 + 1
    action_len = seq_len - 1

    states = torch.randn(2, seq_len, 32)
    actions = torch.randn(2, action_len, dim_action)

    # test forward with temporal compression
    loss, losses = agent(states, actions)
    assert loss.ndim == 0
    loss.backward()

    # test plan with temporal compression
    horizon = temporal_compression * 2
    planned_actions = agent.plan(
        states,
        actions,
        goal_state = states[:, -1],
        horizon = horizon,
        pop_size = 4,
        generations = 2
    )

    assert planned_actions.shape == (2, horizon, dim_action)

@param('temporal_compression', (2, 4))
def test_compressed_lane_bounds_keep_final_chunk(temporal_compression):
    num_chunks = 4
    seq_len = num_chunks * temporal_compression + 1
    compressed_len, stop_offset = compressed_lane_bounds(seq_len, temporal_compression)
    assert (compressed_len, stop_offset) == (num_chunks, num_chunks * temporal_compression)

@param('is_vectorized_env', (False, True))
@param('diversity_skill_loss_weight', (0., 0.1))
def test_interact_with_env_with_skills(is_vectorized_env, diversity_skill_loss_weight):
    dim = 32
    num_skills = 4
    dim_skill = 16

    class ConvEncoder(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding = 1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(16, dim)
            )

        def forward(self, x):
            if x.ndim > 4:
                *batch_shape, c, h, w = x.shape
                x = x.reshape(-1, c, h, w)
                out = self.net(x)
                return out.reshape(*batch_shape, -1)

            return self.net(x)

    model = Transformer(
        dim = dim,
        depth = 2,
        heads = 4,
        dim_head = 8
    )

    agent = Agent(
        model = model,
        state_encoder = [ConvEncoder(dim), nn.Linear(4, dim)],
        action_encoder = nn.Linear(8, dim),
        dim_action = 8,
        transition_action_space = 'raw',
        continuous_actions = True,
        use_diayn = True,
        num_skills = num_skills,
        dim_skill = dim_skill,
        add_reflexive_actor = True
    )

    class MultimodalMockEnv:
        def __init__(self, is_vector = False):
            self.step_count = 0
            self.is_vector = is_vector
            if is_vector:
                self.is_vector_env = True
                self.num_envs = 2

        def reset(self):
            self.step_count = 0
            if self.is_vector:
                return [torch.randn(2, 3, 32, 32), torch.randn(2, 4)], {}
            return [torch.randn(3, 32, 32), torch.randn(4)], {}

        def step(self, action):
            self.step_count += 1
            done = self.step_count >= 10
            if self.is_vector:
                img = torch.randn(2, 3, 32, 32)
                prop = torch.randn(2, 4)
                reward = torch.ones(2)
                terminated = torch.full((2,), done)
                truncated = torch.full((2,), False)
            else:
                img = torch.randn(3, 32, 32)
                prop = torch.randn(4)
                reward = 1.0
                terminated = done
                truncated = False
            return [img, prop], reward, terminated, truncated, {}

    env = MultimodalMockEnv(is_vector = is_vectorized_env)
    opt = torch.optim.Adam(agent.skill_discriminator.parameters(), lr = 1e-3)

    # interact with env across skills

    experiences = []

    for active_skill in range(num_skills):
        exp = agent.interact_with_environment(
            env,
            actor_module = 'reflexive',
            max_steps = 10,
            skill_id = active_skill,
            diversity_skill_loss_weight = diversity_skill_loss_weight,
            return_cpu = False
        )

        assert exists(exp.skill_ids)
        assert (exp.skill_ids == active_skill).all()
        if diversity_skill_loss_weight == 0.:
            assert torch.allclose(exp.rewards, torch.full_like(exp.rewards, 1.0))

        experiences.append(exp)

    # learn on experience

    batch_states = torch.cat([e.state_latents for e in experiences], dim = 0)
    batch_actions = torch.cat([e.actions for e in experiences], dim = 0)
    batch_skill_ids = torch.cat([e.skill_ids for e in experiences], dim = 0)

    loss = agent.skill_discriminator.compute_loss(
        batch_states,
        batch_skill_ids,
        actions = batch_actions
    )

    loss.backward()
    opt.step()
    opt.zero_grad()

    # plan with a skill
    img_states = torch.randn(2, 4, 3, 32, 32)
    prop_states = torch.randn(2, 4, 4)
    actions = torch.randn(2, 3, 8)
    img_goal = torch.randn(2, 3, 32, 32)
    prop_goal = torch.randn(2, 4)

    planned_actions = agent.plan(
        [img_states, prop_states],
        actions,
        goal_state = [img_goal, prop_goal],
        horizon = 4,
        pop_size = 8,
        generations = 2,
        skill_id = 2,
        seed_with_actor = 'reflexive'
    )
    assert planned_actions.shape == (2, 4, 8)

    assert planned_actions.shape == (2, 4, 8)

    # custom goal function evaluating DIAYN intrinsic rewards via skill_discriminator
    def custom_fitness_fn(pred_state_latents, skill_discriminator):
        pop_skill_ids = torch.full((2, 8, 4), fill_value = 2, device = pred_state_latents.device)
        return skill_discriminator.compute_intrinsic_reward(pred_state_latents, pop_skill_ids).sum(dim = -1)

    planned_actions_custom = agent.plan(
        [img_states, prop_states],
        actions,
        fitness_fn = custom_fitness_fn,
        horizon = 4,
        pop_size = 8,
        generations = 2,
        skill_id = 2
    )

    assert planned_actions_custom.shape == (2, 4, 8)

    # edge case test: batched per-instance tensor skill_id in vector environment rollout
    class MultimodalBatchMockEnv:
        def __init__(self):
            self.step_count = 0
            self.num_envs = 2

        def reset(self):
            self.step_count = 0
            return [torch.randn(2, 3, 32, 32), torch.randn(2, 4)], {}

        def step(self, action):
            self.step_count += 1
            done = self.step_count >= 5
            img = torch.randn(2, 3, 32, 32)
            prop = torch.randn(2, 4)
            return [img, prop], torch.tensor([1.0, 1.0]), torch.tensor([done, done]), torch.tensor([False, False]), {}

    batch_env = MultimodalBatchMockEnv()
    tensor_skills = torch.tensor([0, 3])

    exp_batched = agent.interact_with_environment(
        batch_env,
        actor_module = 'reflexive',
        max_steps = 5,
        skill_id = tensor_skills,
        return_cpu = False
    )

    assert exists(exp_batched.skill_ids)
    assert exp_batched.skill_ids.shape == (2, 5)
    assert (exp_batched.skill_ids[0] == 0).all()
    assert (exp_batched.skill_ids[1] == 3).all()

    # multimodal observation environment rollout with DIAYN skills
    class ConvEncoder(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, 4, stride = 2, padding = 1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(16 * 16 * 16, dim)
            )

        def forward(self, x):
            if x.ndim > 4:
                shape = x.shape
                return self.net(x.reshape(-1, *shape[-3:])).reshape(*shape[:-3], -1)
            return self.net(x)

    class MultimodalMockEnv:
        def __init__(self):
            self.step_count = 0
            self.is_vector = True

        def reset(self):
            self.step_count = 0
            return (torch.randn(1, 3, 32, 32), torch.randn(1, 4)), {}

        def step(self, action):
            self.step_count += 1
            done = self.step_count >= 5
            return (torch.randn(1, 3, 32, 32), torch.randn(1, 4)), torch.tensor([1.0]), torch.tensor([done]), torch.tensor([False]), {}

    multimodal_agent = Agent(
        model = model,
        state_encoder = [ConvEncoder(dim), nn.Linear(4, dim)],
        action_encoder = nn.Linear(8, dim),
        dim_action = 8,
        transition_action_space = 'raw',
        continuous_actions = True,
        use_diayn = True,
        num_skills = num_skills,
        dim_skill = dim_skill,
        add_reflexive_actor = True
    )

    mm_env = MultimodalMockEnv()
    exp_mm = multimodal_agent.interact_with_environment(
        mm_env,
        actor_module = 'reflexive',
        max_steps = 5,
        skill_id = 2,
        return_cpu = False
    )

    assert exists(exp_mm.skill_ids)
    assert (exp_mm.skill_ids == 2).all()

    mm_loss = multimodal_agent.skill_discriminator.compute_loss(
        exp_mm.state_latents,
        exp_mm.skill_ids,
        actions = exp_mm.actions
    )
    assert not torch.isnan(mm_loss)

def test_transformer_prepend_embeds():
    model = Transformer(
        dim = 32,
        depth = 2,
        causal = True
    )

    tokens = torch.randn(2, 10, 32)
    prepend = torch.randn(2, 4, 32)

    # test without excision
    out = model(tokens, prepend_embeds = prepend, excise_prepend_embeds = False)
    assert out.shape == (2, 14, 32)

    # test with excision
    out_excised = model(tokens, prepend_embeds = prepend, excise_prepend_embeds = True)
    assert out_excised.shape == (2, 10, 32)

    # test return_hiddens with excision
    out_hiddens, hiddens = model(tokens, prepend_embeds = prepend, excise_prepend_embeds = True, return_hiddens = True)
    assert out_hiddens.shape == (2, 10, 32)
    for h in hiddens:
        assert h.shape == (2, 10, 32)

def test_risk_conditioning_e2e_rollout_and_experience():
    from x_jepa.rl import ppo_loss

    class DummyVectorEnv:
        def __init__(self, batch = 2, state_dim = 3):
            self.batch = batch
            self.state_dim = state_dim
            self.is_vector_env = True
            self.num_envs = batch

        def reset(self):
            return torch.randn(self.batch, self.state_dim), {}

        def step(self, action):
            state = torch.randn(self.batch, self.state_dim)
            reward = torch.ones(self.batch)
            terminated = torch.zeros(self.batch, dtype = torch.bool)
            truncated = torch.zeros(self.batch, dtype = torch.bool)
            return state, reward, terminated, truncated, {}

    dim = 32
    state_encoder = nn.Linear(3, dim)
    action_encoder = nn.Linear(2, dim)
    model = Transformer(dim = dim, depth = 2, dim_head = 16, heads = 2)

    agent = Agent(
        state_encoder = state_encoder,
        action_encoder = action_encoder,
        model = model,
        dim_action = 2,
        add_reflexive_actor = True,
        transition_risk_factor = 0.0,
        probabilistic_state_transition = True
    )

    env_optimistic = DummyVectorEnv()
    env_pessimistic = DummyVectorEnv()

    exp_optimistic = agent.interact_with_environment(
        env_optimistic,
        max_steps = 4,
        actor_module = 'reflexive',
        transition_risk_factor = 1.0,
        risk_entropy_bonus_weight = 1.0
    )

    exp_pessimistic = agent.interact_with_environment(
        env_pessimistic,
        max_steps = 4,
        actor_module = 'reflexive',
        transition_risk_factor = -2.0,
        risk_entropy_bonus_weight = 1.0
    )

    assert exists(exp_optimistic.base_reward)
    assert exists(exp_optimistic.transition_risk_reward)

    loss_opt, _ = ppo_loss(agent, exp_optimistic, actor_module = 'reflexive', return_breakdown = True)
    loss_pess, _ = ppo_loss(agent, exp_pessimistic, actor_module = 'reflexive', return_breakdown = True)

    (loss_opt + loss_pess).backward()

def test_risk_embedder_takes_transition_and_value_risk_separately():
    from x_jepa.value_networks import (
        TransitionRiskEmbedder, ValueRiskEmbedder, RiskEmbedder, EnsembleValue
    )

    dim = 32
    batch, seq_len = 2, 4

    # separate bin ranges - transition risk is log-odds-ish (can be negative), value
    # risk is an uncertainty std (>= 0), so the two channels scale differently

    transition_embedder = TransitionRiskEmbedder(dim)
    value_embedder = ValueRiskEmbedder(dim)

    assert transition_embedder.bin_centers.min() < 0.
    assert value_embedder.bin_centers.min() >= 0.

    risk_embedder = RiskEmbedder(dim)

    transition_risk = torch.tensor([1.0, -1.0])
    value_risk = torch.tensor([0.3, 1.5])

    transition_embed = risk_embedder.embed_transition_risk(transition_risk)
    value_embed = risk_embedder.embed_value_risk(value_risk)

    assert transition_embed.shape == (2, dim)
    assert value_embed.shape == (2, dim)

    combined = risk_embedder(transition_risk, value_risk)

    # both risks are taken into account, each through its own channel - the combined
    # embedding is exactly the sum of the separate transition and value embeddings

    assert_close(combined, transition_embed + value_embed, atol = 1e-6, rtol = 1e-6)

    # each risk alone still conditions the embedding

    assert_close(risk_embedder(transition_risk, None), transition_embed, atol = 1e-6, rtol = 1e-6)
    assert_close(risk_embedder(None, value_risk), value_embed, atol = 1e-6, rtol = 1e-6)

    # changing only the transition risk changes the embedding

    different_transition = risk_embedder(transition_risk * 0.5, value_risk)
    assert not torch.allclose(combined, different_transition, atol = 1e-6)

    # changing only the value risk changes the embedding

    different_value = risk_embedder(transition_risk, value_risk * 0.5)
    assert not torch.allclose(combined, different_value, atol = 1e-6)

    # different values for both risks produce distinct conditioning

    embeds = [
        risk_embedder(transition_risk, value_risk),
        risk_embedder(transition_risk, value_risk * 0.5),
        risk_embedder(transition_risk * 0.5, value_risk),
        risk_embedder(transition_risk * 0.5, value_risk * 0.5)
    ]

    for i in range(len(embeds)):
        for j in range(i + 1, len(embeds)):
            assert not torch.allclose(embeds[i], embeds[j], atol = 1e-6), f'embedding pair ({i}, {j}) must differ'

    # gradients flow into both embedders independently

    combined.sum().backward()
    assert exists(risk_embedder.transition_risk_embedder.net[0].weight.grad)
    assert exists(risk_embedder.value_risk_embedder.net[0].weight.grad)
    assert risk_embedder.transition_risk_embedder.net[0].weight.grad.abs().sum() > 0.
    assert risk_embedder.value_risk_embedder.net[0].weight.grad.abs().sum() > 0.

    # a value network built with the combined embedder conditions on both risks, keeps
    # separate EMA copies, and responds to different values of either risk

    tokens = torch.randn(batch, seq_len, dim)
    latents = torch.randn(batch, seq_len, dim)

    value_net = EnsembleValue(
        dim = dim,
        dim_state_latent = dim,
        num_heads = 3,
        transition_risk_factor = 0.0,
        value_risk_factor = 0.0,
        risk_embedder = risk_embedder
    )

    assert value_net.transition_risk_embedder is risk_embedder.transition_risk_embedder
    assert value_net.value_risk_embedder is risk_embedder.value_risk_embedder

    value_base = value_net(tokens, latents, transition_risk = 1.0, value_risk = 0.2)
    value_value_risk_swapped = value_net(tokens, latents, transition_risk = 1.0, value_risk = 1.4)
    value_transition_risk_swapped = value_net(tokens, latents, transition_risk = 0.5, value_risk = 0.2)

    assert value_base.shape == (batch, seq_len, 3)

    # different value risk, same transition risk
    assert not torch.allclose(value_base, value_value_risk_swapped)

    # same value risk, different transition risk
    assert not torch.allclose(value_base, value_transition_risk_swapped)

    # runtime defaults fall back to the configured factors

    assert_close(value_net(tokens, latents), value_net(tokens, latents))

    value_net.update()
    assert exists(value_net.ema_value_risk_embedder)

    value_ema = value_net.forward_ema(tokens, latents, transition_risk = 1.0, value_risk = 0.2)
    assert value_ema.shape == (batch, seq_len, 3)

def test_risk_conditioning_e2e_both_risks_separate_values():
    from x_jepa.rl import ppo_loss
    from x_jepa.value_networks import TransitionRiskEmbedder, ValueRiskEmbedder

    class DummyVectorEnv:
        def __init__(self, batch = 2, state_dim = 3):
            self.batch = batch
            self.state_dim = state_dim
            self.is_vector_env = True
            self.num_envs = batch

        def reset(self):
            return torch.randn(self.batch, self.state_dim), {}

        def step(self, action):
            state = torch.randn(self.batch, self.state_dim)
            reward = torch.ones(self.batch)
            terminated = torch.zeros(self.batch, dtype = torch.bool)
            truncated = torch.zeros(self.batch, dtype = torch.bool)
            return state, reward, terminated, truncated, {}

    dim = 32
    state_encoder = nn.Linear(3, dim)
    action_encoder = nn.Linear(2, dim)
    model = Transformer(dim = dim, depth = 2, dim_head = 16, heads = 2)

    agent = Agent(
        state_encoder = state_encoder,
        action_encoder = action_encoder,
        model = model,
        dim_action = 2,
        add_reflexive_actor = True,
        transition_risk_factor = 0.0,
        value_risk_factor = 0.0,
        probabilistic_state_transition = True
    )

    # both embedders are constructed and are separate modules

    actor = agent.actors['reflexive']
    assert isinstance(actor.transition_risk_embedder, TransitionRiskEmbedder)
    assert isinstance(actor.value_risk_embedder, ValueRiskEmbedder)
    assert actor.transition_risk_embedder is not actor.value_risk_embedder

    value_net = agent.value_network
    assert isinstance(value_net.transition_risk_embedder, TransitionRiskEmbedder)
    assert isinstance(value_net.value_risk_embedder, ValueRiskEmbedder)
    assert value_net.transition_risk_embedder is not value_net.value_risk_embedder

    # the reflexive actor responds to each risk separately - different values for either
    # risk change the action predictions

    state_latents = torch.randn(2, 4, dim)

    pred_base = actor.get_action_preds(state_latents, transition_risk = 1.0, value_risk = 0.2)
    pred_value_risk_swapped = actor.get_action_preds(state_latents, transition_risk = 1.0, value_risk = 1.5)
    pred_transition_risk_swapped = actor.get_action_preds(state_latents, transition_risk = -2.0, value_risk = 0.2)

    assert pred_base.shape == (2, 4, 4) # beta mean + concentration
    assert not torch.allclose(pred_base, pred_value_risk_swapped)
    assert not torch.allclose(pred_base, pred_transition_risk_swapped)

    # the value network responds to each risk separately

    tokens = torch.randn(2, 4, dim)
    latents = torch.randn(2, 4, dim)

    value_base = value_net(tokens, latents, transition_risk = 1.0, value_risk = 0.2)
    value_value_risk_swapped = value_net(tokens, latents, transition_risk = 1.0, value_risk = 1.5)
    value_transition_risk_swapped = value_net(tokens, latents, transition_risk = -2.0, value_risk = 0.2)

    assert not torch.allclose(value_base, value_value_risk_swapped)
    assert not torch.allclose(value_base, value_transition_risk_swapped)

    # rollout with different values for BOTH risks at once - both are recorded and both
    # affect the ppo loss

    exp_pair_a = agent.interact_with_environment(
        DummyVectorEnv(),
        max_steps = 4,
        actor_module = 'reflexive',
        transition_risk_factor = 1.0,
        value_risk_factor = 0.2,
        risk_entropy_bonus_weight = 1.0
    )

    exp_pair_b = agent.interact_with_environment(
        DummyVectorEnv(),
        max_steps = 4,
        actor_module = 'reflexive',
        transition_risk_factor = -2.0,
        value_risk_factor = 1.5,
        risk_entropy_bonus_weight = 1.0
    )

    assert exp_pair_a.transition_risk_factor == 1.0
    assert exp_pair_a.value_risk_factor == 0.2
    assert exp_pair_b.transition_risk_factor == -2.0
    assert exp_pair_b.value_risk_factor == 1.5
    assert exists(exp_pair_a.transition_risk_reward)
    assert exists(exp_pair_b.transition_risk_reward)

    loss_pair_a, _ = ppo_loss(agent, exp_pair_a, actor_module = 'reflexive', return_breakdown = True)
    loss_pair_b, _ = ppo_loss(agent, exp_pair_b, actor_module = 'reflexive', return_breakdown = True)

    # value risk flows through ppo's value-network conditioning - overriding the factor
    # with a different value changes the loss

    loss_pair_a_override = ppo_loss(agent, exp_pair_a, actor_module = 'reflexive', value_risk_factor = 1.5)

    (loss_pair_a + loss_pair_b + loss_pair_a_override).backward()

    assert not torch.allclose(loss_pair_a, loss_pair_b)
    assert not torch.allclose(loss_pair_a, loss_pair_a_override)

def test_plan_with_seed_action():
    dim = 32
    dim_action = 4
    model = Transformer(dim = dim, depth = 2, causal = True)

    agent = Agent(
        state_encoder = nn.Linear(16, dim),
        action_encoder = nn.Linear(dim_action, dim),
        model = model,
        dim_action = dim_action,
        continuous_actions = True,
        transition_action_space = 'raw'
    )

    batch, seq_len = 2, 4
    states = torch.randn(batch, seq_len, 16)
    actions = torch.randn(batch, seq_len - 1, dim_action)
    goal_state = torch.randn(batch, 16)
    horizon = 4

    seed_act = torch.randn(batch, horizon, dim_action)

    planned = agent.plan(
        states,
        actions,
        goal_state = goal_state,
        horizon = horizon,
        seed_action = seed_act,
        include_unperturbed_seed = True,
        pop_size = 8,
        generations = 2
    )

    assert planned.shape == (batch, horizon, dim_action)

    planned_no_unperturbed = agent.plan(
        states,
        actions,
        goal_state = goal_state,
        horizon = horizon,
        seed_action = seed_act,
        include_unperturbed_seed = False,
        pop_size = 8,
        generations = 2
    )

    assert planned_no_unperturbed.shape == (batch, horizon, dim_action)

def test_hierarchical_temporal_refinement_plan():
    dim = 32
    dim_action = 4
    model = Transformer(dim = dim, depth = 2, causal = True)

    agent = Agent(
        state_encoder = nn.Linear(16, dim),
        action_encoder = nn.Linear(dim_action, dim),
        model = model,
        dim_action = dim_action,
        continuous_actions = True,
        transition_action_space = 'raw',
        temporal_compression = (1, 2, 4)
    )

    batch, seq_len = 2, 5
    states = torch.randn(batch, seq_len, 16)
    actions = torch.randn(batch, seq_len - 1, dim_action)
    goal_state = torch.randn(batch, 16)
    horizon = 8  # divisible by highest compression 4

    # 4x

    actions_4x = agent.plan(
        states,
        actions,
        world_model_index = 2,
        discount_factor = 0.999,
        goal_state = goal_state,
        horizon = horizon,
        pop_size = 16,
        generations = 2
    )
    assert actions_4x.shape == (batch, horizon, dim_action)

    # 2x

    actions_2x = agent.plan(
        states,
        actions,
        world_model_index = 1,
        discount_factor = 0.99,
        seed_action = actions_4x,
        goal_state = goal_state,
        horizon = horizon,
        pop_size = 16,
        generations = 2
    )
    assert actions_2x.shape == (batch, horizon, dim_action)

    # 1x

    actions_1x = agent.plan(
        states,
        actions,
        world_model_index = 0,
        discount_factor = 0.95,
        seed_action = actions_2x,
        goal_state = goal_state,
        horizon = horizon,
        pop_size = 16,
        generations = 2
    )
    assert actions_1x.shape == (batch, horizon, dim_action)

@param('custom_reservoir', (False, True))
@param('channel_first', (False, True))
@param('use_loo', (False, True))
def test_learnable_novelty(custom_reservoir, channel_first, use_loo):
    from x_jepa.intrinsic import LearnableNovelty

    torch.manual_seed(0)

    dim_data, dim_target, batch = 8, 4, 4096
    if custom_reservoir:
        reservoir = nn.Sequential(nn.Conv1d(dim_data, 32, 3, padding = 1), nn.ELU()) if channel_first else nn.Sequential(nn.Linear(dim_data, 32), nn.ELU())
    else:
        reservoir = None

    ln = LearnableNovelty(dim_data = dim_data, reservoir = reservoir, channel_first = channel_first, use_loo = use_loo)

    if channel_first:
        data = torch.randn(64, dim_data, 64, requires_grad = True)
        w = torch.randn(dim_data, dim_target)
        structured = torch.einsum('n d l, d e -> n e l', data, w)
        noise = torch.randn(64, dim_target, 64)
        dark = torch.zeros(64, dim_target, 64)
    else:
        data = torch.randn(batch, dim_data, requires_grad = True)
        structured = data @ torch.randn(dim_data, dim_target)
        noise = torch.randn(batch, dim_target)
        dark = torch.zeros(batch, dim_target)

    structured_score, noise_score, dark_score = (ln(data, target) for target in (structured, noise, dark))

    assert structured_score > noise_score
    assert (noise_score <= dark_score) if use_loo else (noise_score > dark_score)
    assert dark_score.item() == 0.

    structured_score.backward()
    assert exists(data.grad) and torch.isfinite(data.grad).all()
    assert all(not exists(p.grad) for p in ln.reservoir.parameters())

    # float32 safety with low-precision targets
    bf16_score = ln(data.detach(), structured.detach().bfloat16())
    assert bf16_score.dtype == torch.float32 and torch.isfinite(bf16_score)

@param('use_loo', (False, True))
@param('horizon', (1, 3))
@param('stride', (1, 4))
@param('max_window', (None, 12))
def test_learnable_novelty_reward(use_loo, horizon, stride, max_window):
    from x_jepa import LearnableNovelty, LearnableNoveltyReward

    torch.manual_seed(0)

    dim, scale = 6, 4.
    novelty = LearnableNovelty(dim_data = dim, use_loo = use_loo, eta = 4.)
    novelty_reward = LearnableNoveltyReward(novelty, horizon = horizon, scale = scale, stride = stride, max_window = max_window)

    times = rearrange(torch.linspace(0., 8., 33), 'time -> time 1')
    trajectory = torch.sin(times + torch.arange(dim) * 0.5)

    # unbatched score, telescoping sum, and max_window invariance

    full_epiplexity = novelty_reward.score(trajectory)
    assert full_epiplexity.ndim == 0 and full_epiplexity > 0.

    rewards, epiplexity = novelty_reward(trajectory[:-1], trajectory[1:], return_epiplexity = True)
    assert rewards.shape == (32,) and epiplexity.ndim == 0

    if not exists(max_window):
        assert_close(epiplexity, full_epiplexity)
        assert_close(rewards.sum(), full_epiplexity / scale)
    else:
        perturbed_trajectory = cat((torch.randn(4, dim) * 10., trajectory[4:]))
        perturbed_rewards = novelty_reward(perturbed_trajectory[:-1], perturbed_trajectory[1:])
        unaffected_start = max_window + 4 + stride
        assert_close(rewards[unaffected_start:], perturbed_rewards[unaffected_start:])

        if stride == 1:
            expected_step_reward = novelty_reward.continuation_reward(trajectory[20 - max_window : 20], trajectory[20:21])
            assert_close(rewards[19], expected_step_reward)

    # batched states with variable lengths

    batch_trajectories = torch.stack((trajectory, trajectory * 0.5))
    batch_rewards, batch_epiplexities = novelty_reward(batch_trajectories, lens = tensor([33, 12]), return_epiplexity = True)
    assert batch_rewards.shape == (2, 33) and batch_epiplexities.shape == (2,)
    assert_close(batch_rewards[1, :12].sum(), novelty_reward.score(trajectory[:12] * 0.5) / scale)
    assert (batch_rewards[1, 12:] == 0.).all()

    # dones isolate episodes

    first_episode, second_episode = trajectory[:16], trajectory[16:]
    dones = torch.arange(31) == 14

    joined_rewards = novelty_reward(
        cat((first_episode[:-1], second_episode[:-1])),
        cat((first_episode[1:], second_episode[1:])),
        dones = dones
    )
    separate_rewards = cat((
        novelty_reward(first_episode[:-1], first_episode[1:]),
        novelty_reward(second_episode[:-1], second_episode[1:])
    ))
    assert_close(joined_rewards, separate_rewards)

    # continuation reward over (batch, population, horizon, dim)

    history = batch_trajectories[:, :20]
    future = torch.randn(2, 5, 6, dim)
    continuation_gain = novelty_reward.continuation_reward(history, future)
    assert continuation_gain.shape == (2, 5)

    expected_history = history[0, -max_window:] if exists(max_window) else history[0]
    expected_gain = (novelty_reward.score(cat((expected_history, future[0, 0]))) - novelty_reward.score(expected_history)) / scale
    assert_close(continuation_gain[0, 0], expected_gain)

    # short trajectories return zero

    short_trajectory = trajectory[:novelty_reward.min_len - 1]
    assert novelty_reward.score(short_trajectory).item() == 0.
    assert (novelty_reward(short_trajectory) == 0.).all()

# coin-flip network: a frequent state's bonus should collapse, a novel state's stay high
# (Lobel et al. 2023)

def test_coin_flip_network_novelty():
    from x_jepa.intrinsic import CoinFlipNetwork

    torch.manual_seed(42)

    state_dim, dim = 10, 64
    cfn = CoinFlipNetwork(
        net = nn.Sequential(nn.Linear(state_dim, 128), nn.ReLU(), nn.Linear(128, dim)),
        dim = dim
    )
    optimizer = torch.optim.Adam(cfn.parameters(), lr = 1e-3, weight_decay = 1e-4)

    state_a = torch.randn(1, state_dim)
    state_b = torch.randn(1, state_dim)

    # warm up the prior running stats
    cfn.train()
    for _ in range(100):
        cfn(torch.randn(16, state_dim))

    # overfit state A only
    cfn.train()
    for _ in range(200):
        optimizer.zero_grad()
        loss = cfn.compute_loss(state_a, coin_flips = cfn.sample_coin_flips(1))
        loss.backward()
        optimizer.step()

    cfn.eval()
    bonus_a = cfn.compute_bonus(state_a).item()
    bonus_b = cfn.compute_bonus(state_b).item()

    assert bonus_a < 0.2, f'bonus for frequent state should drop, got {bonus_a:.4f}'
    assert bonus_b > 0.5, f'bonus for novel state should stay high, got {bonus_b:.4f}'

# probabilistic value networks

def test_value_networks_shapes_and_uncertainty():
    from x_jepa.value_networks import (
        Value, EnsembleValue, DistributionalValue, MeanVarianceValue,
        create_value_network, TransitionRiskEmbedder
    )

    dim, dim_state_latent = 16, 16
    batch, seq_len = 2, 8

    tokens = torch.randn(batch, seq_len, dim)
    latents = torch.randn(batch, seq_len, dim_state_latent)

    value = Value(dim = dim, dim_state_latent = dim_state_latent)
    out = value(tokens, latents)
    assert out.shape == (batch, seq_len)

    ensemble = EnsembleValue(dim = dim, dim_state_latent = dim_state_latent, num_heads = 5)
    out = ensemble(tokens, latents)
    assert out.shape == (batch, seq_len, 5)

    mean, std = ensemble.mean_and_uncertainty(out)
    assert mean.shape == (batch, seq_len)
    assert std.shape == (batch, seq_len)
    assert ensemble.uncertainty(out).shape == (batch, seq_len)

    # ema bootstrap returns per head
    ema_out = ensemble.forward_ema(tokens, latents)
    assert ema_out.shape == (batch, seq_len, 5)

    distributional = DistributionalValue(dim = dim, dim_state_latent = dim_state_latent, num_quantiles = 16)
    out = distributional(tokens, latents)
    assert out.shape == (batch, seq_len, 16)
    assert distributional.value_at_risk(out, alpha = 0.2).shape == (batch, seq_len)

    mean_variance = MeanVarianceValue(dim = dim, dim_state_latent = dim_state_latent)
    out = mean_variance(tokens, latents)
    assert out.shape == (batch, seq_len, 2)

    mean, std = mean_variance.mean_and_uncertainty(out)
    assert mean.shape == (batch, seq_len)
    assert std.shape == (batch, seq_len)
    assert (std > 0).all()

    # factory dispatch
    for vtype, expected in [
        ('value', Value),
        ('ensemble', EnsembleValue),
        ('distributional', DistributionalValue),
        ('mean_variance', MeanVarianceValue)
    ]:
        assert isinstance(create_value_network(vtype, dim = dim, dim_state_latent = dim_state_latent), expected)

def test_value_network_losses():
    from x_jepa.value_networks import EnsembleValue, DistributionalValue, MeanVarianceValue

    dim, dim_state_latent = 16, 16
    batch, seq_len = 2, 8

    tokens = torch.randn(batch, seq_len, dim)
    latents = torch.randn(batch, seq_len, dim_state_latent)
    returns = torch.randn(batch, seq_len)

    ensemble = EnsembleValue(dim = dim, dim_state_latent = dim_state_latent, num_heads = 5)
    pred = ensemble(tokens, latents)
    loss = ensemble.compute_loss(pred, returns)
    assert loss.ndim == 0
    assert loss.item() > 0.

    # per-head returns targets
    per_head_returns = returns.unsqueeze(-1).expand(pred.shape)
    loss_per_head = ensemble.compute_loss(pred, per_head_returns)
    assert loss_per_head.ndim == 0

    # bootstrap masks produce a valid loss in training mode
    ensemble.train()
    pred_masked = ensemble(tokens, latents)
    loss_masked = ensemble.compute_loss(pred_masked, returns)
    assert loss_masked.ndim == 0
    assert not torch.isnan(loss_masked)
    ensemble.eval()

    distributional = DistributionalValue(dim = dim, dim_state_latent = dim_state_latent, num_quantiles = 16)
    pred = distributional(tokens, latents)
    loss = distributional.compute_loss(pred, returns)
    assert loss.ndim == 0
    assert loss.item() > 0.

    mean_variance = MeanVarianceValue(dim = dim, dim_state_latent = dim_state_latent)
    pred = mean_variance(tokens, latents)
    loss = mean_variance.compute_loss(pred, returns)
    assert loss.ndim == 0
    assert not torch.isnan(loss)

    # mean-variance nll prefers a low variance when returns are easy to predict
    torch.manual_seed(0)
    easy_returns = torch.zeros(batch, seq_len)
    optimizer = torch.optim.Adam(mean_variance.parameters(), lr = 1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        pred = mean_variance(tokens, latents)
        loss = mean_variance.compute_loss(pred, easy_returns)
        loss.backward()
        optimizer.step()

    pred = mean_variance(tokens, latents)
    _, std = mean_variance.mean_and_uncertainty(pred)
    assert std.mean().item() < 1.0, f'predicted std should shrink when returns are deterministic, got {std.mean().item():.4f}'

def test_calc_returns_per_statistic_bootstrap():
    from x_jepa.x_jepa import calc_returns

    batch, seq_len, num_stats = 2, 5, 4

    rewards = torch.randn(batch, seq_len)
    is_done = torch.zeros(batch, seq_len, dtype = torch.bool)
    next_values = torch.randn(batch, num_stats)
    discount = 0.9

    returns = calc_returns(rewards, is_done, next_values, discount)
    assert returns.shape == (batch, seq_len, num_stats)

    # scalar path unchanged
    returns_scalar = calc_returns(rewards, is_done, torch.randn(batch), discount)
    assert returns_scalar.shape == (batch, seq_len)

    # per-statistic returns must be the discounted-sum with the per-stat bootstrap
    expected_last = rewards[:, -1:] + discount * next_values
    assert torch.allclose(returns[:, -1], expected_last, atol = 1e-5)

    # with mask, padded entries are zeroed
    mask = torch.zeros(batch, seq_len, dtype = torch.bool)
    mask[:, :2] = True
    returns_masked = calc_returns(rewards, is_done, next_values, discount, mask = mask)
    assert returns_masked.shape == (batch, seq_len, num_stats)
    assert (returns_masked[:, 3:] == 0).all()

def test_flow_value_network():
    from x_jepa.value_networks import FlowValue

    torch.manual_seed(0)

    dim, dim_state_latent = 16, 16
    batch, seq_len = 2, 8

    flow_value = FlowValue(dim = dim, dim_state_latent = dim_state_latent, num_steps = 4, num_samples = 8)

    tokens = torch.randn(batch, seq_len, dim)
    latents = torch.randn(batch, seq_len, dim_state_latent)
    returns = torch.randn(batch, seq_len)

    pred = flow_value(tokens, latents)
    assert pred.shape == (batch, seq_len, 8)

    mean, std = flow_value.mean_and_uncertainty(pred)
    assert mean.shape == (batch, seq_len)
    assert std.shape == (batch, seq_len)

    loss = flow_value.compute_loss(pred, returns, cond = (tokens, latents))
    assert loss.ndim == 0
    assert not torch.isnan(loss)
    assert loss.item() > 0.

    # after overfitting the flow on a fixed (state, return) pair, sampling that state
    # must produce return samples centered on the target
    torch.manual_seed(1)
    state_tokens = torch.randn(2, 4, dim)
    state_latents = torch.randn(2, 4, dim_state_latent)
    target = torch.full((2, 4), 2.5)

    optimizer = torch.optim.Adam(flow_value.parameters(), lr = 1e-2)
    for _ in range(150):
        optimizer.zero_grad()
        loss = flow_value.compute_loss(None, target, cond = (state_tokens, state_latents))
        loss.backward()
        optimizer.step()

    flow_value.eval()
    with torch.no_grad():
        samples = flow_value(state_tokens, state_latents)

    mean = samples.mean(dim = -1)
    assert (mean - target).abs().mean().item() < 0.6, f'flow mean should track the target return, got {(mean - target).abs().mean().item():.3f}'

def test_flow_value_loss_is_conditioned_like_sampling():
    # the flow must be trained on the same discount / risk conditioning it is sampled with,
    # otherwise the discount embedder gets no gradient and UVFA discounts are ignored

    from x_jepa.value_networks import FlowValue

    torch.manual_seed(0)

    dim, dim_state_latent, batch = 16, 8, 64

    flow_value = FlowValue(dim = dim, dim_state_latent = dim_state_latent, discount_factor = 0.99, num_steps = 8, num_samples = 64)

    tokens = torch.randn(batch, 1, dim)
    latents = torch.randn(batch, 1, dim_state_latent)

    discount = torch.rand(batch) * 0.5 + 0.5
    loss = flow_value.compute_loss(None, torch.randn(batch, 1), cond = (tokens, latents), discount = discount)
    loss.backward()

    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in flow_value.discount_embedder.parameters())

    # learn the return of a constant reward of 1, which is 1 / (1 - gamma), for two discounts

    optimizer = torch.optim.Adam(flow_value.parameters(), lr = 3e-3)

    for _ in range(600):
        gamma = torch.where(torch.rand(batch) < 0.5, 0.5, 0.9)
        target = (1. / (1. - gamma))[:, None]
        loss = flow_value.compute_loss(None, target, cond = (tokens, latents), discount = gamma)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        means = [flow_value.mean_and_uncertainty(flow_value(tokens, latents, discount = torch.full((batch,), gamma)))[0].mean().item() for gamma in (0.5, 0.9)]

    assert abs(means[0] - 2.) < 1.
    assert abs(means[1] - 10.) < 2.

# Q-filtered actor seeding e2e - Giridhar et al. https://arxiv.org/abs/2608.21204

@param('temporal_compression', (1, 2))
@param('use_lens', (False, True))
def test_q_learning_loss(temporal_compression, use_lens):
    # the Q critic trains alone: the HL-Gauss SARSA loss over all valid steps is scalar and
    # finite, gradients reach the Q head but not the encoders or world model, and lens
    # mask out the padded tails of variable-length episodes

    dim = 64
    dim_action = 2

    agent = Agent(
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = dim_action,
        state_encoder = nn.Linear(2, dim),
        action_encoder = nn.Linear(dim_action, dim),
        action_decoder = nn.Linear(dim, dim_action),
        transition_action_space = 'local',
        continuous_actions = True,
        temporal_compression = temporal_compression
    )

    batch, seq_len = 4, 4 * temporal_compression + 1
    states = torch.randn(batch, seq_len, 2)
    actions = torch.randn(batch, seq_len - 1, dim_action).tanh()
    returns = torch.randn(batch, seq_len)

    lens = None
    if use_lens:
        lens = torch.tensor([seq_len, seq_len, 2, 1], dtype = torch.long)

    loss = agent.q_learning_loss(states, actions, returns, lens = lens)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()

    q_param = next(agent.world_model.to_q_pred.parameters())
    assert exists(q_param.grad) and q_param.grad.abs().sum() > 0.

    for p in agent.state_encoder.parameters():
        assert not exists(p.grad), 'q learning must not touch the state encoder'
    for p in agent.world_model.model.parameters():
        assert not exists(p.grad), 'q learning must not touch the world model'

@param('temporal_compression', (1, 2))
def test_q_filtered_seeding(temporal_compression):
    dim = 16
    gamma = 0.99
    goal = torch.tensor([1.0, 1.0])

    def step_env(state, action):
        next_state = (state + 0.25 * action).clamp(-1.0, 1.0)
        return next_state, -(next_state - goal).norm(dim = -1)

    def collect(n, policy):
        episodes = []
        for _ in range(n):
            state = torch.rand(2) * 2.0 - 1.0
            states, actions, rewards = [state], [], []
            for _ in range(16):
                action = policy(state)
                state, reward = step_env(state, action)
                actions.append(action); rewards.append(reward); states.append(state)
            episodes.append((torch.stack(states), torch.stack(actions), torch.stack(rewards)))
        return episodes

    def make_batches(episodes):
        states, actions, rewards = zip(*episodes)
        states = torch.stack(list(states)); actions = torch.stack(list(actions))
        rewards = [torch.cat((r, torch.zeros(1))) for r in rewards]
        dones = [torch.zeros(len(r) + 1, dtype = torch.bool) for r in rewards]
        returns = []
        for r in rewards:
            ret = torch.zeros_like(r); acc = 0.0
            for t in range(len(r) - 1, -1, -1):
                acc = r[t] + gamma * acc; ret[t] = acc
            returns.append(ret)
        return states, actions, torch.stack(rewards), torch.stack(dones), torch.stack(returns)

    def build(c):
        return Agent(
            model = Transformer(dim = dim, depth = 1, causal = True),
            dim_action = 2,
            state_encoder = nn.Linear(2, dim),
            action_encoder = nn.Linear(2, dim),
            action_decoder = nn.Linear(dim, 2),
            transition_action_space = 'local',
            continuous_actions = True,
            add_reflexive_actor = True,
            actor_loss_weights = 1.,
            discount_factor = gamma,
            temporal_compression = c
        )

    def train_wm(agent, states, actions, rewards, dones, returns):
        optimizer = torch.optim.Adam(agent.parameters(), lr = 1e-3)
        agent.train()
        lens = torch.full((32,), states.shape[1], dtype = torch.long)
        for step in range(150):
            idx = torch.randint(0, states.shape[0], (32,))
            loss, _ = agent(states[idx], actions[idx], lens = lens, returns = returns[idx], rewards = rewards[idx], dones = dones[idx], behavior_clone = False)
            loss.backward(); optimizer.step(); optimizer.zero_grad(); agent.update()
        agent.eval()

    def execute(agent, test_states, **plan_kwargs):
        torch.manual_seed(0)
        batch = test_states.shape[0]
        planned_actions = agent.plan(
            states = test_states[:, None, :],
            actions = torch.empty(batch, 0, 2),
            goal_state = goal[None],
            horizon = 8,
            seed_with_actor = 'reflexive',
            actor_temperature = 1.0,
            **plan_kwargs
        )
        state = test_states.clone()
        cumulative = torch.zeros(batch)
        for t in range(planned_actions.shape[1]):
            state, reward = step_env(state, planned_actions[:, t])
            cumulative = cumulative + reward
        return cumulative

    torch.manual_seed(0)
    good_episodes = collect(48, lambda s: ((goal - s) * 2.0 + 0.05 * torch.randn_like(s)).clamp(-1.0, 1.0))
    failure_episodes = collect(24, lambda s: torch.rand_like(s) * 2.0 - 1.0)
    g_states, g_actions, g_rewards, g_dones, g_returns = make_batches(good_episodes)
    m_states, m_actions, _, _, m_returns = make_batches(good_episodes + failure_episodes)

    agent = build(temporal_compression)
    train_wm(agent, g_states, g_actions, g_rewards, g_dones, g_returns)

    # the framework trains the Q critic end-to-end - SARSA TD bootstrap off the EMA head,
    # HL-Gauss loss, internal optimizer and EMA target updates
    agent.train_q(m_states, m_actions, m_returns, steps = 800, batch_size = 128, lr = 1e-3, discount = gamma)

    torch.manual_seed(11)
    test_states = torch.rand(12, 2) * 2.0 - 1.0

    plain = execute(agent, test_states, pop_size = 1, generations = 1)
    filtered = execute(agent, test_states, pop_size = 1, generations = 1, value_filter_samples = 16)

    plain_mean, filtered_mean = plain.mean().item(), filtered.mean().item()

    assert filtered_mean > plain_mean + 0.3, \
        f'Q-filtered seeding should beat plain actor seeding: plain {plain_mean:+.3f} vs Q {filtered_mean:+.3f}'

@param('transition_type', ('prefix', 'mlp'))
@param('use_reg', (False, True))
def test_world_model_orthogonal_subspaces(transition_type, use_reg):
    dim = 32

    state_transition = MLP(dim + 4, *((dim * 2,) * 2), dim) if transition_type == 'mlp' else None

    agent = Agent(
        state_encoder = nn.Linear(16, dim),
        action_encoder = nn.Linear(4, dim),
        model = Transformer(dim = dim, depth = 1, causal = True),
        state_transition = state_transition,
        dim_action = 4,
        continuous_actions = True,
        transition_action_space = 'raw',
        num_orthogonal_subspaces = 4,
        reg_next_state_weight = 0.1 if use_reg else 0.,
        transition_horizon = 4
    )

    states = torch.randn(2, 4, 16)
    actions = torch.randn(2, 3, 4).tanh()
    returns = torch.randn(2, 4)

    loss, _ = agent(states, actions, returns = returns)
    assert loss.ndim == 0
    loss.backward()

    # planning rollout with orthogonal subspaces

    planned = agent.plan(
        states[:, :2],
        actions[:, :1],
        horizon = 2,
        pop_size = 8,
        generations = 2,
        fitness_fn = lambda pred_state_latents: reduce(pred_state_latents, 'b p ... -> b p', 'sum')
    )
    assert planned.shape == (2, 2, 4)

def test_state_value_uvfa_discount_conditioning_e2e():
    from x_jepa import StateValue, StateSpaceHeads, state_space_fitness, n_step_returns

    torch.manual_seed(0)

    dim = 16
    state_dim = 1
    dim_action = 1

    def make_agent_and_heads():
        agent = Agent(
            model = Transformer(dim = dim, depth = 1, causal = True),
            dim_action = dim_action,
            state_encoder = MLP(state_dim, 32, dim),
            action_encoder = MLP(dim_action, 32, dim),
            transition_action_space = 'raw',
            continuous_actions = True,
            transition_horizon = 1,
            state_transition_depth = 1,
            discount_factor = 0.99
        )
        heads = StateSpaceHeads(dim, state_dim, hidden = 32, value_scale = 1.)
        return agent, heads

    # 1. assertions when StateValue is not trained with universal value function (UVFA) discount conditioning

    agent_untrained, heads_untrained = make_agent_and_heads()
    dummy_states = torch.zeros(2, 4, state_dim)
    dummy_actions = torch.zeros(2, 3, dim_action)
    dummy_returns = torch.ones(2, 4)

    fitness_untrained = state_space_fitness(
        heads_untrained.decode,
        heads_untrained.state_value,
        goal = torch.zeros(state_dim),
        value_scale = 1.,
        goal_weight = 0.
    )

    # calling StateValue / state_value or planning with discount_factor before training must assert out

    with pytest.raises(AssertionError, match = 'not trained with discount factor conditioning'):
        heads_untrained.state_value(dummy_states, discount = 0.95)

    with pytest.raises(AssertionError, match = 'not trained with discount factor conditioning'):
        agent_untrained.plan(dummy_states[:, :1], dummy_actions[:, :0], horizon = 2, pop_size = 4, generations = 1, fitness_fn = fitness_untrained, discount_factor = 0.95)

    # training WITHOUT discount factor conditioning still asserts out when any discount_factor is used at eval / plan time

    _, _, out_u = agent_untrained(dummy_states, dummy_actions, return_outputs = True)
    loss_u, _ = heads_untrained.loss(out_u['state_latents_full'], dummy_states, dummy_actions, returns = dummy_returns)
    loss_u.backward()

    assert not heads_untrained.value.has_trained_with_discount
    assert not heads_untrained.value.is_uvfa_trained
    assert heads_untrained.state_value(dummy_states).shape == (2, 4)

    for g in (0.2, 0.5, 0.95, 0.99):
        with pytest.raises(AssertionError, match = 'not trained with discount factor conditioning'):
            heads_untrained.state_value(dummy_states, discount = g)

    with pytest.raises(AssertionError, match = 'not trained with discount factor conditioning'):
        agent_untrained.plan(dummy_states[:, :1], dummy_actions[:, :0], horizon = 2, pop_size = 4, generations = 1, fitness_fn = fitness_untrained, discount_factor = 0.95)

    # training with only a SINGLE fixed discount factor (not UVFA) only allows that single discount and rejects any other discount factor

    agent_single, heads_single = make_agent_and_heads()
    fitness_single = state_space_fitness(
        heads_single.decode,
        heads_single.state_value,
        goal = torch.zeros(state_dim),
        value_scale = 1.,
        goal_weight = 0.
    )

    for _ in range(3):
        loss_s, _ = heads_single.loss(out_u['state_latents_full'].detach(), dummy_states, dummy_actions, returns = dummy_returns, discounts = 0.99)
        loss_s.backward()

    assert heads_single.value.has_trained_with_discount
    assert not heads_single.value.is_uvfa_trained
    assert heads_single.state_value(dummy_states, discount = 0.99).shape == (2, 4)

    for other_discount in (0.0, 0.2, 0.5, 0.85, 0.95, torch.tensor([0.5, 0.99])):
        with pytest.raises(AssertionError, match = 'not UVFA'):
            heads_single.state_value(dummy_states, discount = other_discount)

        with pytest.raises(AssertionError, match = 'not UVFA'):
            agent_single.plan(dummy_states[:, :1], dummy_actions[:, :0], horizon = 2, pop_size = 4, generations = 1, fitness_fn = fitness_single, discount_factor = other_discount)

    with pytest.raises(AssertionError, match = 'requires a discount factor'):
        heads_single.state_value(dummy_states)

    # 2. n_step_returns helper and StateSpaceHeads n_step integration

    lens = torch.tensor([4, 3])
    gammas_test = torch.tensor([0.9, 0.95])
    td_ret = heads_single.n_step_returns(dummy_states, dummy_returns, discounts = gammas_test, lens = lens, n_step = 2)
    assert td_ret.shape == (2, 4)
    assert float(td_ret[1, 3].item()) == 0.

    loss_nstep, _ = heads_single.loss(
        out_u['state_latents_full'].detach(),
        dummy_states,
        dummy_actions,
        returns = (gammas_test, dummy_returns),
        n_step = 2,
        lens = lens
    )
    loss_nstep.backward()
    heads_single.update()

    # 3. end-to-end UVFA training: once trained with universal VF, ANY discount factor in [0, 1] can be used
    # 1D env: left (s < 0) gives an immediate reward (0.6), right (s > 0) gives a larger
    # 6-step delayed reward (2.0 * gamma^6). Myopic gamma = 0.2 prefers left; far-sighted gamma = 0.99 prefers right.

    def true_return(s, gamma):
        s_val = s.squeeze(-1)
        left_val = 0.6 * torch.sigmoid(-5.0 * s_val)
        right_val = 2.0 * (gamma ** 6.0) * torch.sigmoid(5.0 * s_val)
        return left_val + right_val

    agent, heads = make_agent_and_heads()
    opt = torch.optim.Adam(list(agent.parameters()) + list(heads.parameters()), lr = 3e-3)

    batch_size, seq_len = 16, 5
    for _ in range(50):
        s0 = torch.rand(batch_size, 1, 1) * 1.6 - 0.8
        acts = torch.rand(batch_size, seq_len - 1, 1) * 2. - 1.
        traj = [s0]
        for t in range(seq_len - 1):
            traj.append((traj[-1] + 0.4 * acts[:, t:t + 1]).clamp(-1., 1.))
        states_b = torch.cat(traj, dim = 1)

        gammas = torch.where(torch.rand(batch_size) < 0.5, torch.full((batch_size,), 0.2), torch.full((batch_size,), 0.99))
        rets_b = true_return(states_b, gammas[:, None])
        rews_b = torch.zeros(batch_size, seq_len)
        dones_b = torch.zeros(batch_size, seq_len, dtype = torch.bool)

        wm_loss, _, outputs = agent(states_b, acts, rewards = rews_b, dones = dones_b, behavior_clone = False, return_outputs = True)
        aux_loss, _ = heads.loss(
            outputs['state_latents_full'],
            states_b,
            acts,
            returns = (gammas, rets_b),
            rewards = rews_b,
            dones = dones_b,
            world_model = agent.get_world_model(0)
        )
        (wm_loss + aux_loss).backward()
        opt.step()
        opt.zero_grad()
        agent.update()
        heads.update()

    assert heads.value.has_trained_with_discount
    assert heads.value.is_uvfa_trained

    # once UVFA-trained, ANY discount factor in [0, 1] (scalars, unseen interpolated values, per-batch tensors, per-step tensors) works

    for arbitrary_discount in (0.0, 0.12, 0.2, 0.37, 0.5, 0.68, 0.85, 0.93, 0.99, 1.0):
        pred_v = heads.state_value(dummy_states, discount = arbitrary_discount)
        assert pred_v.shape == (2, 4)

    assert heads.state_value(dummy_states, discount = torch.tensor([0.15, 0.82])).shape == (2, 4)
    assert heads.state_value(dummy_states, discount = torch.linspace(0.1, 0.95, 8).reshape(2, 4)).shape == (2, 4)

    with pytest.raises(AssertionError, match = 'requires a discount factor'):
        heads.state_value(dummy_states)

    for invalid_discount in (-0.1, 1.1):
        with pytest.raises(AssertionError, match = 'must be in \\[0, 1\\]'):
            heads.state_value(dummy_states, discount = invalid_discount)

    # verify UVFA value predictions flip preference between myopic (0.2) and far-sighted (0.99)

    probe_states = torch.tensor([[[-0.6]], [[0.6]]]) # left vs right
    v_myopic = heads.state_value(probe_states, discount = 0.2).squeeze(-1)
    v_farsighted = heads.state_value(probe_states, discount = 0.99).squeeze(-1)

    assert v_myopic[0] > v_myopic[1], f'myopic gamma=0.2 should prefer left state: {v_myopic.tolist()}'
    assert v_farsighted[1] > v_farsighted[0], f'far-sighted gamma=0.99 should prefer right state: {v_farsighted.tolist()}'

    # verify e2e rollout with interact_with_environment accepts any discount_factor and flips behavior accordingly

    class CorridorEnv:
        def __init__(self, batch = 4):
            self.batch = batch
            self.is_vector_env = True
            self.num_envs = batch
            self.state = None

        def reset(self):
            self.state = torch.zeros(self.batch, 1)
            return self.state.clone(), {}

        def step(self, action):
            action = torch.as_tensor(action, dtype = torch.float32).reshape(self.batch, 1).clamp(-1., 1.)
            self.state = (self.state + 0.4 * action).clamp(-1., 1.)
            reward = torch.zeros(self.batch)
            terminated = torch.zeros(self.batch, dtype = torch.bool)
            truncated = torch.zeros(self.batch, dtype = torch.bool)
            return self.state.clone(), reward, terminated, truncated, {}

    fitness = state_space_fitness(
        heads.decode,
        heads.state_value,
        goal = torch.zeros(state_dim),
        value_scale = 1.,
        value_weight = 1.,
        value_best_weight = 0.,
        goal_weight = 0.
    )

    # any unseen discount factor in [0, 1] (including per-env tensor) works during planning

    env_mixed = CorridorEnv(batch = 4)
    exp_mixed = agent.interact_with_environment(
        env_mixed,
        max_steps = 2,
        horizon = 1,
        plan_lookahead = 1,
        pop_size = 8,
        generations = 1,
        fitness_fn = fitness,
        discount_factor = torch.tensor([0.15, 0.45, 0.75, 0.95]),
        use_ema_for_planning = False
    )
    assert exp_mixed.states.shape[0] == 4

    env_myopic = CorridorEnv(batch = 4)
    exp_myopic = agent.interact_with_environment(
        env_myopic,
        max_steps = 3,
        horizon = 1,
        plan_lookahead = 1,
        pop_size = 8,
        generations = 1,
        fitness_fn = fitness,
        discount_factor = 0.2,
        use_ema_for_planning = False
    )

    env_farsighted = CorridorEnv(batch = 4)
    exp_farsighted = agent.interact_with_environment(
        env_farsighted,
        max_steps = 3,
        horizon = 1,
        plan_lookahead = 1,
        pop_size = 8,
        generations = 1,
        fitness_fn = fitness,
        discount_factor = 0.99,
        use_ema_for_planning = False
    )

    assert exp_myopic.discount_factor == 0.2
    assert exp_farsighted.discount_factor == 0.99
    assert env_myopic.state.mean().item() < -0.1, f'myopic rollout should move left (< -0.1), got {env_myopic.state.mean().item():.3f}'
    assert env_farsighted.state.mean().item() > 0.1, f'far-sighted rollout should move right (> 0.1), got {env_farsighted.state.mean().item():.3f}'

def test_rollout_return_discounted_rewards_and_terminal_bootstrap():
    from x_jepa import rollout_return, make_rollout_fitness
    from train_cartpole import make_fitness as make_cartpole_fitness

    b, p, h = 2, 3, 5
    gamma = 0.9

    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).view(1, 1, h).expand(b, p, h).clone()
    values = torch.full((b, p, h), 20.0)
    discounts_alive = torch.ones((b, p, h))

    # 1. no termination: sum_{k=0}^{H-1} gamma^k r_k + gamma^H V(s_H)

    ret_alive = rollout_return(rewards, discounts_alive, values, discount_factor = gamma)
    expected_alive = sum((gamma ** k) * float(k + 1) for k in range(h)) + (gamma ** h) * 20.0
    assert_close(ret_alive, torch.full((b, p), expected_alive), atol = 1e-5, rtol = 1e-5)

    # 2. termination at step 2 (c_2 = 0): step 2's own transition reward r_2 IS received,
    #    while steps 3, 4 and the final bootstrap V(s_H) are gated out to 0

    discounts_term2 = torch.ones((b, p, h))
    discounts_term2[:, :, 2] = 0.0
    ret_term2 = rollout_return(rewards, discounts_term2, values, discount_factor = gamma)
    expected_term2 = 1.0 + gamma * 2.0 + (gamma ** 2) * 3.0
    assert_close(ret_term2, torch.full((b, p), expected_term2), atol = 1e-5, rtol = 1e-5)

    # 3. termination on final step H-1: all rollout rewards 0..H-1 count, bootstrap V(s_H) does not

    discounts_term_last = torch.ones((b, p, h))
    discounts_term_last[:, :, -1] = 0.0
    ret_term_last = rollout_return(rewards, discounts_term_last, values, discount_factor = gamma)
    expected_term_last = sum((gamma ** k) * float(k + 1) for k in range(h))
    assert_close(ret_term_last, torch.full((b, p), expected_term_last), atol = 1e-5, rtol = 1e-5)

    # 4. soft continuation probabilities c_k in (0, 1)

    soft_c = torch.tensor([0.95, 0.8, 0.5, 0.2, 0.9]).view(1, 1, h).expand(b, p, h)
    ret_soft = rollout_return(rewards, soft_c, values, discount_factor = gamma)

    alive_prod = 1.0
    expected_soft = 0.0
    for k in range(h):
        expected_soft += (gamma ** k) * alive_prod * float(k + 1)
        alive_prod *= float(soft_c[0, 0, k].item())
    expected_soft += (gamma ** h) * alive_prod * 20.0
    assert_close(ret_soft, torch.full((b, p), expected_soft), atol = 1e-5, rtol = 1e-5)

    # 5. per-batch custom discount factor tensor

    batch_gammas = torch.tensor([0.5, 0.95])
    ret_batch_gamma = rollout_return(rewards, discounts_alive, values, discount_factor = batch_gammas)
    for b_idx, g_val in enumerate(batch_gammas.tolist()):
        exp_b = sum((g_val ** k) * float(k + 1) for k in range(h)) + (g_val ** h) * 20.0
        assert_close(ret_batch_gamma[b_idx], torch.full((p,), exp_b), atol = 1e-5, rtol = 1e-5)

    # 6. ensemble 4D pred_values with value_risk_factor

    ens_values = torch.stack([torch.full((b, p, h), 10.0), torch.full((b, p, h), 30.0)], dim = -1)
    ret_risk = rollout_return(rewards, discounts_alive, ens_values, discount_factor = gamma, value_risk_factor = -0.5)
    std_val = ens_values.std(dim = -1)[0, 0, -1].item()
    expected_risk = sum((gamma ** k) * float(k + 1) for k in range(h)) + (gamma ** h) * (20.0 - 0.5 * std_val)
    assert_close(ret_risk, torch.full((b, p), expected_risk), atol = 1e-5, rtol = 1e-5)

    # 7. cartpole make_fitness accounts for rollout rewards even when final step terminates

    cp_fitness = make_cartpole_fitness(gamma = gamma, use_bootstrap_value = True, bootstrap_value_weight = 1.0)
    pred_enc = torch.zeros(b, p, h, 4)
    enc_goal = torch.zeros(b, 1, 1, 4)
    # trajectory 0 dies on step 0 (c_0 = 0), trajectory 1 survives until step H-1 then dies (c_{H-1} = 0)
    disc_compare = torch.ones(b, 2, h)
    disc_compare[:, 0, 0] = 0.0
    disc_compare[:, 1, -1] = 0.0
    rew_compare = torch.ones(b, 2, h)
    val_compare = torch.full((b, 2, h), 50.0)
    cp_scores = cp_fitness(pred_enc[:, :2], enc_goal, rew_compare, disc_compare, val_compare)
    assert (cp_scores[:, 1] > cp_scores[:, 0]).all(), 'surviving H-1 steps before dying must score higher than dying on step 0'

    # 8. Agent.plan default rollout fitness and make_rollout_fitness

    agent = Agent(
        state_encoder = nn.Linear(4, 16),
        action_encoder = nn.Linear(2, 16),
        model = Transformer(dim = 16, depth = 1, causal = True),
        dim_action = 2,
        continuous_actions = True,
        transition_action_space = 'raw',
        transition_horizon = 4
    )
    planned = agent.plan(
        states = torch.randn(2, 1, 4),
        actions = torch.empty(2, 0, 2),
        horizon = 3,
        pop_size = 8,
        generations = 2,
        discount_factor = torch.tensor([0.5, 0.95])
    )
    assert planned.shape == (2, 3, 2)

    planned_custom = agent.plan(
        states = torch.randn(2, 1, 4),
        actions = torch.empty(2, 0, 2),
        horizon = 3,
        pop_size = 8,
        generations = 2,
        fitness_fn = make_rollout_fitness(discount_factor = 0.9)
    )
    assert planned_custom.shape == (2, 3, 2)

def test_terminal_transition_discount_and_reward_head_training():
    torch.manual_seed(0)
    dim = 32
    agent = Agent(
        state_encoder = MLP(2, 32, dim),
        action_encoder = MLP(1, 32, dim),
        model = Transformer(dim = dim, depth = 1, causal = True),
        dim_action = 1,
        continuous_actions = True,
        transition_action_space = 'raw',
        transition_horizon = 4
    )

    # episode of length L = 3 in a buffer of length 4 (index 2 is the terminal transition, index 3 is padding)
    batch, seq_len = 8, 4
    lens = torch.full((batch,), 3, dtype = torch.long)
    states = torch.zeros(batch, seq_len, 2)
    states[:, 0, 0] = 0.0
    states[:, 1, 0] = 0.5
    states[:, 2, 0] = 1.0 # terminal state before final action
    actions = torch.ones(batch, seq_len, 1) * 0.5

    rewards = torch.zeros(batch, seq_len)
    rewards[:, 0] = 1.0
    rewards[:, 1] = 1.0
    rewards[:, 2] = -5.0  # terminal penalty at step L - 1 = 2
    rewards[:, 3] = 999.0 # padded step (must be masked out)

    dones = torch.zeros(batch, seq_len, dtype = torch.bool)
    dones[:, 2] = True    # episode terminates at step L - 1 = 2

    opt = torch.optim.Adam(agent.parameters(), lr = 3e-3)
    for _ in range(120):
        loss, lb = agent(states, actions, lens = lens, rewards = rewards, dones = dones, behavior_clone = False)
        assert lb.discount_pred.item() > 0.
        assert lb.reward_pred.item() > 0.
        loss.backward()
        opt.step()
        opt.zero_grad()
        agent.update()

    agent.eval()
    with torch.no_grad():
        _, _, outputs = agent(states, actions, lens = lens, rewards = rewards, dones = dones, behavior_clone = False, return_outputs = True)
        state_latents = outputs['state_latents_full'][:, :3]
        wm = agent.get_world_model(0)
        pred_cont = wm.to_discount_pred((state_latents, actions[:, :3])).squeeze(-1).sigmoid()
        pred_rew = wm.to_reward_pred((state_latents, actions[:, :3])).squeeze(-1)

    assert pred_cont[:, 0].mean().item() > 0.8, f'step 0 continuation should be > 0.8, got {pred_cont[:, 0].mean().item():.3f}'
    assert pred_cont[:, 1].mean().item() > 0.8, f'step 1 continuation should be > 0.8, got {pred_cont[:, 1].mean().item():.3f}'
    assert pred_cont[:, 2].mean().item() < 0.2, f'terminal step L-1 continuation should be < 0.2, got {pred_cont[:, 2].mean().item():.3f}'
    assert (pred_rew[:, 2] - (-5.0)).abs().mean().item() < 0.5, f'terminal step L-1 reward should be near -5.0, got {pred_rew[:, 2].mean().item():.3f}'

def test_n_step_bootstrapping_and_terminal_handling():
    from x_jepa import n_step_returns

    batch, seq_len = 2, 5
    gamma = 0.9
    states = torch.zeros(batch, seq_len, 2)

    # Constant value function V(s) = 10.0 (intentionally LOWER than MC return 100.0 to verify no maximization bias)
    value_fn = lambda s, discount = None: torch.full(s.shape[:2], 10.0, device = s.device, dtype = s.dtype)

    rewards = torch.ones(batch, seq_len)
    dones = torch.zeros(batch, seq_len, dtype = torch.bool)
    dones[1, 1] = True # batch 1 terminates at step 1!

    # MC returns: batch 0 has 100 everywhere; batch 1 has 1 + 0.9 * 1 = 1.9 at step 0, 1.0 at step 1
    mc_returns = torch.full((batch, seq_len), 100.0)
    mc_returns[1, 0] = 1.9
    mc_returns[1, 1] = 1.0
    mc_returns[1, 2:] = 50.0 # post-termination steps in buffer

    td_ret = n_step_returns(
        states,
        returns = mc_returns,
        value_fn = value_fn,
        discounts = gamma,
        n_step = 2,
        rewards = rewards,
        dones = dones
    )

    # Batch 0 (no dones): at t = 0,1,2 (where t + 2 <= 4), 2-step TD return is 1 + 0.9 * 1 + 0.9^2 * 10 = 10.0 (NOT max(10, 100) = 100!)
    expected_b0_t0 = 1.0 + gamma * 1.0 + (gamma ** 2) * 10.0
    assert_close(td_ret[0, :3], torch.full((3,), expected_b0_t0), atol = 1e-5, rtol = 1e-5)

    # Batch 1 (terminates at step 1): at t = 0, n_step = 2 must NOT bootstrap V(s_2) = 10 across done at step 1!
    # Return at t = 0 must be exactly r_0 + gamma * r_1 = 1.9, and at t = 1 must be r_1 = 1.0
    assert_close(td_ret[1, 0], torch.tensor(1.9), atol = 1e-5, rtol = 1e-5)
    assert_close(td_ret[1, 1], torch.tensor(1.0), atol = 1e-5, rtol = 1e-5)

    # Telescoping path (when rewards is not passed, only returns + dones) gives the exact same result
    mc_returns_consistent = torch.tensor([
        [1.0 + gamma * 1.0 + (gamma ** 2) * 100.0, 1.0 + gamma * 100.0, 100.0, 100.0, 100.0],
        [1.9, 1.0, 50.0, 50.0, 50.0]
    ])
    td_ret_tele = n_step_returns(
        states,
        returns = mc_returns_consistent,
        value_fn = value_fn,
        discounts = gamma,
        n_step = 2,
        dones = dones
    )
    assert_close(td_ret_tele[0, 0], torch.tensor(expected_b0_t0), atol = 1e-4, rtol = 1e-4)
    assert_close(td_ret_tele[1, 0], torch.tensor(1.9), atol = 1e-5, rtol = 1e-5)
    assert_close(td_ret_tele[1, 1], torch.tensor(1.0), atol = 1e-5, rtol = 1e-5)

    # Empty lens (lens == 0 from post-episode window) produces all zeros
    td_zero_len = n_step_returns(
        states,
        returns = mc_returns,
        value_fn = value_fn,
        discounts = gamma,
        lens = torch.tensor([0, 2]),
        n_step = 2,
        rewards = rewards,
        dones = dones
    )
    assert (td_zero_len[0] == 0.).all()

@param('value_network_type', ('value', 'ensemble', 'distributional'))
@param('transition_type', ('prefix', 'mlp'))
@param('n_step', (None, 3))
def test_agent_uvfa_custom_discount_factors_e2e(value_network_type, transition_type, n_step):
    torch.manual_seed(0)
    dim = 16

    state_transition = MLP(dim + 1, *((dim * 2,) * 2), dim) if transition_type == 'mlp' else None

    agent = Agent(
        state_encoder = MLP(1, 32, dim),
        action_encoder = MLP(1, 32, dim),
        model = Transformer(dim = dim, depth = 1, causal = True),
        state_transition = state_transition,
        dim_action = 1,
        continuous_actions = True,
        transition_action_space = 'raw',
        discount_factor = (0.1, 0.99),
        add_reflexive_actor = True,
        value_network_type = value_network_type,
        num_value_heads = 3
    )

    # 6-step trajectory with reward = 1 per step and terminal step at index 5:
    # average return across steps is ~1.09 for gamma = 0.1 vs ~3.26 for gamma = 0.95

    batch_size, seq_len = 16, 6
    states = torch.zeros(batch_size, seq_len, 1)
    actions = torch.zeros(batch_size, seq_len, 1)
    rewards = torch.ones(batch_size, seq_len)
    dones = torch.zeros(batch_size, seq_len, dtype = torch.bool)
    dones[:, -1] = True

    opt = torch.optim.Adam(agent.parameters(), lr = 5e-3)
    for step in range(40):
        custom_g = None if (step % 2 == 0) else torch.where(torch.rand(batch_size) < 0.5, 0.1, 0.95)
        loss, lb = agent(states, actions, rewards = rewards, dones = dones, discounts = custom_g, n_step = n_step)
        assert lb.value.item() > 0.
        loss.backward()
        opt.step()
        opt.zero_grad()
        agent.update()

    agent.eval()
    probe_2d = torch.zeros(2, 1)
    probe_3d = torch.zeros(2, 3, 1)

    v_low = agent.predict_value(probe_2d, discount = 0.1)
    v_high, std_high = agent.predict_value(probe_2d, discount = 0.95, return_uncertainty = True)
    v_batch = agent.predict_value(probe_3d, discount = torch.tensor([0.1, 0.95]))

    assert v_low.shape == (2,) and v_high.shape == (2,) and v_batch.shape == (2, 3)
    if value_network_type != 'value':
        assert exists(std_high) and std_high.shape == (2,)
    assert v_high.mean().item() > v_low.mean().item() + 1.2
    assert v_batch[1, 0].item() > v_batch[0, 0].item() + 1.2

    # CEM planning (discounted rollout rewards + terminal-gated discounted bootstrap value)

    for discount in (0.8, torch.tensor([0.2, 0.95])):
        planned = agent.plan(
            states = probe_3d[:, :1],
            actions = torch.empty(2, 0, 1),
            horizon = 2,
            pop_size = 8,
            generations = 2,
            seed_with_actor = 'reflexive',
            discount_factor = discount
        )
        assert planned.shape == (2, 2, 1)


@param('transition_action_space', ('local', 'global'))
def test_discrete_cem_planning_on_manifold(transition_action_space):
    dim, num_actions, horizon = 32, 6, 6

    agent = Agent(
        state_encoder = nn.Linear(8, dim),
        action_encoder = nn.Embedding(num_actions, dim),
        action_decoder = nn.Linear(16, num_actions),
        model = Transformer(dim = dim, depth = 1, causal = True),
        dim_action = num_actions,
        dim_action_latent = 16,
        continuous_actions = False,
        transition_action_space = transition_action_space,
        add_reflexive_actor = True
    )

    states = torch.randn(4, 1, 8)
    actions = torch.empty(4, 0, num_actions)
    target_seq = tensor([
        [0, 2, 5, 1, 4, 3],
        [3, 1, 4, 0, 2, 5],
        [5, 3, 0, 2, 1, 4],
        [2, 4, 1, 5, 3, 0]
    ])

    # validate multi-generation categorical CEM converges on non-repeating targets
    # (6^6 = 46,656 sequences, action repeat disabled)

    if transition_action_space == 'local':
        all_action_latents = agent.to_action_latent(agent.encode_actions(torch.arange(num_actions))).detach()

        def sequence_fitness(actions):
            picked = torch.cdist(actions, all_action_latents).argmin(dim = -1)
            return (picked == rearrange(target_seq, 'b h -> b 1 h')).float().sum(dim = -1)

        planned_gen1 = agent.plan(
            states = states,
            actions = actions,
            fitness_fn = sequence_fitness,
            horizon = horizon,
            pop_size = 64,
            generations = 1,
            discrete_cem = True
        )

        planned = agent.plan(
            states = states,
            actions = actions,
            fitness_fn = sequence_fitness,
            horizon = horizon,
            pop_size = 64,
            generations = 8,
            elite_frac = 0.25,
            cem_ema_decay = 0.7,
            discrete_cem = True
        )

        assert planned.shape == (4, horizon) and planned.dtype == torch.long
        assert (planned == target_seq).float().mean() > (planned_gen1 == target_seq).float().mean()
        assert torch.equal(planned, target_seq)

    # prior probabilities, action-repeat exploration, reflexive actor seeding, and 1D discrete TTA

    prior = torch.randn(4, num_actions).softmax(dim = -1)

    planned_prior = agent.plan(
        states = states,
        actions = actions,
        fitness_fn = lambda actions: actions.sum(dim = (-2, -1)),
        horizon = 4,
        pop_size = 24,
        generations = 2,
        discrete_cem = True,
        discrete_prior_probs = prior,
        discrete_action_repeat_frac = 0.25
    )
    assert planned_prior.shape == (4, 4) and planned_prior.dtype == torch.long

    planned_actor = agent.plan(
        states = states,
        actions = actions,
        fitness_fn = lambda actions: actions.sum(dim = (-2, -1)),
        horizon = 4,
        pop_size = 16,
        generations = 2,
        discrete_cem = True,
        seed_with_actor = 'reflexive'
    )
    assert planned_actor.shape == (4, 4) and planned_actor.dtype == torch.long

    with agent.test_time_adapter(lora_last_swiglu_ffn = True, lora_rank = 4) as adapter:
        loss = adapter.observe(
            step = 0,
            state = states[:, 0],
            action = tensor([1, 2, 3, 4]),
            next_state = states[:, 0]
        )
        assert torch.isfinite(loss)


def test_discrete_cem_plans_optimal_actions_in_world_model():
    from x_jepa.x_jepa import calc_returns

    dim, num_actions, best_action = 16, 4, 2

    agent = Agent(
        state_encoder = nn.Linear(num_actions, dim),
        action_encoder = nn.Embedding(num_actions, dim),
        action_decoder = nn.Linear(8, num_actions),
        model = Transformer(dim = dim, depth = 1, causal = True),
        dim_action = num_actions,
        dim_action_latent = 8,
        continuous_actions = False,
        transition_action_space = 'local',
        reward_pred_loss_weight = 4.,
        discount_pred_loss_weight = 1.,
        value_loss_weight = 1.,
        discount_factor = 0.9
    )

    opt = torch.optim.Adam(agent.parameters(), lr = 1e-2)

    for _ in range(80):
        acts = torch.randint(0, num_actions, (16, 5))
        state = torch.randn(16, num_actions) * 0.2
        state_seq = [state]

        for t in range(4):
            state = 0.5 * state + F.one_hot(acts[:, t], num_actions).float()
            state_seq.append(state)

        states = torch.stack(state_seq, dim = 1)
        rewards = torch.where(acts == best_action, 1., -1.)
        dones = torch.zeros_like(rewards)
        returns = calc_returns(rewards, dones.bool(), torch.zeros(16), 0.9)

        loss, _ = agent(states, acts, rewards = rewards, dones = dones, returns = returns)
        opt.zero_grad()
        loss.backward()
        opt.step()
        agent.update()

    agent.eval()

    start_states = torch.randn(4, 1, num_actions) * 0.2
    empty_actions = torch.empty(4, 0, num_actions)

    planned = agent.plan(
        states = start_states,
        actions = empty_actions,
        horizon = 3,
        pop_size = 32,
        generations = 5,
        discrete_cem = True
    )

    assert planned.shape == (4, 3) and planned.dtype == torch.long
    assert (planned[:, 0] == best_action).all()
    assert (planned == best_action).float().mean() >= 0.8


def test_learnability_gate_noisy_tv():
    from x_jepa import LearnableNovelty, LearnableNoveltyReward
    from x_jepa.intrinsic import CoinFlipNetwork

    dim = 8

    novelty = LearnableNovelty(
        dim_data = dim,
        mlp_reservoir_dim = 48,
        mlp_reservoir_layers = 3,
        ridge_penalty = 0.1,
        target_scale = 0.08,
        eta = 10.,
        use_loo = True
    )

    assert novelty(torch.randn(2, dim), torch.randn(2, dim)).item() == 0.

    gate_mod = LearnableNoveltyReward(novelty, horizon = 1, clamp_min = None)

    t = torch.linspace(0., 8., 49).unsqueeze(-1)
    seq_struct = torch.sin(t * torch.arange(1, dim + 1, dtype = torch.float32) * 0.35) * 0.5
    seq_static = seq_struct[:1].repeat(49, 1)
    seq_tv_full = torch.randn(49, dim) * 4.
    seq_tv_corner = seq_struct[:1].repeat(49, 1)
    seq_tv_corner[:, dim // 2:] = torch.randn(49, dim - dim // 2) * 4.

    windows = torch.stack((seq_struct, seq_static, seq_tv_full, seq_tv_corner))
    g_struct, g_static, g_tv_full, g_tv_corner = gate_mod.learnability_gate(windows).tolist()

    assert g_struct == 1.
    assert g_static == 0. and g_tv_full == 0. and g_tv_corner == 0.
    assert gate_mod.learnability_gate(windows, saturation = 0.).tolist() == [1., 0., 0., 0.]

    cf = CoinFlipNetwork(net = nn.Linear(dim, dim), dim = dim)
    assert cf.compute_bonus(torch.randn(2, 5, dim)).shape == (2, 5)

def sigreg_ddp_worker(rank, world_size, store_path):
    dist.init_process_group(
        'gloo',
        store = dist.FileStore(store_path, world_size),
        rank = rank,
        world_size = world_size
    )

    try:
        for splits in ((4, 4), (5, 3), (8, 0), (0, 0)):
            torch.manual_seed(0)
            x_full = torch.randn(3, sum(splits), 16)
            net = nn.Linear(16, 16)
            ref = deepcopy(net)

            ddp = DDP(net)
            x_local = x_full.split(splits, dim = 1)[rank]

            # distinct seeds per rank verify projection broadcast

            torch.manual_seed(1234 + rank * 777)
            loss = sigreg_loss(ddp(x_local), num_slices = 32, flatten = False)
            loss.backward()

            if rank == 0:
                torch.manual_seed(1234)
                ref_loss = sigreg_loss(ref(x_full), num_slices = 32, flatten = False, distributed = False)
                ref_loss.backward()

                assert_close(loss, ref_loss, atol = 1e-5, rtol = 1e-4)
                assert_close(net.weight.grad, ref.weight.grad, atol = 1e-5, rtol = 1e-4)
                assert_close(net.bias.grad, ref.bias.grad, atol = 1e-5, rtol = 1e-4)
    finally:
        dist.destroy_process_group()

def test_sigreg_distributed(tmp_path):
    mp.spawn(sigreg_ddp_worker, args = (2, str(tmp_path / 'store')), nprocs = 2, join = True)

def test_levjepa_sigreg_and_projector():
    # dtypes, per-view flatten, empty guard

    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        x = torch.randn(3, 6, 16, dtype = dtype)
        assert torch.isfinite(sigreg_loss(x, num_slices = 32, flatten = False))
        assert torch.isfinite(visreg_loss(x, num_slices = 32, flatten = False))

    assert sigreg_loss(torch.empty(0, 16), num_slices = 16).item() == 0.
    assert visreg_loss(torch.empty(0, 16), num_slices = 16).item() == 0.

    # projector norms and view alignment

    encoder = nn.Linear(12, 24)
    x = torch.randn(4, 12) * 5.

    projector_configs = [
        (dict(), nn.Linear, nn.BatchNorm1d),
        (dict(use_batch_norm = False), nn.Linear, nn.RMSNorm),
        (dict(use_batch_norm = False, norm_fn = nn.LayerNorm, use_weight_standardization = True), WeightStandardizedLinear, nn.LayerNorm),
        (dict(use_batch_norm = False, norm_fn = lambda d: nn.GroupNorm(4, d), use_weight_standardization = True), WeightStandardizedLinear, nn.GroupNorm)
    ]

    for kwargs, linear_cls, norm_cls in projector_configs:
        ssl = LeVJEPA(
            encoder,
            dim = 24,
            projection_hidden = 48,
            projection_dim = 16,
            num_target_aug_views = 2,
            drop_ratio = 0.,
            reg_loss_kwargs = dict(num_slices = 32),
            **kwargs
        )

        assert isinstance(ssl.projector[0], linear_cls)
        assert isinstance(ssl.projector[1], norm_cls)

        total, breakdown = ssl(x, return_loss_breakdown = True)
        assert_close(total, breakdown.invariance_loss + breakdown.sigreg_loss)

        if not kwargs.get('use_batch_norm', True):
            assert breakdown.invariance_loss.item() < 1e-10

        total.backward()

    # invariance loss excludes source self-comparison

    shifted = LeVJEPA(
        encoder,
        dim = 24,
        augment_tgt = lambda t: t + 2.,
        projection_hidden = 48,
        projection_dim = 16,
        drop_ratio = 0.,
        use_batch_norm = False,
        reg_loss_kwargs = dict(num_slices = 32)
    )

    _, breakdown = shifted(x, return_loss_breakdown = True)

    with torch.no_grad():
        expected = F.mse_loss(shifted.projector(encoder(x + 2.)), shifted.projector(encoder(x)))
        assert_close(breakdown.invariance_loss, expected, atol = 1e-5, rtol = 1e-4)

@param('reg_type', ('sigreg', 'visreg'))
def test_perception_ssl_e2e(reg_type):
    torch.manual_seed(0)
    dim = 32
    reg = SigReg(num_slices = 32) if reg_type == 'sigreg' else VISReg(num_slices = 32)

    class VideoEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = dim
            self.proj = nn.Linear(48, dim)
            self.cls = nn.Parameter(torch.randn(dim))
            self.drop_ratios = []

        def forward(self, video, drop_ratio = None):
            self.drop_ratios.append(drop_ratio)

            is_single_frame = is_shape(video, 'b c h w')
            if is_single_frame:
                video = rearrange(video, 'b c h w -> b 1 c h w')

            batch = size(video, '[b] ...')
            frames = size(video, 'b [t] ...')

            patches = rearrange(video, 'b t c (hp p1) (wp p2) -> b (t hp wp) (c p1 p2)', p1 = 4, p2 = 4)
            tokens = self.proj(patches)

            if exists(drop_ratio) and drop_ratio > 0.:
                num_keep = max(1, int(round(size(tokens, 'b [n] d') * (1. - drop_ratio))))
                return self.cls.expand(batch, -1) + tokens[:, :num_keep].mean(dim = 1)

            out = reduce(tokens, 'b (t p) d -> b t d', 'mean', t = frames)
            return rearrange(out, 'b 1 d -> b d') if is_single_frame else out

    # single-modality: pretrain -> masked joint train -> plan

    state_encoder = nn.Linear(8, dim)
    action_encoder = nn.Linear(3, dim)

    agent = Agent(
        state_encoder = state_encoder,
        action_encoder = action_encoder,
        model = Transformer(dim = dim, depth = 1, causal = True),
        dim_action = 3,
        reg = reg,
        perception_ssl_kwargs = dict(
            augment_tgt = lambda x: x + 0.2 * torch.randn_like(x),
            num_target_aug_views = 2,
            projection_hidden = 64,
            projection_dim = 16,
            use_batch_norm = False,
            norm_fn = nn.LayerNorm,
            use_weight_standardization = True
        )
    )

    states = torch.randn(2, 6, 8, requires_grad = True)
    actions = torch.randn(2, 5, 3).tanh()
    lens = torch.tensor([6, 3])

    ssl_loss, _ = agent.compute_perception_ssl(states)
    ssl_loss.backward()
    assert exists(state_encoder.weight.grad) and state_encoder.weight.grad.abs().sum() > 0.
    assert not exists(action_encoder.weight.grad)

    agent.zero_grad()
    states.grad = None
    _, losses = agent(states, actions, lens = lens)
    losses.perception_ssl.backward()
    assert states.grad[1, 3:].abs().sum() == 0.
    assert states.grad[1, :3].abs().sum() > 0.

    agent.zero_grad()
    total, _ = agent(states.detach(), actions, lens = lens)
    total.backward()
    agent.update()

    planned = agent.plan(
        states.detach()[:, :2],
        actions[:, :1],
        goal_state = states.detach()[:, -1],
        horizon = 2,
        generations = 2,
        pop_size = 16
    )
    assert planned.shape == (2, 2, 3)

    # multimodal stereo + differing resolutions + eval drop_ratio + plan

    video_encoder = VideoEncoder()

    multimodal_agent = Agent(
        state_encoder = [video_encoder, nn.Linear(5, dim), nn.Linear(6, dim)],
        action_encoder = nn.Linear(4, dim),
        model = Transformer(dim = dim, depth = 1, causal = True),
        dim_action = 4,
        num_sensory_views = (2, 1, 1),
        cross_sensory_align_pairs = [(0, 1), (0, 2)],
        cross_sensory_align_sigreg_weight = 0.06,
        reg = reg,
        perception_ssl = [
            LeVJEPA(
                dim = dim,
                augment_tgt = lambda v: v[..., :8, :8] + 0.1 * torch.randn_like(v[..., :8, :8]),
                num_target_aug_views = 2,
                projection_hidden = 64,
                projection_dim = 16,
                drop_ratio = 0.75
            ),
            LeVJEPA(
                dim = dim,
                augment_tgt = lambda x: x + 0.1 * torch.randn_like(x),
                num_target_aug_views = 2,
                projection_hidden = 64,
                projection_dim = 16,
                use_batch_norm = False
            ),
            None
        ]
    )

    multimodal_states = (
        (torch.randn(2, 4, 3, 16, 16), torch.randn(2, 4, 3, 16, 16)),
        torch.randn(2, 4, 5),
        torch.randn(2, 4, 6)
    )
    multimodal_actions = torch.randn(2, 3, 4).tanh()

    multimodal_agent.eval()
    video_encoder.drop_ratios.clear()
    val_loss, _ = multimodal_agent.compute_perception_ssl(multimodal_states)
    assert torch.isfinite(val_loss) and video_encoder.drop_ratios == [0.75, 0.75]

    multimodal_agent.train()
    total, losses = multimodal_agent(multimodal_states, multimodal_actions, lens = torch.tensor([4, 3]))
    assert torch.isfinite(total) and len(losses.perception_ssl_breakdown) == 2
    total.backward()
    multimodal_agent.update()

    goal_state = (
        (multimodal_states[0][0][:, -1], multimodal_states[0][1][:, -1]),
        multimodal_states[1][:, -1],
        multimodal_states[2][:, -1]
    )
    prefix_states = (
        (multimodal_states[0][0][:, :2], multimodal_states[0][1][:, :2]),
        multimodal_states[1][:, :2],
        multimodal_states[2][:, :2]
    )

    planned = multimodal_agent.plan(
        prefix_states,
        multimodal_actions[:, :1],
        goal_state = goal_state,
        horizon = 2,
        generations = 2,
        pop_size = 16
    )
    assert planned.shape == (2, 2, 4) and torch.isfinite(planned).all()
