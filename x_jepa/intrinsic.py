from __future__ import annotations

from copy import deepcopy
import math
from math import sqrt

import torch
from torch import nn, is_tensor, cat, stack, einsum
import torch.nn.functional as F
from torch.nn import Module, Linear, LayerNorm, Sequential
from torch.linalg import qr, solve_triangular, svdvals

from torch_einops_utils import z_score, pack_with_inverse
from torch_einops_utils.device import module_device
from torch_einops_utils.shape import shape, size, assert_shape

import einx
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from x_mlps_pytorch import MLP

# functions

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def divisible_by(num, den):
    return (num % den) == 0

def l2norm(t, dim = -1):
    return F.normalize(t, p = 2, dim = dim)

def safe_div(num, den, eps = 1e-4):
    return einx.divide('... d, ... -> ... d', num, den.clamp(min = eps))

def logdet_epiplexity(t, scale = 1.):
    return (0.5 * torch.log1p(scale * svdvals(t).square()) / math.log(2.)).sum(dim = -1)

# Yanbo Zhang and Michael Levin - https://arxiv.org/abs/2607.18433

class LearnableNovelty(Module):
    def __init__(
        self,
        *,
        dim_data,
        dim_target = None,
        reservoir: Module | None = None,
        mlp_reservoir_dim = 32,
        mlp_reservoir_layers = 4,
        mlp_reservoir_activation: Module | None = None,
        ridge_penalty = 0.03,
        target_scale = 1.,
        eta = 1., # scale on singular values
        channel_first = False,
        use_loo = False
    ):
        super().__init__()

        self.has_custom_reservoir = exists(reservoir)

        if not self.has_custom_reservoir:
            assert mlp_reservoir_layers > 1

            dim = mlp_reservoir_dim
            act = mlp_reservoir_activation if exists(mlp_reservoir_activation) else nn.ELU()

            reservoir = Sequential(
                Linear(dim_data, dim),
                LayerNorm(dim, elementwise_affine = False),
                deepcopy(act),
                *[Sequential(Linear(dim, dim), LayerNorm(dim, elementwise_affine = False), deepcopy(act)) for _ in range(mlp_reservoir_layers - 2)],
                Linear(dim, dim)
            )

        self.reservoir = reservoir
        self.reservoir.requires_grad_(False)

        # fold spatial axes into samples

        self.to_samples = Rearrange('n d ... -> (n ...) d' if channel_first else '... d -> (...) d')

        # the target scale, divided by in denominator

        self.target_scale = target_scale

        # ridge penalty

        self.ridge_penalty = ridge_penalty

        # singular value scale

        self.eta = eta

        # leave-one-out predictive information gain

        self.use_loo = use_loo

    def forward(
        self,
        data,
        targets,
        z_score_eps = 1e-6
    ):
        eta, target_scale = self.eta, self.target_scale

        self.reservoir.eval()
        reservoir_out = self.to_samples(self.reservoir(data)) if self.has_custom_reservoir else self.reservoir(self.to_samples(data))
        targets = self.to_samples(targets)

        reservoir_out, targets = reservoir_out.float(), targets.float()

        num_samples, dim = reservoir_out.shape
        if num_samples < 3:
            return reservoir_out.new_tensor(0.)

        # H in paper

        H = z_score(reservoir_out, dim = 0, eps = z_score_eps) * (dim ** -0.5)

        # target

        Y = (targets - targets.mean(dim = 0, keepdim = True)) / target_scale

        # following Appendix E for differentiable ridge solve

        # eq (21)

        I = torch.eye(dim, device = H.device, dtype = H.dtype)
        H_aug = cat((H, I * sqrt(self.ridge_penalty)))

        # eq (22)

        Q, R = qr(H_aug)
        Q = Q[:num_samples]
        rhs = einsum('n d, n e -> d e', Q, Y)

        if self.use_loo:
            # leave-one-out predictive information gain
            # undo each sample's self-leverage and batch mean to get held-out residuals

            residuals = Y - einsum('n d, d e -> n e', Q, rhs)
            error_scale = 1. - Q.square().sum(dim = -1) - 1. / num_samples
            loo_residuals = safe_div(residuals, error_scale)

            # bits saved on held-out samples

            total, loo = logdet_epiplexity(stack((Y, loo_residuals)), eta / num_samples)
            return total - loo
        else:
            # linear readout being solved for, eq (9) in paper

            W = solve_triangular(R, rhs, upper = True)
            return logdet_epiplexity(W, eta)

# trajectory reward wrapper for LearnableNovelty
# forms per-step intrinsic rewards as marginal epiplexity gain over growing prefixes

def window_pairs(states, horizon = 1):
    windows = states.unfold(-2, horizon + 1, 1)
    return windows[..., 0], rearrange(windows[..., 1:], '... dim horizon -> ... (horizon dim)')

def episode_spans(length, dones = None):
    if length <= 0:
        return []

    if not exists(dones):
        return [(0, length)]

    ends = (torch.where(dones[:length])[0] + 1).tolist()
    if not ends or ends[-1] < length:
        ends.append(length)

    return list(zip([0, *ends[:-1]], ends))

class LearnableNoveltyReward(Module):
    def __init__(
        self,
        novelty: LearnableNovelty,
        *,
        horizon = 1,
        scale = 1.,
        stride = 1,
        max_window: int | None = None,
        clamp_min: float | None = 0.,
        z_score_eps = 1e-6
    ):
        super().__init__()
        assert horizon >= 1 and stride >= 1 and scale > 0.

        self.novelty = novelty
        self.novelty.eval()

        self.horizon = horizon
        self.scale = scale
        self.stride = stride
        self.max_window = max_window
        self.clamp_min = clamp_min
        self.z_score_eps = z_score_eps

        assert not exists(max_window) or max_window >= self.min_len

        self._batched_score = torch.vmap(self._score_single)

    @property
    def min_len(self):
        return self.horizon + 2

    @property
    def device(self):
        return default(module_device(self.novelty), torch.device('cpu'))

    def _score_single(self, data, targets):
        return self.novelty(data, targets, z_score_eps = self.z_score_eps)

    @torch.no_grad()
    def score(self, trajectories):
        orig_device = trajectories.device

        if size(trajectories, '... [time] dim') < self.min_len:
            batch_shape = tuple(shape(trajectories, '[...] time dim'))
            return trajectories.new_zeros(batch_shape, dtype = torch.float32)

        packed, inverse_pack = pack_with_inverse(trajectories.detach().to(self.device, torch.float32), '* time dim')
        data, targets = window_pairs(packed, self.horizon)

        if size(packed, '[batch] time dim') == 1:
            scores = rearrange(self._score_single(data[0], targets[0]), '-> 1')
        else:
            scores = self._batched_score(data, targets)

        if exists(self.clamp_min):
            scores = scores.clamp(min = self.clamp_min)

        scores = torch.nan_to_num(scores, nan = 0., posinf = 0., neginf = 0.)
        return inverse_pack(scores, '*').to(orig_device)

    @torch.no_grad()
    def learnability_gate(
        self,
        trajectories,
        *,
        threshold = 0.15,
        saturation = 0.15
    ):
        assert saturation >= 0.
        assert not exists(self.clamp_min) or threshold >= self.clamp_min, 'threshold cannot be below clamp_min'

        scores = self.score(trajectories)

        if saturation == 0.:
            return (scores > threshold).float()

        return ((scores - threshold) / saturation).clamp(0., 1.)

    @torch.no_grad()
    def continuation_reward(self, history, future):
        history_batch = tuple(shape(history, '[...] time dim'))
        future_batch = tuple(shape(future, '[...] time dim'))
        assert future_batch[:len(history_batch)] == history_batch

        if exists(self.max_window):
            history = history[..., -self.max_window:, :]

        base_score = self.score(history)

        for extra_size in future_batch[len(history_batch):]:
            history = repeat(history, '... time dim -> ... extra time dim', extra = extra_size)
            base_score = rearrange(base_score, '... -> ... 1')

        combined = cat((history, future), dim = -2)
        return (self.score(combined) - base_score) / self.scale

    def _segment_rewards(self, trajectory):
        num_states = size(trajectory, '[time] dim')
        num_steps = num_states - 1
        rewards = trajectory.new_zeros(num_steps)

        if num_states < self.min_len:
            return rewards, 0.

        first = min(self.horizon + self.stride, num_steps)
        eval_steps = [*range(first, num_steps, self.stride), num_steps]
        prev_step, prev_score = self.horizon, 0.

        for step in eval_steps:
            left = max(0, prev_step + 1 - self.max_window) if exists(self.max_window) else 0
            before = prev_score if left == 0 else self.score(trajectory[left : prev_step + 1]).item()
            after = self.score(trajectory[left : step + 1]).item()

            rewards[prev_step:step] = (after - before) / (self.scale * (step - prev_step))
            prev_step, prev_score = step, after

        return rewards, prev_score

    @torch.no_grad()
    def forward(
        self,
        states,
        next_states = None,
        *,
        lens = None,
        dones = None,
        return_epiplexity = False
    ):
        orig_device = states.device
        has_next = exists(next_states)
        offset = 0 if has_next else 1

        states, inverse_pack = pack_with_inverse(states.detach().to(self.device, torch.float32), '* time dim')
        batch, max_steps = shape(states, '[batch time] dim')

        if has_next:
            next_states, _ = pack_with_inverse(next_states.detach().to(self.device, torch.float32), '* time dim')
            assert_shape([(states, 'batch time dim'), (next_states, 'batch time dim')])

        lens = rearrange(torch.as_tensor(lens), '... -> (...)').clamp(0, max_steps).tolist() if exists(lens) else [max_steps] * batch
        assert len(lens) == batch

        if exists(dones):
            dones, _ = pack_with_inverse(torch.as_tensor(dones, dtype = torch.bool, device = 'cpu'), '* time')
            assert_shape([(states, 'batch time dim'), (dones, 'batch time')])

        rewards = states.new_zeros(batch, max_steps)
        epiplexities = states.new_zeros(batch)

        for batch_index, episode_len in enumerate(lens):
            row_dones = dones[batch_index] if exists(dones) else None
            segment_epiplexities = []

            for start, end in episode_spans(episode_len, row_dones):
                trajectory = states[batch_index, start:end]
                if has_next:
                    trajectory = cat((trajectory, next_states[batch_index, end - 1 : end]))

                segment_rewards, segment_epiplexity = self._segment_rewards(trajectory)
                rewards[batch_index, start + offset : end] = segment_rewards
                segment_epiplexities.append(segment_epiplexity)

            if segment_epiplexities:
                epiplexities[batch_index] = sum(segment_epiplexities) / len(segment_epiplexities)

        rewards = inverse_pack(rewards, '* time').to(orig_device)

        if not return_epiplexity:
            return rewards

        return rewards, inverse_pack(epiplexities, '*').to(orig_device)

# Sam Lobel et al. https://arxiv.org/abs/2306.03186
# learns f(s) predicting a rademacher vector c(s) such that ||f(s)|| ~ 1/sqrt(N(s)),
# giving the pseudocount bonus B(s) = sqrt(||f(s)||^2 / d)

class CoinFlipNetwork(Module):
    def __init__(
        self,
        net: Module,
        dim: int,
        use_prior = True,
        prior_decay = 0.99,
        accepts_actions = False,
        eps = 1e-8
    ):
        super().__init__()
        self.net = net
        self.dim = dim
        self.use_prior = use_prior
        self.prior_decay = prior_decay
        self.accepts_actions = accepts_actions
        self.eps = eps

        # running stats of the prior output, for z-scoring (section 3.5.2)
        self.register_buffer('prior_mean', torch.zeros(dim))
        self.register_buffer('prior_var', torch.ones(dim))

        # stored (state, coin-flip) pairs, reused across updates
        self.register_buffer('stored_inputs', torch.empty(0, dim), persistent = False)
        self.register_buffer('stored_flips', torch.empty(0, dim), persistent = False)

        if use_prior:
            self.prior_net = deepcopy(net)
            self.prior_net.requires_grad_(False)

    def reset(self):
        self.prior_mean.zero_()
        self.prior_var.fill_(1.)
        self.stored_inputs = torch.empty(0, self.dim, device = self.stored_inputs.device)
        self.stored_flips = torch.empty(0, self.dim, device = self.stored_flips.device)

    def get_net_input(self, states, actions = None):
        if self.accepts_actions and exists(actions):
            return cat((states, actions), dim = -1)
        return states

    def update_prior_stats(self, prior_out):
        if not self.training:
            return

        flat_prior = rearrange(prior_out, '... d -> (...) d')
        batch_mean = flat_prior.mean(dim = 0)
        batch_var = flat_prior.var(dim = 0, unbiased = False)

        self.prior_mean.lerp_(batch_mean, 1 - self.prior_decay)
        self.prior_var.lerp_(batch_var, 1 - self.prior_decay)

    def get_normalized_prior(self, x):
        prior_out = self.prior_net(x).detach()
        self.update_prior_stats(prior_out)

        return (prior_out - self.prior_mean) / self.prior_var.clamp(min = self.eps).sqrt()

    def compute_bonus(self, states, actions = None):
        # equation 5: B(s) = ||f(s)|| / sqrt(d)
        return (self(states, actions) ** 2).mean(dim = -1).clamp(min = self.eps).sqrt()

    def compute_loss(
        self,
        states,
        actions = None,
        coin_flips = None,
        batch_size = 1024,
        buffer_size = 100000
    ):
        # reuse stored (s, c) pairs so f(s) converges to the mean flip ~ 1/sqrt(N(s));
        # fresh noise each batch has no fixed point but f = 0, collapsing the bonus (section 3.3)
        device = states.device

        if exists(coin_flips):
            return F.mse_loss(self(states, actions), coin_flips)

        inputs = rearrange(self.get_net_input(states, actions), '... d -> (...) d').detach()
        batch = inputs.shape[0]
        num_pairs = self.stored_inputs.shape[0]
        flips = self.sample_coin_flips(batch, device = device)

        if num_pairs == 0:
            self.stored_inputs = inputs
            self.stored_flips = flips
        else:
            self.stored_inputs = cat((self.stored_inputs, inputs))[-buffer_size:]
            self.stored_flips = cat((self.stored_flips, flips))[-buffer_size:]

        num_pairs = min(num_pairs + batch, buffer_size)
        num_samples = min(batch_size, num_pairs)
        idx = torch.randint(0, num_pairs, (num_samples,), device = device)

        return F.mse_loss(self(self.stored_inputs[idx]), self.stored_flips[idx])

    @torch.no_grad()
    def sample_coin_flips(self, batch_size, device = None):
        # section 3.1: rademacher distribution
        return (torch.randint(0, 2, (batch_size, self.dim), device = device) * 2 - 1).float()

    def forward(self, states, actions = None):
        x = self.get_net_input(states, actions)
        pred = self.net(x)
        return pred + self.get_normalized_prior(x) if self.use_prior else pred

# diayn

# latents container

class SkillLatents(Module):
    def __init__(
        self,
        num_skills,
        dim_skill,
        l2norm_skills = False,
        trainable = True
    ):
        super().__init__()
        self.num_skills = num_skills
        self.dim_skill = dim_skill
        self.l2norm_skills = l2norm_skills

        skills = torch.randn(num_skills, dim_skill)
        if l2norm_skills:
            skills = l2norm(skills)

        self.skills = nn.Parameter(skills, requires_grad = trainable)

    def forward(
        self,
        skill_id = None
    ):
        if not exists(skill_id):
            return None

        if not is_tensor(skill_id):
            assert 0 <= skill_id < self.num_skills, f'skill_id {skill_id} must be in range [0, {self.num_skills})'

        latents = self.skills[skill_id]
        return l2norm(latents) if self.l2norm_skills else latents

# skill discriminator (predicts skill index z from states/actions - DIAYN Eysenbach et al. 2018)

class SkillDiscriminator(Module):
    def __init__(
        self,
        dim_state,
        num_skills,
        dim_action = 0,
        dim = 64,
        depth = 2,
        chunk_len = 1,
        state_encoder = None
    ):
        super().__init__()
        self.dim_state = dim_state
        self.dim_action = dim_action
        self.has_action = dim_action > 0
        self.num_skills = num_skills
        self.chunk_len = chunk_len
        self.has_chunking = chunk_len > 1

        self.state_encoder = state_encoder
        dim_in = chunk_len * (dim_state + dim_action)
        self.net = MLP(dim_in, *((dim,) * depth), num_skills)

    def compute_loss(
        self,
        states,
        skill_ids,
        actions = None
    ):
        logits = self(states, actions = actions)

        if logits.ndim == 3 and skill_ids.ndim == 1:
            skill_ids = repeat(skill_ids, 'b -> b t', t = logits.shape[1])

        logits = rearrange(logits, '... k -> (...) k')
        skill_ids = rearrange(skill_ids, '... -> (...)')
        return F.cross_entropy(logits, skill_ids)

    def compute_intrinsic_reward(
        self,
        states,
        skill_ids,
        actions = None
    ):
        """
        DIAYN intrinsic reward: r_z = log q_phi(z | s, a) - log p(z)
        where p(z) = 1 / num_skills (uniform prior over skills).
        """
        if states.ndim == 3 and skill_ids.ndim == 1:
            skill_ids = repeat(skill_ids, 'b -> b t', t = states.shape[1])

        target_shape = skill_ids.shape
        logits = self(states, actions = actions)

        flat_logits = rearrange(logits, '... k -> (...) k')
        flat_log_probs = flat_logits.log_softmax(dim = -1)

        flat_skill_ids = rearrange(skill_ids, '... -> (...) 1')
        flat_log_q = flat_log_probs.gather(-1, flat_skill_ids)

        log_q = flat_log_q.reshape(target_shape)
        log_p = -math.log(self.num_skills)

        return log_q - log_p

    def forward(
        self,
        states,
        actions = None
    ):
        if exists(self.state_encoder):
            states = self.state_encoder(states)

        if exists(actions) and states.ndim == actions.ndim and states.shape[-2] == (actions.shape[-2] + 1):
            states = states[..., :actions.shape[-2], :]

        if not exists(actions) and self.has_action:
            actions = states.new_zeros(*states.shape[:-1], self.dim_action)

        to_cat = [t for t in (states, actions) if exists(t)]
        behavior = cat(to_cat, dim = -1) if len(to_cat) > 1 else states

        if not self.has_chunking or behavior.ndim < 3 or not divisible_by(behavior.shape[-2], self.chunk_len):
            return self.net(behavior)

        behavior = rearrange(behavior, '... (n c) d -> ... n (c d)', c = self.chunk_len)
        return self.net(behavior)
