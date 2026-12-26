from __future__ import annotations
from typing import Callable, Literal, NamedTuple, Any, Sequence, Iterable

import math
import copy
import inspect
from random import random
from contextlib import nullcontext
from functools import partial, reduce as ft_reduce
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch.distributions import Beta, Categorical
from torch.optim import Adam, Optimizer
from torch.utils._pytree import tree_map, tree_flatten
from torch.func import functional_call, vmap, jvp

import einx
from torch import nn, cat, stack, tensor, is_tensor, Tensor, atleast_1d
from torch.nn import Module, ModuleList, ModuleDict, Linear, RMSNorm, Sequential

from einops import einsum, rearrange, repeat, reduce, pack, unpack
from einops.layers.torch import Rearrange

from ema_pytorch import EMA
from assoc_scan import AssocScan

from x_mlps_pytorch import MLP
from hl_gauss_pytorch import HLGaussLoss

from torch_einops_utils import (
    exclusive_cumsum,
    pad_right_at_dim_to,
    temp_eval,
    batched_index_select,
    tree_map_tensor,
    tree_flatten_with_inverse,
    pack_with_inverse,
    lens_to_mask,
    and_masks,
    maybe,
    safe_cat,
    tree_map_detach,
    tree_map_tensor_to_device
)

from torch_einops_utils.device import module_device
from torch_einops_utils.shape import shape, size, is_shape

from PoPE_pytorch import PoPE, apply_pope_to_qk
from env_ssl_wrapper import compose_env

from x_jepa.utils import Experience, masked_mean, accepts_kwarg, filter_kwargs_for_fn
from x_jepa.regularizers import SigReg, LeVJEPA, uniform_wasserstein_loss, temporal_straightening_loss, OrthogonalSubspaces, factor_activity_loss, encoder_variance_loss
from x_jepa.min_gru import minGRUBlocks
from x_jepa.goals import GoalGenerator
from x_jepa.flow_matching import FlowMatching
from x_jepa.intrinsic import SkillLatents, SkillDiscriminator
from x_jepa.rl import coerce_experience
from x_jepa.usf import UniversalSuccessorFeatures
from x_jepa.anchor import WorldModelAnchor, sync_agent_ema_

# constants

LinearNoBias = partial(Linear, bias = False)

States = Tensor | tuple[Tensor | list[Tensor], ...] | list[Tensor | list[Tensor]]

WorldModelLoss = namedtuple('WorldModelLoss', [
    'next_state_latent_pred',
    'plan_state_pred',
    'next_encoded_state_pred',
    'reward_pred',
    'discount_pred',
    'reg_next_state',
    'reg_next_encoded',
    'orthogonal',
    'orthogonal_factor_activity',
    'orthogonal_encoder_variance'
])

Losses = namedtuple('Losses', [
    'world_model',
    'next_state_latent_pred',
    'plan_state_pred',
    'next_encoded_state_pred',
    'reward_pred',
    'discount_pred',
    'reg_next_state',
    'reg_next_encoded',
    'orthogonal',
    'orthogonal_factor_activity',
    'orthogonal_encoder_variance',
    'action_recon',
    'actor',
    'actor_losses',
    'value',
    'action_latent_wasserstein',
    'goal',
    'temporal_straightening',
    'align_pre_state_action_repr',
    'align_pre_state_action_repr_sigreg',
    'cross_sensory_align',
    'cross_sensory_align_sigreg',
    'cross_sensory_align_breakdown',
    'intrinsics',
    'intrinsics_breakdown',
    'usf',
    'perception_ssl',
    'perception_ssl_breakdown',
    'anchor'
])

CrossSensoryPairLoss = namedtuple('CrossSensoryPairLoss', ['src', 'tgt', 'loss'])

# helpers

def exists(v):
    return v is not None

def default(*vals):
    for v in vals:
        if exists(v):
            return v
    return None

def at_most_one_of(*args):
    return sum(map(exists, args)) <= 1

def divisible_by(num, den):
    return (num % den) == 0

def identity(t):
    return t

def apply_mask(t, mask):
    return t[mask] if exists(mask) else t

def is_empty(t):
    return len(t) == 0

def bernoulli(prob):
    return random() < prob

def xnor(x, y):
    return x == y

def cast_tuple(t, length = 1):
    return t if isinstance(t, (tuple, list)) else ((t,) * length)

def cast_tensor(t):
    return t if is_tensor(t) else tensor(t)

def cap_at_seq_len(t, seq_len):
    return tree_map(lambda x: x[:, :seq_len], t) if exists(t) else None

def first_tensor(t):
    tensors, _ = tree_flatten(t)
    return first(tensors)

def first(t):
    return None if is_empty(t) else t[0]

def log(t, eps = 1e-20):
    return torch.log(t.clamp(min = eps))

def safe_divide(num, den, eps = 1e-5):
    if not is_tensor(den):
        return num / max(den, eps)

    return num / den.clamp(min = eps)

def round_up(n, mult):
    return math.ceil(n / mult) * mult

def l1norm(t, dim = -1, eps = 1e-20):
    return F.normalize(t, p = 1, dim = dim, eps = eps)

def batch_repeat(t, r):
    return repeat(t, 'b ... -> (b r) ...', r = r)

def max_neg_value(t):
    return -torch.finfo(t.dtype).max

def SmallInitEmbed(shape, eps = 0.02):
    return nn.Parameter(torch.randn(shape) * eps)

def get_module_by_path(model, path):
    return ft_reduce(getattr, path.split('.'), model)

def set_module_by_path(model, path, new_mod):
    *parts, last = path.split('.')
    mod = ft_reduce(getattr, parts, model)
    setattr(mod, last, new_mod)

# film, for perception gating for starters

class FiLM(Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * self.gamma + self.beta

# helper modules

class FracGradient(Module):
    def __init__(
        self,
        frac = 0.
    ):
        super().__init__()
        assert 0. <= frac <= 1.
        self.frac = frac

    def forward(self, x):
        return x.detach().lerp(x, self.frac)

class SoftClamp(Module):
    def __init__(self, value = 10.):
        super().__init__()
        self.value = value
        self.has_value = exists(value) and value > 0.

    def forward(self, x):
        if not self.has_value:
            return x
        return (x / self.value).tanh() * self.value

# attention

class Attention(Module):
    def __init__(
        self,
        dim,
        dim_head = 32,
        heads = 8,
        causal = True,
        prenorm = True
    ):
        super().__init__()
        self.scale = dim_head ** -0.5
        dim_inner = dim_head * heads
        self.causal = causal

        self.norm = RMSNorm(dim) if prenorm else nn.Identity()

        self.to_q = LinearNoBias(dim, dim_inner)
        self.to_kv = LinearNoBias(dim, dim_inner * 2)

        self.to_gates = LinearNoBias(dim, heads)

        self.split_heads = Rearrange('b n (h d) -> b h n d', d = dim_head)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.to_out = LinearNoBias(dim_inner, dim)

    def forward(
        self,
        tokens, # (b n d)
        pope_pos_emb = None,
        memories = None,
        return_memories = False
    ):
        device = tokens.device

        tokens = self.norm(tokens)

        q, k, v = (self.to_q(tokens), *self.to_kv(tokens).chunk(2, dim = -1))
        q, k, v = (self.split_heads(t) for t in (q, k, v))

        if exists(pope_pos_emb):
            q, k = apply_pope_to_qk(pope_pos_emb, q, k)

        if exists(memories):
            past_k, past_v = memories
            k = cat((past_k, k), dim = -2)
            v = cat((past_v, v), dim = -2)

        next_memories = (k, v) if return_memories else None

        q = q * self.scale

        sim = einsum(q, k, 'b h i d, b h j d -> b h i j')

        if self.causal:
            i, j = sim.shape[-2:]
            causal_mask = torch.ones((i, j), dtype = torch.bool, device = device).triu(j - i + 1)
            sim = sim.masked_fill(causal_mask, max_neg_value(sim))

        attn = sim.softmax(dim = -1)

        out = einsum(attn, v, 'b h i j, b h j d -> b h i d')

        gates = self.to_gates(tokens)
        out = out * rearrange(gates, 'b n h -> b h n 1').sigmoid()

        out = self.merge_heads(out)
        out = self.to_out(out)

        if not return_memories:
            return out

        return out, next_memories

class AttentionResidual(Module):
    def __init__(
        self,
        dim,
        use_pseudo_queries = False,
        dim_head = None
    ):
        super().__init__()
        self.use_pseudo_queries = use_pseudo_queries

        self.norm_keys = RMSNorm(dim)

        dim_head = default(dim_head, dim)
        self.scale = dim_head ** -0.5

        assert divisible_by(dim, dim_head), f'dimension {dim} must be divisible by dim_head {dim_head}'
        heads = dim // dim_head

        self.split_heads = Rearrange('l m (h d) -> h l m d', h = heads)
        self.merge_heads = Rearrange('h m d -> m (h d)')

        if use_pseudo_queries:
            self.pseudo_queries = nn.Parameter(torch.zeros(heads, dim_head))
            nn.init.normal_(self.pseudo_queries, std = 0.02)
        else:
            self.to_query = LinearNoBias(dim, dim)
            self.split_queries_heads = Rearrange('m (h d) -> h m d', h = heads)

        self.register_token = SmallInitEmbed(dim)

    @property
    def device(self):
        return module_device(self)

    def forward(
        self,
        hiddens,
        mask = None
    ):
        device = self.device

        if isinstance(hiddens, list):
            hiddens = stack(hiddens)

        hiddens, unpack = pack_with_inverse(hiddens, 'l * d')

        # queries and similarities

        if not self.use_pseudo_queries:
            *_, last_layer_output = hiddens
            queries = self.split_queries_heads(self.to_query(last_layer_output))

        # add register token

        m = hiddens.shape[1]
        reg_token = repeat(self.register_token, 'd -> 1 m d', m = m)
        hiddens = torch.cat((reg_token, hiddens), dim = 0)

        # cross attention

        values = hiddens
        keys = self.norm_keys(values)

        keys, values = self.split_heads(keys), self.split_heads(values)

        if self.use_pseudo_queries:
            sim = einsum(self.pseudo_queries, keys, 'h d, h l m d -> h m l') * self.scale
        else:
            sim = einsum(queries, keys, 'h m d, h l m d -> h m l') * self.scale

        # masking

        if exists(mask):
            mask = stack(mask) if isinstance(mask, (list, tuple)) else mask

            mask, _ = pack_with_inverse(mask, 'l *')

            reg_mask = torch.ones((1, mask.shape[1]), dtype = torch.bool, device = device)
            mask = torch.cat((reg_mask, mask), dim = 0)

            mask = rearrange(mask, 'l m -> m l')

            mask = pad_right_at_dim_to(mask, sim.shape[-1], value = True)

            sim = einx.where('m l, h m l, -> h m l', mask, sim, max_neg_value(sim))

        # attention and aggregate

        attn = sim.softmax(dim = -1)

        out = einsum(attn, values, 'h m l, h l m d -> h m d')
        out = self.merge_heads(out)

        return unpack(out, '* d')

# feedforward

class SwiGLUGate(Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return F.silu(gates) * x

def SwiGLUFeedForward(
    dim,
    expand_factor = 4.,
    prenorm = True
):
    dim_inner = int(dim * expand_factor * 2 / 3)
    return nn.Sequential(
        RMSNorm(dim) if prenorm else nn.Identity(),
        Linear(dim, dim_inner * 2),
        SwiGLUGate(),
        Linear(dim_inner, dim)
    )

# episodic memories

class EpisodicMemories(Module):
    def __init__(
        self,
        depth,
        heads,
        seq_len,
        dim_head
    ):
        super().__init__()
        self.mem_kv = nn.Parameter(torch.randn(2, depth, heads, seq_len, dim_head))
        nn.init.normal_(self.mem_kv, std = 0.02)

    def forward(self, batch_size):
        mem_kv = repeat(self.mem_kv, '... -> b ...', b = batch_size)
        mem_k, mem_v = mem_kv.unbind(dim = 1)
        return [(k, v) for k, v in zip(mem_k.unbind(dim = 1), mem_v.unbind(dim = 1))]

# transformer

class AdaNormWrapper(Module):
    def __init__(self, dim, dim_cond_hidden, block):
        super().__init__()
        self.block = block
        self.norm = RMSNorm(dim)

        self.proj = nn.Linear(dim_cond_hidden, dim * 3)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens, cond = None, **kwargs):
        assert exists(cond)

        gamma, beta, alpha = self.proj(cond).chunk(3, dim = -1)

        normed_tokens = self.norm(tokens)
        normed_tokens = normed_tokens * (1 + gamma) + beta

        out = self.block(normed_tokens, **kwargs)

        (out, *rest), pack_out = tree_flatten_with_inverse(out)

        out = out * alpha

        return pack_out((out, *rest))

class Transformer(Module):
    def __init__(
        self,
        dim,
        *,
        depth,
        causal = True,
        dim_head = 64,
        heads = 8,
        ff_expand_factor = 4.,
        use_pope = False,
        use_pseudo_queries = False,
        attn_res_dim_head = None,
        dim_cond = None
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.dim_head = dim_head
        self.dim_cond = dim_cond

        self.pope = PoPE(dim_head, heads = heads) if use_pope else None

        has_cond = exists(dim_cond)

        self.cond_mlp = nn.Sequential(
            nn.Linear(dim_cond, dim * 2),
            nn.SiLU()
        ) if has_cond else None

        layers = ModuleList([])

        for _ in range(depth):
            prenorm = not has_cond
            attn = Attention(dim = dim, dim_head = dim_head, heads = heads, causal = causal, prenorm = prenorm)
            attn_res = AttentionResidual(dim = dim, use_pseudo_queries = use_pseudo_queries, dim_head = attn_res_dim_head)
            ff = SwiGLUFeedForward(dim = dim, expand_factor = ff_expand_factor, prenorm = prenorm)

            if has_cond:
                attn = AdaNormWrapper(dim, dim * 2, attn)
                ff = AdaNormWrapper(dim, dim * 2, ff)

            layers.append(ModuleList([attn_res, attn, ff]))

        self.layers = layers

    def forward(
        self,
        tokens,
        past_layers = None,
        past_layers_mask = None,
        return_hiddens = False,
        memories = None,
        prepend_memories = None,
        return_memories = False,
        cond = None,
        prepend_embeds = None,
        excise_prepend_embeds = False
    ):
        has_cond = exists(self.dim_cond)

        unpack_prepend = None
        if exists(prepend_embeds):
            tokens, unpack_prepend = pack_with_inverse([prepend_embeds, tokens], 'b * d')

        seq_len = tokens.shape[-2]

        if has_cond:
            assert exists(cond)
            cond = self.cond_mlp(cond)

            if cond.ndim == 2:
                cond = rearrange(cond, 'b d -> b 1 d')

        past_seq_len = 0
        layer_memories = None

        if exists(memories):
            past_seq_len, layer_memories = memories

        pope_pos_emb = self.pope(seq_len, offset = past_seq_len) if exists(self.pope) else None

        layer_hiddens = list(default(past_layers, []))
        layer_hiddens.append(tokens)

        next_layer_memories = []

        memories_iter = iter(layer_memories) if exists(layer_memories) else None
        prepend_memories_iter = iter(prepend_memories) if exists(prepend_memories) else None

        for attn_res, attn, ff in self.layers:
            layer_memory = next(memories_iter, None) if exists(memories_iter) else None

            if exists(prepend_memories_iter):
                prep_memory = next(prepend_memories_iter)
                layer_memory = tuple(safe_cat((p, m), dim = -2) for p, m in zip(prep_memory, layer_memory or (None, None)))

            attn_kwargs = dict(
                pope_pos_emb = pope_pos_emb,
                memories = layer_memory,
                return_memories = True
            )

            if has_cond:
                attn_kwargs.update(cond = cond)

            attn_out, next_memory = attn(tokens, **attn_kwargs)

            if return_memories:
                next_layer_memories.append(next_memory)

            tokens = attn_out + tokens

            ff_kwargs = dict(cond = cond) if has_cond else dict()

            tokens = ff(tokens, **ff_kwargs) + tokens

            layer_hiddens.append(tokens)

            tokens = attn_res(layer_hiddens, mask = past_layers_mask)

        if exists(unpack_prepend) and excise_prepend_embeds:
            _, tokens = unpack_prepend(tokens)
            layer_hiddens = [unpack_prepend(h)[1] for h in layer_hiddens]

        ret = (tokens, layer_hiddens) if return_hiddens else tokens

        if not return_memories:
            return ret

        next_memories = (past_seq_len + seq_len, next_layer_memories)

        return ret, next_memories

# fast-lewm state transition - https://arxiv.org/abs/2606.26217
# causal transformer over [state latent] [action 1] [action 2] ..., each prefix supervises the future latent, all predicted in parallel
#
# with lookahead > 1, each prefix becomes an mtp (multi-token prediction) head that predicts the next
# `lookahead` state latents in parallel - planning still consumes the immediate next latent (offset 0)
#
# with temporal_compression > 1, each state step is driven by `temporal_compression` raw actions,
# flattened into a single chunk token instead of mean-pooled - so the transition needs to know the
# compression to build the chunk projection

class PrefixStateTransition(Module):
    def __init__(
        self,
        dim,
        *,
        dim_state_latent,
        dim_transition_action_input,
        dim_out = None,
        horizon = 8,
        depth = 2,
        heads = 4,
        dim_head = 16,
        ff_expand_factor = 4.,
        use_pope = True,
        use_pseudo_queries = False,
        lookahead = 1,
        temporal_compression = 1
    ):
        super().__init__()
        self.dim = dim
        self.dim_state_latent = dim_state_latent
        self.dim_transition_action_input = dim_transition_action_input
        self.dim_out = default(dim_out, dim_state_latent)
        self.horizon = horizon
        self.lookahead = lookahead
        self.temporal_compression = temporal_compression
        self.has_temporal_compression = temporal_compression > 1

        self.to_state_tokens = LinearNoBias(dim_state_latent, dim)
        self.to_action_tokens = LinearNoBias(dim_transition_action_input, dim)

        if self.has_temporal_compression:
            # chunk projection - the `temporal_compression` raw actions of each state step flattened into one token

            self.to_action_tokens_chunked = LinearNoBias(temporal_compression * dim_transition_action_input, dim)

        self.transformer = Transformer(
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            ff_expand_factor = ff_expand_factor,
            causal = True,
            use_pope = use_pope,
            use_pseudo_queries = use_pseudo_queries
        )

        self.to_pred = Sequential(RMSNorm(dim), LinearNoBias(dim, self.dim_out * lookahead))

    def _build_tokens(
        self,
        state_latents, # (..., 1, d) anchor latent token
        actions,       # (..., h, c, d_a) chunked action tokens, or (..., h, d_a) flat
        chunked = False
    ):
        if chunked:
            # flatten the `temporal_compression` raw actions of each step into one token
            actions = rearrange(actions, '... h c d_a -> ... h (c d_a)', c = self.temporal_compression)
            to_action_tokens = self.to_action_tokens_chunked
        else:
            to_action_tokens = self.to_action_tokens

        return cat((self.to_state_tokens(state_latents), to_action_tokens(actions)), dim = -2)

    def predict(
        self,
        state_latents, # (..., 1, d) anchor latent
        actions,       # (..., h, c, d_a) chunked candidate action sequence, or (..., h, d_a) flat
        lookahead = None # plan-time lookahead, clamped to the trained one
    ):
        # predict all future latents after each action prefix in parallel

        tokens = self._build_tokens(state_latents, actions, chunked = self.has_temporal_compression) # (..., 1 + h, dim)
        tokens, unpack = pack_with_inverse(tokens, '* t d')

        out = self.transformer(tokens)
        out = unpack(out, '* t d')

        lookahead = min(default(lookahead, 1), self.lookahead)
        pred = self.to_pred(out[..., 1:, :])
        pred = rearrange(pred, '... t (l d) -> ... t l d', l = self.lookahead)[..., :lookahead, :]

        return pred[..., 0, :] if lookahead == 1 else pred

    def forward(
        self,
        state_latents, # (b, n, d) anchor latent states
        action_cond,   # (b, n, c, d_a) chunked actions aligned with the states, or (b, n, d_a) flat
        valid_target_mask = None, # (b, n) validity of each next state latent target
        horizon = None
    ):
        # training - non-overlapping windows (stride = horizon), multi-horizon supervision on every prefix,
        # mtp lookahead - each prefix predicts the next `lookahead` future latents

        batch, seq_len = state_latents.shape[:2]
        lookahead = self.lookahead

        h = min(default(horizon, self.horizon), seq_len)
        num_windows = (seq_len - h) // h + 1

        anchor_windows = state_latents[:, :num_windows * h:h]                              # (b, w, d)
        is_chunked = action_cond.ndim == 4
        action_pattern = 'b (w h) c d_a -> b w h c d_a' if is_chunked else 'b (w h) d_a -> b w h d_a'
        action_windows = rearrange(action_cond[:, :num_windows * h], action_pattern, h = h) # (b, w, h, [c, ]d_a)

        tokens = self._build_tokens(rearrange(anchor_windows, 'b w d -> b w 1 d'), action_windows, chunked = is_chunked) # (b, w, 1 + h, dim)
        tokens = rearrange(tokens, 'b w t d -> (b w) t d')

        out = self.transformer(tokens)
        out = rearrange(out, '(b w) t d -> b w t d', b = batch)

        pred = self.to_pred(out[:, :, 1:]) # (b, w, h, lookahead * d_out)

        if lookahead > 1:
            pred = rearrange(pred, 'b w h (l d) -> b w h l d', l = lookahead) # (b, w, h, l, d_out)

        if not exists(valid_target_mask) and lookahead == 1:
            return pred, None

        if not exists(valid_target_mask):
            valid_target_mask = torch.ones((batch, seq_len), dtype = torch.bool, device = state_latents.device)

        if lookahead > 1:
            # pad so the last lookahead offsets stay in-bounds, then shift per offset -
            # the level-k target of a prefix at t is the next-state latent at t + k

            padded_mask = F.pad(valid_target_mask, (0, lookahead - 1))
            mask = stack([
                rearrange(padded_mask[:, k : k + num_windows * h], 'b (w h) -> b w h', h = h)
                for k in range(lookahead)
            ], dim = -1) # (b, w, h, l)
        else:
            mask = rearrange(valid_target_mask[:, :num_windows * h], 'b (w h) -> b w h', h = h)

        return pred, mask

class BetaDistrReadout(Module):
    def __init__(
        self,
        source_range: tuple[float, float] = (0., 1.),
        eps = 1e-5
    ):
        super().__init__()
        self.source_range = source_range
        self.eps = eps

    def forward(
        self,
        x,
        target = None,
        sample = False,
        temperature = 1.,
        return_entropy = False,
        return_raw = False,
        return_distr = False
    ):
        source_min, source_max = self.source_range

        # derive alpha and beta from the raw logits

        alpha, beta = rearrange(x, '... (alpha_beta d) -> alpha_beta ... d', alpha_beta = 2)

        alpha = F.softplus(alpha) + 1. + self.eps
        beta = F.softplus(beta) + 1. + self.eps

        # maybe apply temperature

        if temperature != 1.:
            alpha = (alpha - 1.) / temperature + 1.
            beta = (beta - 1.) / temperature + 1.

        if return_raw:
            return alpha, beta

        distr = Beta(alpha, beta)

        # maybe calculate negative log probs if target is passed in

        if exists(target):
            # scale from source range to (0, 1) bounds for beta distribution
            target = (target - source_min) / (source_max - source_min)

            target = target.clamp(self.eps, 1. - self.eps)
            return -distr.log_prob(target)

        # maybe return the distribution itself

        if return_distr:
            return distr

        # sample or get the mode

        if sample:
            out = distr.rsample()
        else:
            out = (alpha - 1.) / (alpha + beta - 2.).clamp_min(self.eps)

        # scale back to source range

        out = out * (source_max - source_min) + source_min

        # maybe return entropy for naive exploration during planning

        if not return_entropy:
            return out

        return out, distr.entropy()

# mean-concentration reparameterization of the beta - mean is a sigmoid for direct regression,
# concentration sets the noise floor for sampling

class BetaMeanConcentrationReadout(Module):
    def __init__(
        self,
        source_range: tuple[float, float] = (0., 1.),
        init_conc = 10.,
        min_conc = 2.,
        conc_cutoff = 100.,
        conc_nudge_weight = 0.00025,
        eps = 1e-5
    ):
        super().__init__()
        self.source_range = source_range
        self.init_conc = init_conc
        self.min_conc = min_conc
        self.conc_cutoff = conc_cutoff
        self.conc_nudge_weight = conc_nudge_weight
        self.eps = eps

    def concentration(
        self,
        raw_conc
    ):
        return F.softplus(raw_conc + self.init_conc) + self.min_conc

    def compute_raw_loss(
        self,
        x,
        target_actions
    ):
        raw_mean, raw_conc = rearrange(x, '... (mean_conc d) -> mean_conc ... d', mean_conc = 2)

        # regress the mean onto the expert actions

        mean = raw_mean.sigmoid()

        source_min, source_max = self.source_range
        target_actions = (target_actions - source_min) / (source_max - source_min)
        target_actions = target_actions.clamp(self.eps, 1. - self.eps)

        raw_loss = F.mse_loss(mean, target_actions, reduction = 'none')
        raw_loss = reduce(raw_loss, '... d -> ...', 'mean')

        # nudge the concentration upward, with a cutoff so it does not fly off

        conc = self.concentration(raw_conc)
        conc_nudge = F.relu(self.conc_cutoff - conc)

        raw_loss = raw_loss + self.conc_nudge_weight * reduce(conc_nudge, '... d -> ...', 'mean')

        return raw_loss

    def forward(
        self,
        x,
        target = None,
        sample = False,
        temperature = 1.,
        return_distr = False
    ):
        source_min, source_max = self.source_range

        # derive the mean and concentration from the raw logits

        raw_mean, raw_conc = rearrange(x, '... (mean_conc d) -> mean_conc ... d', mean_conc = 2)

        # mean mapped to (0, 1), concentration positive with a floor of min_conc

        mean = raw_mean.sigmoid().clamp(min = self.eps, max = 1. - self.eps)
        conc = self.concentration(raw_conc)

        # maybe apply temperature

        if temperature != 1.:
            conc = (conc - self.min_conc) / temperature + self.min_conc

        # concentration floor for unimodality (alpha > 1 and beta > 1), keeping the mean exact
        # alpha = mean * conc > 1 and beta = (1 - mean) * conc > 1 need conc > 1 / min(mean, 1 - mean)

        min_mean = torch.minimum(mean, 1. - mean).clamp(min = self.eps)
        conc = conc + 1. / min_mean

        # convert to beta distribution with exact mean = mean

        alpha = mean * conc
        beta = (1. - mean) * conc

        distr = Beta(alpha, beta)

        # maybe calculate negative log probs if target is passed in

        if exists(target):
            # scale from source range to (0, 1) bounds for beta distribution
            target = (target - source_min) / (source_max - source_min)

            target = target.clamp(self.eps, 1. - self.eps)
            return -distr.log_prob(target)

        # maybe return the distribution itself

        if return_distr:
            return distr

        # sample or get the mean

        if sample:
            out = distr.rsample()
        else:
            out = mean

        # scale back to source range

        out = out * (source_max - source_min) + source_min

        return out

# value / cost network section

def calc_returns(
    rewards,
    is_done,
    next_values,
    discount_factor,
    mask = None,
    lens = None
):
    # rewards: (batch, seq_len)

    assert rewards.ndim == 2, 'rewards in calc_returns must be 2 dimensional (batch, seq_len)'
    assert not (exists(mask) and exists(lens)), 'either mask or lens is given, but not both'

    seq_len = rewards.shape[1]

    mask = default(mask, maybe(lens_to_mask)(lens, seq_len))

    # pack to ensure at least 2 dimensions for assoc scan

    if is_tensor(discount_factor):
        discount_factor = discount_factor.to(device = rewards.device, dtype = rewards.dtype)
        discount_factor, _ = pack([atleast_1d(discount_factor)], 'b *')

    if is_tensor(next_values):
        next_values = next_values.to(device = rewards.device, dtype = rewards.dtype)
        next_values, _ = pack([next_values], 'b *')
    else:
        next_values = torch.full((rewards.shape[0], 1), next_values, device = rewards.device, dtype = rewards.dtype)

    gates = discount_factor * (~is_done).float()

    # probabilistic value heads bootstrap per-statistic (e.g. per ensemble head) -
    # fold the statistic dim into the batch dim so the scalar scan stays valid

    num_statistics = 1
    if next_values.ndim == 2 and next_values.shape[-1] > 1:
        num_statistics = next_values.shape[-1]
        next_values = rearrange(next_values, 'b k -> (b k)')
        gates = repeat(gates, 'b n -> (b k) n', k = num_statistics)
        rewards = repeat(rewards, 'b n -> (b k) n', k = num_statistics)
        mask = repeat(mask, 'b n -> (b k) n', k = num_statistics) if exists(mask) else mask

    scan = AssocScan(reverse = True, has_no_feature_dim = True)

    if exists(mask):
        gates = torch.where(mask, gates, torch.ones_like(gates))
        rewards = torch.where(mask, rewards, torch.zeros_like(rewards))

    returns = scan(gates, rewards, prev = next_values)

    if exists(mask):
        returns = returns.masked_fill(~mask, 0.)

    if num_statistics > 1:
        returns = rearrange(returns, '(b k) n -> b n k', k = num_statistics)

    return returns

from x_jepa.state_heads import n_step_returns, n_step_td_target
from x_jepa.value_networks import (
    Value,
    DiscountEmbedder,
    TransitionRiskEmbedder,
    ValueRiskEmbedder,
    RiskEmbedder,
    EnsembleValue,
    DistributionalValue,
    MeanVarianceValue,
    FlowValue,
    create_value_network,
    resolve_discount,
    broadcast_cond
)

def rollout_return(
    pred_rewards: Tensor | None = None,
    pred_discounts: Tensor | None = None,
    pred_values: Tensor | None = None,
    discount_factor: float | Tensor | tuple[float, float] = 0.99,
    bootstrap_value_weight: float = 1.,
    termination_threshold: float | None = None,
    value_network: Module | None = None,
    value_risk_factor: float | Tensor | None = None
):
    # discounted rollout rewards + discounted terminal-gated bootstrap value:
    #   G^(H) = sum_{k=0}^{H-1} gamma^k (prod_{j=0}^{k-1} c_j) r_k + w * gamma^H (prod_{j=0}^{H-1} c_j) V(s_H; gamma)

    ref = default(pred_rewards, pred_values)
    assert exists(ref), 'either pred_rewards or pred_values must be provided to rollout_return'

    batch, pop_size, horizon = ref.shape[:3]
    device, dtype = ref.device, ref.dtype

    gamma = torch.as_tensor(default(resolve_discount(discount_factor), 0.99), device = device, dtype = dtype)
    gamma = rearrange(gamma, 'b -> b 1') if gamma.ndim == 1 else gamma

    if exists(pred_discounts):
        cont = (pred_discounts >= termination_threshold).to(dtype) if exists(termination_threshold) else pred_discounts.to(dtype)
        survived = cont.cumprod(dim = -1)
        alive_before = F.pad(survived[..., :-1], (1, 0), value = 1.)
    else:
        survived = alive_before = torch.ones((batch, pop_size, horizon), device = device, dtype = dtype)

    total = torch.zeros((batch, pop_size), device = device, dtype = dtype)

    if exists(pred_rewards):
        steps = torch.arange(horizon, device = device, dtype = dtype)
        step_discounts = gamma[..., None] ** steps
        total = total + reduce(pred_rewards * step_discounts * alive_before, 'b p h -> b p', 'sum')

    if exists(pred_values) and bootstrap_value_weight != 0.:
        if pred_values.ndim == 4:
            val_mean, val_std = value_network.mean_and_uncertainty(pred_values) if exists(value_network) else (pred_values.mean(dim = -1), pred_values.std(dim = -1))
        else:
            val_mean, val_std = pred_values, None

        if exists(value_risk_factor) and exists(val_std):
            risk = broadcast_cond(value_risk_factor, pred_values).to(device = device, dtype = dtype) if pred_values.ndim == 4 else torch.as_tensor(value_risk_factor, device = device, dtype = dtype)
            val_score = val_mean + risk * val_std
        else:
            val_score = val_mean

        bootstrap = (gamma ** horizon) * survived[:, :, -1] * val_score[:, :, -1]
        total = total + bootstrap_value_weight * bootstrap

    return total

def make_rollout_fitness(
    discount_factor: float | Tensor | None = None,
    bootstrap_value_weight: float = 1.,
    termination_threshold: float | None = None,
    value_risk_factor: float | Tensor | None = None
):
    def fitness_fn(pred_rewards, pred_discounts, pred_values, discount_factor = discount_factor):
        return rollout_return(
            pred_rewards = pred_rewards,
            pred_discounts = pred_discounts,
            pred_values = pred_values,
            discount_factor = default(discount_factor, 0.99),
            bootstrap_value_weight = bootstrap_value_weight,
            termination_threshold = termination_threshold,
            value_risk_factor = value_risk_factor
        )

    return fitness_fn

# classes

def add_actor_conditioning(
    state_latents,
    actor_cond = None
):
    if not exists(actor_cond):
        return state_latents

    if actor_cond.ndim == 1:
        actor_cond = rearrange(actor_cond, 'd -> 1 d')

    while actor_cond.ndim < state_latents.ndim:
        actor_cond = rearrange(actor_cond, '... d -> ... 1 d')

    return state_latents + actor_cond

class Actor(Module):
    def __init__(
        self,
        continuous_actions,
        dim_action,
        action_eps = 1e-5,
        discount_factor: float | Tensor | None = None,
        risk_factor: float | Tensor | None = None,
        value_risk_factor: float | Tensor | None = None,
        dim: int | None = None,
        discount_embedder: DiscountEmbedder | Module | None = None,
        risk_embedder: RiskEmbedder | Module | None = None,
        value_risk_embedder: ValueRiskEmbedder | Module | None = None,
        eps = 1e-20
    ):
        super().__init__()
        self.continuous_actions = continuous_actions
        self.dim_action = dim_action
        self.pass_world_model_hiddens = False
        if continuous_actions:
            self.action_distr = BetaMeanConcentrationReadout(source_range = (-1., 1.), eps = action_eps)

        self.eps = eps

        # discount embedder

        if exists(discount_embedder):
            self.discount_embedder = discount_embedder
        elif exists(discount_factor):
            assert exists(dim), 'dim must be passed to actor if discount_factor is provided'
            self.discount_embedder = DiscountEmbedder(dim, eps = eps)
        else:
            self.discount_embedder = None

        self.discount_factor = discount_factor

        # risk embedders

        transition_risk_embedder = None

        if exists(risk_embedder):
            if isinstance(risk_embedder, RiskEmbedder):
                transition_risk_embedder = risk_embedder.transition_risk_embedder
                value_risk_embedder = default(value_risk_embedder, risk_embedder.value_risk_embedder)
            else:
                transition_risk_embedder = risk_embedder
        elif exists(risk_factor):
            assert exists(dim), 'dim must be passed to actor if risk_factor is provided'
            transition_risk_embedder = TransitionRiskEmbedder(dim)

        self.transition_risk_embedder = transition_risk_embedder
        self.value_risk_embedder = default(value_risk_embedder, ValueRiskEmbedder(dim) if exists(value_risk_factor) else None)

        self.transition_risk_factor = risk_factor
        self.value_risk_factor = value_risk_factor

    def get_discount_embed(self, target_tensor, discount = None):
        discount = default(discount, self.discount_factor)
        if not (exists(self.discount_embedder) and exists(discount)):
            return 0.

        return self.discount_embedder(broadcast_cond(discount, target_tensor))

    def get_transition_risk_embed(self, target_tensor, transition_risk = None):
        transition_risk = default(transition_risk, self.transition_risk_factor)
        if not (exists(self.transition_risk_embedder) and exists(transition_risk)):
            return 0.

        return self.transition_risk_embedder(broadcast_cond(transition_risk, target_tensor))

    def get_value_risk_embed(self, target_tensor, value_risk = None):
        value_risk = default(value_risk, self.value_risk_factor)
        if not (exists(self.value_risk_embedder) and exists(value_risk)):
            return 0.

        return self.value_risk_embedder(broadcast_cond(value_risk, target_tensor))

    # deprecated alias - use get_transition_risk_embed

    def get_risk_embed(self, target_tensor, risk = None):
        return self.get_transition_risk_embed(target_tensor, risk)

    def compute_loss(self, action_preds, target_actions, mask = None, masked_loss_average_mode = 'timestep', per_batch = False):
        if self.continuous_actions:
            raw_loss = self.action_distr.compute_raw_loss(action_preds, target_actions)
        else:
            raw_loss = F.cross_entropy(
                rearrange(action_preds, 'b ... c -> b c ...'),
                target_actions.long(),
                reduction = 'none'
            )

        if per_batch:
            # each trajectory's own loss, for the caller to reduce selectively

            return masked_mean(raw_loss, mask, dim = slice(1, None), average_mode = 'timestep')

        return masked_mean(raw_loss, mask, average_mode = masked_loss_average_mode)

    def get_continuous_log_probs_and_entropy(self, action_preds, target_actions):
        distr = self.action_distr(action_preds, return_distr = True)
        source_min, source_max = self.action_distr.source_range
        scaled_target = (target_actions - source_min) / (source_max - source_min)
        scaled_target = scaled_target.clamp(self.action_distr.eps, 1. - self.action_distr.eps)

        log_prob = reduce(distr.log_prob(scaled_target), '... d -> ...', 'sum')
        entropy = reduce(distr.entropy(), '... d -> ...', 'sum')
        return log_prob, entropy

    def get_discrete_log_probs_and_entropy(self, action_preds, target_actions):
        distr = Categorical(logits = action_preds)
        log_prob = distr.log_prob(target_actions)
        entropy = distr.entropy()
        return log_prob, entropy

    def get_log_probs_and_entropy(self, action_preds, target_actions):
        fn = self.get_continuous_log_probs_and_entropy if self.continuous_actions else self.get_discrete_log_probs_and_entropy
        return fn(action_preds, target_actions)

    def sample_actions(
        self,
        action_preds,
        temperature = 1.0,
        return_log_prob = False
    ):
        if self.continuous_actions:
            action = self.action_distr(action_preds, sample = temperature > 0., temperature = temperature)

            if not return_log_prob:
                return action

            log_probs = -self.action_distr(action_preds, target = action)
            log_probs = reduce(log_probs, '... d -> ...', 'sum')
            return action, log_probs

        if temperature <= 0.:
            action = action_preds.argmax(dim = -1)
            dist = Categorical(logits = action_preds)
            return (action, dist.log_prob(action)) if return_log_prob else action

        logits = safe_divide(action_preds, temperature)
        dist = Categorical(logits = logits)
        action = dist.sample()

        if not return_log_prob:
            return action

        return action, dist.log_prob(action)

    def get_action_preds(self, **kwargs):
        raise NotImplementedError

    def sample(
        self,
        temperature = 1.0,
        return_log_prob = False,
        **kwargs
    ):
        return_memories = kwargs.get('return_memories', False)
        preds = self.get_action_preds(**kwargs)

        next_memories = None
        if return_memories:
            preds, next_memories = preds

        out = self.sample_actions(preds, temperature, return_log_prob)

        if not return_memories:
            return out

        out = cast_tuple(out)
        return (*out, next_memories)

    def forward(self, target_actions = None, mask = None, masked_loss_average_mode = 'timestep', per_batch = False, **kwargs):
        preds = self.get_action_preds(**kwargs)

        if not exists(target_actions):
            return preds

        return self.compute_loss(preds, target_actions, mask = mask, masked_loss_average_mode = masked_loss_average_mode, per_batch = per_batch)

class ReflexiveActor(Actor):
    def __init__(
        self,
        dim_state_latent,
        dim_action,
        continuous_actions,
        hidden_dim = 256,
        action_eps = 1e-5,
        discount_factor: float | Tensor | None = 0.99,
        transition_risk_factor: float | Tensor | None = None,
        value_risk_factor: float | Tensor | None = None,
        discount_embedder: DiscountEmbedder | Module | None = None,
        transition_risk_embedder: TransitionRiskEmbedder | Module | None = None,
        value_risk_embedder: ValueRiskEmbedder | Module | None = None,
        risk_factor: float | Tensor | None = None, # deprecated aliases
        risk_embedder: Module | None = None
    ):
        transition_risk_factor = default(transition_risk_factor, risk_factor)
        transition_risk_embedder = default(transition_risk_embedder, risk_embedder)

        super().__init__(
            continuous_actions = continuous_actions,
            dim_action = dim_action,
            action_eps = action_eps,
            discount_factor = discount_factor,
            risk_factor = transition_risk_factor,
            value_risk_factor = value_risk_factor,
            dim = dim_state_latent,
            discount_embedder = discount_embedder,
            risk_embedder = transition_risk_embedder,
            value_risk_embedder = value_risk_embedder
        )
        dim_out = dim_action * 2 if continuous_actions else dim_action
        self.net = MLP(dim_state_latent, hidden_dim, dim_out)

    def get_action_preds(
        self,
        state_latents,
        actor_cond = None,
        discount = None,
        transition_risk = None,
        value_risk = None,
        return_memories = False,
        **kwargs
    ):
        discount_embed = self.get_discount_embed(state_latents, discount)
        risk_embed = self.get_transition_risk_embed(state_latents, transition_risk)
        value_risk_embed = self.get_value_risk_embed(state_latents, value_risk)
        state_latents = state_latents + discount_embed + risk_embed + value_risk_embed
        state_latents = add_actor_conditioning(state_latents, actor_cond)
        pred = self.net(state_latents)

        if not return_memories:
            return pred

        return pred, None

class TransformerActor(Actor):
    def __init__(
        self,
        dim,
        dim_state_latent,
        dim_action,
        dim_transition_action_input,
        continuous_actions,
        model: Module,
        num_sensory_views = 0,
        pass_sensory_hiddens = False,
        pass_world_model_hiddens = True,
        dropout_all_but_state_latents = 0.,
        action_eps = 1e-5,
        discount_factor: float | Tensor | None = 0.99,
        transition_risk_factor: float | Tensor | None = None,
        value_risk_factor: float | Tensor | None = None,
        discount_embedder: DiscountEmbedder | Module | None = None,
        transition_risk_embedder: TransitionRiskEmbedder | Module | None = None,
        value_risk_embedder: ValueRiskEmbedder | Module | None = None,
        risk_factor: float | Tensor | None = None, # deprecated aliases
        risk_embedder: Module | None = None
    ):
        transition_risk_factor = default(transition_risk_factor, risk_factor)
        transition_risk_embedder = default(transition_risk_embedder, risk_embedder)

        super().__init__(
            continuous_actions = continuous_actions,
            dim_action = dim_action,
            action_eps = action_eps,
            discount_factor = discount_factor,
            risk_factor = transition_risk_factor,
            value_risk_factor = value_risk_factor,
            dim = dim,
            discount_embedder = discount_embedder,
            risk_embedder = transition_risk_embedder,
            value_risk_embedder = value_risk_embedder
        )

        self.model = model

        self.dim = dim
        self.dim_action_input = dim_transition_action_input

        self.state_encoder = MLP(dim_state_latent + dim, dim)
        self.action_encoder = MLP(dim_transition_action_input + dim, dim)

        dim_out = dim_action * 2 if continuous_actions else dim_action
        self.to_action_pred = Sequential(RMSNorm(dim), LinearNoBias(dim, dim_out))

        self.pass_sensory_hiddens = pass_sensory_hiddens

        if pass_sensory_hiddens:
            self.to_sensory_hiddens = ModuleList([LinearNoBias(dim, dim) for _ in range(num_sensory_views)])

        self.pass_world_model_hiddens = pass_world_model_hiddens
        self.dropout_all_but_state_latents = dropout_all_but_state_latents
        self.has_dropout = dropout_all_but_state_latents > 0.

    def get_action_preds(
        self,
        state_latents,
        state_tokens = None,
        action_cond = None,
        action_tokens = None,
        sensory_layer_hiddens = None,
        world_model_hiddens = None,
        memories = None,
        return_memories = False,
        actor_cond = None,
        discount = None,
        transition_risk = None,
        value_risk = None,
        **kwargs
    ):
        batch, seq_len = state_latents.shape[:2]

        # condition dropout for unconditional seeding

        if self.has_dropout and self.training:
            if bernoulli(self.dropout_all_but_state_latents):
                state_tokens = None
                action_cond = None
                action_tokens = None
                sensory_layer_hiddens = None
                world_model_hiddens = None

        def default_zeros(t, feature_dim):
            return state_latents.new_zeros(*state_latents.shape[:-1], feature_dim) if not exists(t) else t[:, :seq_len]

        state_tokens = default_zeros(state_tokens, self.dim)
        discount_embed = self.get_discount_embed(state_tokens, discount)
        transition_risk_embed = self.get_transition_risk_embed(state_tokens, transition_risk)
        value_risk_embed = self.get_value_risk_embed(state_tokens, value_risk)
        state_tokens = state_tokens + discount_embed + transition_risk_embed + value_risk_embed
        state_tokens = add_actor_conditioning(state_tokens, actor_cond)

        # project

        actor_encoded_states = self.state_encoder(cat((state_tokens, state_latents), dim = -1))

        if not exists(action_cond):
            actor_tokens = actor_encoded_states
        else:
            action_cond = default_zeros(action_cond, self.dim_action_input)
            action_tokens = default_zeros(action_tokens, self.dim)
            actor_encoded_actions = self.action_encoder(cat((action_tokens, action_cond), dim = -1))

            actor_tokens = rearrange([actor_encoded_states, actor_encoded_actions], 'sa b n d -> b (n sa) d')

        # inject sensory hiddens and world model hiddens as past layers

        actor_seq_len = actor_tokens.shape[1]

        past_layers = []
        past_layers_mask = []

        has_actions = exists(action_cond)

        if self.pass_sensory_hiddens and exists(sensory_layer_hiddens):
            projected_sensory = [proj(h[:, :seq_len]) for proj, h in zip(self.to_sensory_hiddens, sensory_layer_hiddens)]

            if has_actions:
                sensory_past_layers = [rearrange([h, torch.zeros_like(h)], 'sa b n d -> b (n sa) d') for h in projected_sensory]
                sensory_mask = tensor([True, False], device = state_latents.device)
                sensory_mask = repeat(sensory_mask, 'sa -> b (n sa)', b = batch, n = seq_len)
            else:
                sensory_past_layers = projected_sensory
                sensory_mask = torch.ones((batch, seq_len), dtype = torch.bool, device = state_latents.device)

            past_layers.extend(sensory_past_layers)
            past_layers_mask.extend([sensory_mask] * len(sensory_past_layers))

        if self.pass_world_model_hiddens and exists(world_model_hiddens):
            detached_hiddens = tree_map_tensor(lambda t: t[:, :actor_seq_len], world_model_hiddens)
            past_layers.extend(detached_hiddens)

            wm_masks = [torch.ones((batch, t.shape[1]), dtype = torch.bool, device = t.device) for t in detached_hiddens]
            past_layers_mask.extend(wm_masks)

        past_layers = tuple(past_layers) if not is_empty(past_layers) else None
        past_layers_mask = tuple(past_layers_mask) if not is_empty(past_layers_mask) else None

        # evaluate

        actor_embed = self.model(
            actor_tokens,
            past_layers = past_layers,
            past_layers_mask = past_layers_mask,
            memories = memories,
            return_memories = return_memories
        )

        next_memory = None
        if return_memories:
            actor_embed, next_memory = actor_embed

        if actor_embed.shape[1] > seq_len:
            actor_embed, _ = rearrange(actor_embed, 'b (n sa) d -> sa b n d', sa = 2)

        pred = self.to_action_pred(actor_embed)

        if not return_memories:
            return pred

        return pred, next_memory

# agent / world model

# world model temporal compression helpers

def pool_actions(
    actions,
    temporal_compression = 1
):
    if not exists(actions):
        return actions

    action_len = actions.shape[1]

    if action_len == 0 or temporal_compression <= 1:
        return actions

    assert actions.is_floating_point(), 'actions being pooled under temporal compression must be in encoded or latent space, not raw discrete action space'

    compressed_len = action_len // temporal_compression
    if compressed_len == 0:
        return actions.narrow(1, 0, 0)

    actions_slice = actions.narrow(1, 0, compressed_len * temporal_compression)
    return reduce(actions_slice, 'b (t n) ... -> b t ...', 'mean', n = temporal_compression)

def slice_state_seq(
    states,
    start = 0,
    stop = None,
    step = 1
):
    return tree_map_tensor(lambda t: t[:, start:stop:step], states)

def compressed_lane_bounds(
    state_len,
    temporal_compression
):
    # number of compressed steps and the raw timestep offset they cover -
    # k complete chunks need states at 0, tc, ..., k * tc, so k = (state_len - 1) // tc

    compressed_len = (state_len - 1) // temporal_compression
    return compressed_len, temporal_compression * compressed_len

def extract_temporal_compressed_lanes(
    states,
    actions,
    mask = None,
    returns = None,
    rewards = None,
    dones = None,
    temporal_compression = 1
):
    if temporal_compression <= 1:
        return states, actions, mask, returns, rewards, dones

    state_len = first_tensor(states).shape[1]
    compressed_len, stop_offset = compressed_lane_bounds(state_len, temporal_compression)

    if compressed_len <= 0:
        return states, actions, mask, returns, rewards, dones

    states = slice_state_seq(states, start = 0, stop = stop_offset + 1, step = temporal_compression)
    actions = pool_actions(actions.narrow(1, 0, stop_offset), temporal_compression = temporal_compression)

    if exists(mask):
        mask = mask.narrow(1, 0, stop_offset + 1)[:, ::temporal_compression]

    if exists(returns):
        if is_tensor(returns):
            returns = returns.narrow(1, 0, stop_offset + 1)[:, ::temporal_compression] if returns.ndim >= 2 else returns
        elif isinstance(returns, (tuple, list)):
            returns = tuple(r.narrow(1, 0, stop_offset + 1)[:, ::temporal_compression] if (is_tensor(r) and r.ndim >= 2) else r for r in returns)

    if exists(rewards) and is_tensor(rewards) and rewards.ndim >= 2:
        # the chunk action covers `temporal_compression` raw steps - sum their rewards per chunk

        rewards = reduce(rewards.narrow(1, 0, stop_offset), 'b (t n) -> b t', 'sum', n = temporal_compression)

    if exists(dones) and is_tensor(dones) and dones.ndim >= 2:
        # the chunk transition is done if its last raw step is done

        dones = dones[:, temporal_compression - 1:stop_offset:temporal_compression]

    return states, actions, mask, returns, rewards, dones

# losses

# dynamic rollout loss weighting
# weight each rollout step by exp(-decay * cumulative loss of preceding steps), as errors compound through the dynamics model

def dynamic_rollout_loss_weights(
    step_losses, # (r b n)
    decay = 1.,
    dim = 0
):
    cum_step_losses = exclusive_cumsum(step_losses, dim = dim)
    return (-decay * cum_step_losses).exp()

# world model module

class WorldModel(Module):
    def __init__(
        self,
        model: Module | None = None,
        state_transition: Module | None = None,
        state_transition_for_planning: Module | None = None,
        dim_state_latent = None,
        dim_transition_action_input = None,
        state_latent_clamp_value = 10.,
        ema_beta = 0.95,
        probabilistic_state_transition = False,
        probabilistic_plan_state_transition = False,
        state_transition_eps = 1e-5,
        next_encoded_state_pred_loss_weight = 1.,
        plan_state_pred_loss_weight = 1.,
        reward_pred_loss_weight = 1.,
        discount_pred_loss_weight = 1.,
        reg_next_state_weight = 0.,
        reg_next_encoded_weight = 0.,
        transition_horizon = 8,
        state_transition_depth = 2,
        state_transition_heads = 4,
        state_transition_dim_head = 16,
        transition_lookahead = 1,
        temporal_compression = 1,
        q_num_bins = 128,
        q_min_value = -100.,
        q_max_value = 100.,
        q_use_symlog = True,
        q_frac_gradients = 0., # fraction of the Q head gradient flowing into the world model, like the value head
        to_q_pred: Module | None = None, # custom Q head MLP over (state latent, action cond)
        num_orthogonal_subspaces: int | None = None,
        orthogonal_loss_weight: float = 0.1,
        orthogonal_factor_activity_weight: float = 0.05,
        orthogonal_encoder_variance_weight: float = 0.02,
        orthogonal_min_std: float = 0.1,
        use_dynamic_rollout_loss_weighting: bool = False,
        dynamic_rollout_loss_decay: float = 1.
    ):
        super().__init__()

        self.use_dynamic_rollout_loss_weighting = use_dynamic_rollout_loss_weighting
        self.dynamic_rollout_loss_decay = dynamic_rollout_loss_decay

        # transformer backbone

        assert exists(model), 'model must be passed to WorldModel'
        self.model = model
        self.ema_model = EMA(model, beta = ema_beta)

        dim_model = model.dim

        # state transition - fast-lewm action-prefix transformer (or an MLP for classic one-step transitions)

        def create_transition(probabilistic):
            assert exists(dim_state_latent) and exists(dim_transition_action_input)
            dim_out = dim_state_latent * 2 if probabilistic else dim_state_latent

            if exists(state_transition) and not isinstance(state_transition, PrefixStateTransition):
                return MLP(dim_state_latent + dim_transition_action_input, *((dim_model * 2,) * 2), dim_out)

            return PrefixStateTransition(
                dim = dim_model,
                dim_state_latent = dim_state_latent,
                dim_transition_action_input = dim_transition_action_input,
                dim_out = dim_out,
                horizon = transition_horizon,
                depth = state_transition_depth,
                heads = state_transition_heads,
                dim_head = state_transition_dim_head,
                lookahead = transition_lookahead,
                temporal_compression = temporal_compression
            )

        if not exists(state_transition):
            state_transition = create_transition(probabilistic_state_transition)

        if not exists(state_transition_for_planning):
            state_transition_for_planning = create_transition(probabilistic_plan_state_transition)

        self.state_transition = state_transition
        self.state_transition_for_planning = state_transition_for_planning

        self.transition_is_prefix = isinstance(state_transition, PrefixStateTransition)
        assert self.transition_is_prefix == isinstance(state_transition_for_planning, PrefixStateTransition), 'state_transition and state_transition_for_planning must be of the same type'

        forward_method_names = ('predict',) if self.transition_is_prefix else tuple()

        self.ema_state_transition = EMA(state_transition, beta = ema_beta, forward_method_names = forward_method_names)
        self.ema_state_transition_for_planning = EMA(state_transition_for_planning, beta = ema_beta, forward_method_names = forward_method_names)

        self.to_next_encoded_state_pred = MLP(dim_state_latent + dim_transition_action_input, *((dim_model * 2,) * 2), dim_model)

        # reward and continuation heads - per-transition scalar reward and continuation probability
        # (Hafner/Dreamer, BCE vs 1 - done), for rollout-return fitness with termination gating

        self.to_reward_pred = MLP(dim_state_latent + dim_transition_action_input, *((dim_model * 2,) * 2), 1)
        self.to_discount_pred = MLP(dim_state_latent + dim_transition_action_input, *((dim_model * 2,) * 2), 1)

        # Q head - HL-Gauss critic over (state latent, action cond) for Q-filtered seeding
        # Giridhar et al. https://arxiv.org/abs/2608.21204

        self.to_q_pred = default(to_q_pred, MLP(dim_state_latent + dim_transition_action_input, *((dim_model * 2,) * 2), q_num_bins))
        self.ema_to_q_pred = EMA(self.to_q_pred, beta = ema_beta)
        self.q_frac_gradient = FracGradient(q_frac_gradients)
        self.q_hl_gauss = HLGaussLoss(min_value = q_min_value, max_value = q_max_value, num_bins = q_num_bins, use_symlog = q_use_symlog)

        # probabilistic readouts

        self.probabilistic_state_transition = probabilistic_state_transition
        self.probabilistic_plan_state_transition = probabilistic_plan_state_transition

        if probabilistic_state_transition:
            self.state_transition_beta_distr = BetaDistrReadout(source_range = (-state_latent_clamp_value, state_latent_clamp_value), eps = state_transition_eps)

        if probabilistic_plan_state_transition:
            self.plan_state_transition_beta_distr = BetaDistrReadout(source_range = (-state_latent_clamp_value, state_latent_clamp_value), eps = state_transition_eps)

        # loss weights

        self.next_encoded_state_pred_loss_weight = next_encoded_state_pred_loss_weight
        self.plan_state_pred_loss_weight = plan_state_pred_loss_weight
        self.reward_pred_loss_weight = reward_pred_loss_weight
        self.discount_pred_loss_weight = discount_pred_loss_weight
        self.reg_next_state_weight = reg_next_state_weight
        self.reg_next_encoded_weight = reg_next_encoded_weight

        # orthogonal subspaces

        self.has_orthogonal_subspaces = exists(num_orthogonal_subspaces) and num_orthogonal_subspaces > 0

        self.orthogonal_subspaces = OrthogonalSubspaces(
            dim = dim_state_latent,
            num_subspaces = num_orthogonal_subspaces
        ) if self.has_orthogonal_subspaces else None

        self.orthogonal_loss_weight = orthogonal_loss_weight
        self.orthogonal_factor_activity_weight = orthogonal_factor_activity_weight
        self.orthogonal_encoder_variance_weight = orthogonal_encoder_variance_weight
        self.orthogonal_min_std = orthogonal_min_std

        # temporal compression (hierarchical state transition & chunked action planning)

        self.temporal_compression = temporal_compression
        self.has_temporal_compression = temporal_compression > 1

        self.register_buffer('zero', tensor(0.), persistent = False)

    def update(self):
        self.ema_model.update()
        self.ema_state_transition.update()
        self.ema_state_transition_for_planning.update()
        self.ema_to_q_pred.update()

    def q_value(self, state_latents, action_cond):
        # EMA read - scalar Q expectation over the HL-Gauss bins
        logits = self.ema_to_q_pred((state_latents, action_cond))
        return self.q_hl_gauss(logits)

    def q_logits(self, state_latents, action_cond):
        return self.to_q_pred((self.q_frac_gradient(state_latents), action_cond))

    def q_loss(self, logits, returns, mask = None, reduction = None):
        return self.q_hl_gauss(logits, returns, mask = mask, reduction = reduction)

    def apply_transition_residual(self, state_latents, residuals):
        # residual prediction - a plain latent-space residual, or per-factor residuals
        # synthesized through the orthogonal subspaces when OPF is enabled

        if not self.has_orthogonal_subspaces:
            return state_latents + residuals

        return self.orthogonal_subspaces.add_residual(state_latents, residuals)

    def _compute_transition_loss(
        self,
        transition,
        state_latents,
        action_cond,
        next_target_state_latents,
        valid_target_mask,
        probabilistic,
        beta_distr
    ):
        # fast-lewm style - transformer over action prefixes, multi-horizon supervision

        if self.transition_is_prefix:
            pred_logits, mask = transition(state_latents, action_cond, valid_target_mask = valid_target_mask)

            num_windows, h = pred_logits.shape[1], pred_logits.shape[2]
            lookahead = getattr(transition, 'lookahead', 1)

            anchor_windows = rearrange(state_latents[:, :num_windows * h:h], 'b w d -> b w 1 d')

            if lookahead > 1:
                # mtp - level k of each prefix supervises the next state latent k steps out, padded at the tail

                padded_targets = F.pad(next_target_state_latents, (0, 0, 0, lookahead - 1))
                target_windows = stack([
                    rearrange(padded_targets[:, k : k + num_windows * h], 'b (w h) d -> b w h d', h = h)
                    for k in range(lookahead)
                ], dim = 3) # (b, w, h, l, d)

                anchor_windows = rearrange(anchor_windows, 'b w 1 d -> b w 1 1 d')
            else:
                target_windows = rearrange(next_target_state_latents[:, :num_windows * h], 'b (w h) d -> b w h d', h = h)

            if probabilistic:
                loss = beta_distr(pred_logits, target = target_windows.detach()).sum(dim = -1)
                pred = beta_distr(pred_logits)
            elif self.has_orthogonal_subspaces:
                # opf - each output block predicts one factor's delta; synthesize with the pseudoinverse

                subspaces = self.orthogonal_subspaces
                pred_factors = subspaces.residual_factors(anchor_windows, pred_logits)
                target_factors = subspaces.project(target_windows.detach())
                loss = reduce(F.mse_loss(pred_factors, target_factors, reduction = 'none'), '... k r -> ...', 'mean')
                pred = subspaces.compose(pred_factors)
            else:
                pred = anchor_windows + pred_logits
                loss_pattern = 'b w h l d -> b w h l' if lookahead > 1 else 'b w h d -> b w h'
                loss = reduce(F.smooth_l1_loss(pred, target_windows.detach(), reduction = 'none'), loss_pattern, 'mean')

            if self.use_dynamic_rollout_loss_weighting and lookahead > 1:
                step_losses = rearrange(loss, 'b w h l -> l (b w h)')
                weights = dynamic_rollout_loss_weights(step_losses, decay = self.dynamic_rollout_loss_decay, dim = 0)
                loss = loss * rearrange(weights.detach(), 'l (b w h) -> b w h l', b = loss.shape[0], w = loss.shape[1], h = loss.shape[2])

            return loss, pred, mask

        # classic one-step MLP transition

        if probabilistic:
            pred_logits = transition((state_latents, action_cond))
            loss = beta_distr(pred_logits, target = next_target_state_latents.detach()).sum(dim = -1)
            pred = beta_distr(pred_logits)
        elif self.has_orthogonal_subspaces:
            pred_residual = transition((state_latents, action_cond))

            subspaces = self.orthogonal_subspaces
            pred_factors = subspaces.residual_factors(state_latents, pred_residual)
            target_factors = subspaces.project(next_target_state_latents.detach())
            loss = reduce(F.mse_loss(pred_factors, target_factors, reduction = 'none'), '... k r -> ...', 'mean')
            pred = subspaces.compose(pred_factors)
        else:
            pred_residual = transition((state_latents, action_cond))
            pred = state_latents + pred_residual
            loss = F.smooth_l1_loss(pred, next_target_state_latents.detach(), reduction = 'none')

        return loss, pred, valid_target_mask

    def forward(
        self,
        tokens,
        action_cond,
        ema_encoded_state,
        to_state_latent: Callable,
        mask = None,
        valid_target_mask = None,
        masked_loss_average_mode: str = 'timestep',
        reg: Module | None = None,
        past_layers = None,
        past_layers_mask = None,
        model_memories = None,
        prepend_memories = None,
        has_episodic_mem: bool = False,
        episodic_mems = None,
        return_per_sample_loss: bool = False,
        prepend_embeds = None,
        excise_prepend_embeds = False,
        transition_action_cond = None,
        rewards = None,
        dones = None
    ):
        batch = tokens.shape[0]

        if has_episodic_mem and not exists(model_memories) and exists(episodic_mems):
            prepend_memories = episodic_mems(batch)

        (embeds, world_model_hiddens), next_model_memories = self.model(
            tokens,
            past_layers = past_layers,
            past_layers_mask = past_layers_mask,
            return_hiddens = True,
            memories = model_memories,
            prepend_memories = prepend_memories,
            return_memories = True,
            prepend_embeds = prepend_embeds,
            excise_prepend_embeds = excise_prepend_embeds
        )

        target_embeds = self.ema_model(
            tokens,
            prepend_memories = prepend_memories,
            prepend_embeds = prepend_embeds,
            excise_prepend_embeds = excise_prepend_embeds
        )

        target_state_embeds, _ = rearrange(target_embeds, 'b (n sa) d -> sa b n d', sa = 2)
        target_state_latents_full = to_state_latent(target_state_embeds)
        next_target_state_latents = target_state_latents_full[:, 1:]

        state_embeds_full, action_embeds_full = rearrange(embeds, 'b (n sa) d -> sa b n d', sa = 2)
        state_latents_full = to_state_latent(state_embeds_full)

        if state_embeds_full.shape[1] < 2:
            wm_loss_breakdown = WorldModelLoss(
                self.zero, self.zero, self.zero, self.zero, self.zero, self.zero, self.zero, self.zero, self.zero, self.zero
            )
            outputs = dict(
                embeds = embeds,
                world_model_hiddens = world_model_hiddens,
                next_model_memories = next_model_memories,
                state_embeds_full = state_embeds_full,
                state_latents_full = state_latents_full,
                target_state_latents_full = target_state_latents_full,
                state_latents = state_latents_full,
                action_cond = action_cond,
                next_state_pred = None,
                plan_state_pred = None,
                pred_next_encoded_state = None,
                plan_state_transition_loss = None,
                next_encoded_state_loss = None
            )
            return (self.zero, wm_loss_breakdown), outputs

        action_cond_full = action_cond
        state_embeds, state_latents, action_embeds = (t[:, :-1] for t in (state_embeds_full, state_latents_full, action_embeds_full))

        action_cond = action_cond[:, :state_latents.shape[1]]
        transition_action_cond = default(transition_action_cond, action_cond)

        state_transition_loss, next_state_pred, transition_mask = self._compute_transition_loss(
            self.state_transition,
            state_latents,
            transition_action_cond,
            next_target_state_latents,
            valid_target_mask,
            self.probabilistic_state_transition,
            getattr(self, 'state_transition_beta_distr', None)
        )

        plan_state_transition_loss, plan_state_pred, plan_transition_mask = self._compute_transition_loss(
            self.state_transition_for_planning,
            state_latents,
            transition_action_cond,
            next_target_state_latents,
            valid_target_mask,
            self.probabilistic_plan_state_transition,
            getattr(self, 'plan_state_transition_beta_distr', None)
        )

        pred_next_encoded_state = self.to_next_encoded_state_pred((state_latents, action_cond))

        next_ema_encoded_state_target = ema_encoded_state[:, 1:].contiguous()

        raw_next_encoded_loss = F.smooth_l1_loss(pred_next_encoded_state, next_ema_encoded_state_target.detach(), reduction = 'none')

        if return_per_sample_loss:
            loss_dim = tuple(range(1, state_transition_loss.ndim))
            next_state_latent_pred_loss = masked_mean(state_transition_loss, transition_mask, dim = loss_dim, average_mode = masked_loss_average_mode)
            plan_state_pred_loss = masked_mean(plan_state_transition_loss, plan_transition_mask, dim = loss_dim, average_mode = masked_loss_average_mode)
            next_encoded_state_pred_loss = masked_mean(raw_next_encoded_loss, valid_target_mask, dim = loss_dim, average_mode = masked_loss_average_mode)
        else:
            next_state_latent_pred_loss = masked_mean(state_transition_loss, transition_mask, average_mode = masked_loss_average_mode)
            plan_state_pred_loss = masked_mean(plan_state_transition_loss, plan_transition_mask, average_mode = masked_loss_average_mode)
            next_encoded_state_pred_loss = masked_mean(raw_next_encoded_loss, valid_target_mask, average_mode = masked_loss_average_mode)

        # reward and continuation heads - smooth-l1 onto the reward of each transition, BCE onto
        # 1 - done for the continuation (Hafner/Dreamer)

        reward_pred_loss = self.zero
        discount_pred_loss = self.zero
        reward_mask = default(mask, valid_target_mask) if action_cond_full.shape[1] >= state_latents_full.shape[1] else default(valid_target_mask, mask)

        if exists(rewards):
            reward_len = min(state_latents_full.shape[1], action_cond_full.shape[1], rewards.shape[1])
            pred_rewards = rearrange(self.to_reward_pred((state_latents_full[:, :reward_len], action_cond_full[:, :reward_len])), '... 1 -> ...')
            target_rewards = rewards[:, :reward_len].detach()
            reward_pred_loss = masked_mean(F.smooth_l1_loss(pred_rewards, target_rewards, reduction = 'none'), reward_mask[:, :reward_len] if exists(reward_mask) else None, average_mode = masked_loss_average_mode)

        if exists(dones):
            done_len = min(state_latents_full.shape[1], action_cond_full.shape[1], dones.shape[1])
            pred_discount_logits = rearrange(self.to_discount_pred((state_latents_full[:, :done_len], action_cond_full[:, :done_len])), '... 1 -> ...')
            target_continuation = (1. - dones.float())[:, :done_len].detach()
            discount_pred_loss = masked_mean(F.binary_cross_entropy_with_logits(pred_discount_logits, target_continuation, reduction = 'none'), reward_mask[:, :done_len] if exists(reward_mask) else None, average_mode = masked_loss_average_mode)

        reg_next_state_loss = self.zero
        reg_next_encoded_loss = self.zero

        if exists(reg):
            if self.reg_next_state_weight > 0.:
                reg_target = next_state_pred[:, :, :1] if self.transition_is_prefix else next_state_pred
                reg_target = reg_target[..., 0, :] if reg_target.ndim == 5 else reg_target
                reg_next_state_loss = reg(reg_target)

            if self.reg_next_encoded_weight > 0.:
                reg_next_encoded_loss = reg(pred_next_encoded_state)

        orthogonal_loss = self.zero
        orthogonal_factor_activity_loss = self.zero
        orthogonal_encoder_variance_loss = self.zero

        if self.has_orthogonal_subspaces:
            orthogonal_loss = self.orthogonal_subspaces.orthogonal_loss()
            orthogonal_factor_activity_loss = factor_activity_loss(
                self.orthogonal_subspaces.project(next_target_state_latents.detach()),
                min_std = self.orthogonal_min_std
            )
            orthogonal_encoder_variance_loss = encoder_variance_loss(
                state_latents,
                min_std = self.orthogonal_min_std
            )

        total_wm_loss = (
            next_state_latent_pred_loss +
            plan_state_pred_loss * self.plan_state_pred_loss_weight +
            next_encoded_state_pred_loss * self.next_encoded_state_pred_loss_weight +
            reward_pred_loss * self.reward_pred_loss_weight +
            discount_pred_loss * self.discount_pred_loss_weight +
            reg_next_state_loss * self.reg_next_state_weight +
            reg_next_encoded_loss * self.reg_next_encoded_weight +
            orthogonal_loss * self.orthogonal_loss_weight +
            orthogonal_factor_activity_loss * self.orthogonal_factor_activity_weight +
            orthogonal_encoder_variance_loss * self.orthogonal_encoder_variance_weight
        )

        wm_loss_breakdown = WorldModelLoss(
            next_state_latent_pred_loss,
            plan_state_pred_loss,
            next_encoded_state_pred_loss,
            reward_pred_loss,
            discount_pred_loss,
            reg_next_state_loss,
            reg_next_encoded_loss,
            orthogonal_loss,
            orthogonal_factor_activity_loss,
            orthogonal_encoder_variance_loss
        )

        outputs = dict(
            embeds = embeds,
            world_model_hiddens = world_model_hiddens,
            next_model_memories = next_model_memories,
            state_embeds_full = state_embeds_full,
            action_embeds_full = action_embeds_full,
            state_embeds = state_embeds,
            action_embeds = action_embeds,
            state_latents_full = state_latents_full,
            target_state_latents_full = target_state_latents_full,
            state_latents = state_latents,
            action_cond = action_cond,
            next_state_pred = next_state_pred,
            plan_state_pred = plan_state_pred,
            pred_next_encoded_state = pred_next_encoded_state,
            plan_state_transition_loss = plan_state_transition_loss.detach(),
            next_encoded_state_loss = raw_next_encoded_loss.detach()
        )

        return (total_wm_loss, wm_loss_breakdown), outputs

    def loss_jvp(
        self,
        tangent: dict[str, Tensor],
        *args,
        **kwargs
    ):
        # per sample loss and its directional derivative along a parameter tangent

        params = {
            name: param.detach()
            for name, param in self.named_parameters()
            if param.requires_grad and name in tangent
        }

        tangent = {name: tangent[name] for name in params}

        def functional_loss(p):
            (loss, _), _ = functional_call(self, p, args, dict(kwargs, return_per_sample_loss = True))
            return loss

        loss, loss_tangent = jvp(functional_loss, (params,), (tangent,))

        return loss, loss_tangent.detach()

# agent

class Agent(Module):

    def __init__(
        self,
        *,
        state_encoder: Module | ModuleList | list[Module] | tuple[Module, ...],
        action_encoder: Module,
        world_model: Module | WorldModel | None = None,
        model: Module | None = None,
        num_world_models: int = 1,
        action_decoder: Module | None = None,
        state_transition: Module | None = None,
        state_transition_for_planning: Module | None = None,
        transition_action_space: Literal['raw', 'local', 'global'] = 'raw',
        dim_action_latent = None,
        dim_state_latent = None,
        state_latent_clamp_value = 10.,
        ema_beta = 0.95,
        actors: dict[str, Module] | None = None,
        add_reflexive_actor = False,
        add_transformer_actor = False,
        actor_model: Module | None = None,
        pass_world_model_hiddens_to_actor = True,
        pass_sensory_hiddens_to_actor = False,
        sensory_dropout_prob = 0.,
        use_structured_sensory_dropout = False,
        structured_sensory_dropout_keep_prob = 0.1,
        actor_dropout_all_but_state_latents = 0.,
        actor_residual_state_encoder = False,
        actor_loss_weights: float | dict[str, float] = 1.,
        dim_action = None,
        continuous_actions = True,
        action_eps = 1e-5,
        action_recon_loss_weight = 1.,
        next_encoded_state_pred_loss_weight = 1.,
        plan_state_pred_loss_weight = 1.,
        reward_pred_loss_weight = 1.,
        discount_pred_loss_weight = 1.,
        value_loss_weight = 1.,
        masked_loss_average_mode = 'timestep',
        discount_factor = 0.99,
        transition_risk_factor: float | None = None,
        risk_factor: float | None = None, # deprecated alias for transition_risk_factor
        value_risk_factor: float | None = None,
        value_network_type = 'value', # 'value' | 'ensemble' | 'distributional' | 'mean_variance' | 'flow'
        num_value_heads = 5,
        num_value_quantiles = 32,
        value_flow_steps = 8,
        value_flow_num_samples = 16,
        value_bootstrap_frac = 0.8, # ensemble heads each see a bernoulli-subset of the batch (Osband et al. 2016)
        pass_sensory_hiddens_to_world_model = False,
        frac_gradients = 0.,
        reg_next_state_weight = 0.,
        reg_next_encoded_weight = 0.,
        action_latent_wasserstein_loss_weight = 0.,
        temporal_straightening_loss_weight = 0.,
        align_pre_state_action_repr_loss_weight = 0.,
        align_pre_state_action_repr_sigreg_weight = 0.,
        learn_goal_generator = False,
        goal_loss_weight = 1.,
        returns_norm_momentum = 0.01,
        probabilistic_state_transition = False,
        probabilistic_plan_state_transition = False,
        state_transition_eps = 1e-5,
        transition_horizon = 8,
        state_transition_depth = 2,
        state_transition_heads = 4,
        state_transition_dim_head = 16,
        transition_lookahead = 1,
        reg: Module | None = None,
        reg_loss_kwargs: dict | None = None,
        state_linear_rnn_depth = 1,
        action_linear_rnn_depth = 1,
        use_perception_film = False,
        num_sensory_views: tuple[int, ...] | None = None,
        cross_sensory_align_pairs: list[tuple[int, int]] | None = None,
        cross_sensory_align_loss_weight: float = 1.,
        cross_sensory_align_sigreg_weight: float = 0.,
        intrinsics: Module | list[Module] | ModuleList | tuple[Module, ...] | None = None,
        intrinsic_loss_weight: float = 1.,
        intrinsic_frac_gradient: float | Sequence[float] = 0.,
        episodic_mem_len = 0,
        temporal_compression: int | Sequence[int] = 1,
        q_frac_gradients = 0., # fraction of the Q head gradient flowing into the world model, like the value head
        to_q_pred: Module | None = None, # custom Q head MLP over (state latent, action cond)
        num_orthogonal_subspaces: int | None = None,
        orthogonal_loss_weight: float = 0.1,
        orthogonal_factor_activity_weight: float = 0.05,
        orthogonal_encoder_variance_weight: float = 0.02,
        orthogonal_min_std: float = 0.1,
        use_dynamic_rollout_loss_weighting: bool = False,
        dynamic_rollout_loss_decay: float = 1.,
        use_diayn = False,
        num_skills = 8,
        dim_skill = 32,
        diayn_l2norm_skills = False,
        diayn_discriminator_depth = 2,
        # universal successor features - reward-free TD off the final contextual state latent
        use_usf = False,
        usf_loss_weight = 0.1,
        usf_hidden_dim = None,
        usf_ema_beta = None,
        usf_discount_factor = None,
        usf_frac_gradient = 0.,
        usf_reg_weight = 0.,
        # perception ssl (levjepa)
        perception_ssl: bool | Module | Sequence[Module | None] | None = None,
        perception_ssl_loss_weight: float = 1.,
        perception_ssl_kwargs: dict | None = None,
        # accretive world-model anchoring (pins e & z against O(d) rotational drift)
        use_anchor = False,
        anchor_loss_weight = 2.,
        anchor_every = 4,
        anchor_kwargs: dict | None = None
    ):
        super().__init__()

        # dimensions

        self.dim_action = dim_action

        dim = model.dim
        dim_state_latent = default(dim_state_latent, dim)
        dim_action_latent = default(dim_action_latent, dim)

        self.dim_state_latent = dim_state_latent
        self.dim_action_latent = dim_action_latent
        self.state_latent_clamp_value = state_latent_clamp_value
        self.has_state_latent_clamp = state_latent_clamp_value > 0.

        self.has_episodic_mem = episodic_mem_len > 0
        if self.has_episodic_mem:
            self.episodic_mems = EpisodicMemories(
                depth = model.depth,
                heads = model.heads,
                seq_len = episodic_mem_len,
                dim_head = model.dim_head
            )

        # handle state encoders, possibly multiple states and views

        if not isinstance(state_encoder, (list, tuple, ModuleList)):
            state_encoder = [state_encoder]

        self.state_encoder = ModuleList(state_encoder)

        if not exists(num_sensory_views):
            num_sensory_views = (1,) * len(self.state_encoder)

        assert len(num_sensory_views) == len(self.state_encoder)
        self.num_sensory_views = num_sensory_views

        self.view_embs = nn.ParameterList([SmallInitEmbed((v, dim)) if v > 1 else None for v in self.num_sensory_views])

        total_sensory_views = sum(self.num_sensory_views)
        self.sensory_mask_tokens = nn.ParameterList([SmallInitEmbed(dim) for _ in range(total_sensory_views)])

        self.sensory_dropout_prob = sensory_dropout_prob
        self.has_sensory_dropout = sensory_dropout_prob > 0.

        self.use_structured_sensory_dropout = use_structured_sensory_dropout
        self.structured_sensory_dropout_keep_prob = structured_sensory_dropout_keep_prob

        assert not (self.has_sensory_dropout and len(self.state_encoder) == 1), 'sensory dropout is only allowed when there are multiple senses'
        assert not (self.use_structured_sensory_dropout and len(self.state_encoder) == 1), 'structured sensory dropout is only allowed when there are multiple senses'

        self.use_perception_film = use_perception_film
        if use_perception_film:
            self.perception_film = FiLM(dim)

        self.only_ttt_updateable_params = ('perception_film',) if use_perception_film else tuple()

        if pass_sensory_hiddens_to_world_model:
            assert len(self.state_encoder) > 1, 'passing sensory layers to attention residual requires more than one modality'

        self.action_encoder = action_encoder

        # initial linear rnns before attending

        self.state_linear_rnn = minGRUBlocks(dim = dim, depth = state_linear_rnn_depth)
        self.action_linear_rnn = minGRUBlocks(dim = dim, depth = action_linear_rnn_depth)

        # the learnt state transition for the world model

        # different types of action spaces for the transition

        if transition_action_space == 'raw': # raw actions from -1. to 1., only for continuous actions
            assert continuous_actions and exists(dim_action)

            dim_transition_action_input = dim_action
            need_learned_action_decoder = False

        elif transition_action_space in ('local', 'global'):
            dim_transition_action_input = dim_action_latent
            need_learned_action_decoder = True

        else:
            raise ValueError('unknown state transition action space')

        self.transition_action_space = transition_action_space
        self.is_transition_action_space_raw = transition_action_space == 'raw'
        self.has_action_latents = not self.is_transition_action_space_raw

        assert not (not self.has_action_latents and action_latent_wasserstein_loss_weight > 0.), 'uniform wasserstein loss on action latents can only be used if there are action latents'

        assert xnor(need_learned_action_decoder, exists(action_decoder)), 'you need to pass in the action_decoder'

        self.dim_transition_action_input = dim_transition_action_input

        # maybe action decoding

        self.action_decoder = default(action_decoder, nn.Identity())
        self.need_learned_action_decoder = need_learned_action_decoder

        # projection to latents

        self.to_state_latent = Sequential(RMSNorm(dim), LinearNoBias(dim, dim_state_latent), SoftClamp(state_latent_clamp_value))
        self.to_action_latent = Sequential(RMSNorm(dim), LinearNoBias(dim, dim_action_latent), nn.Tanh())

        self.ema_state_encoder = ModuleList([EMA(enc, beta = ema_beta) for enc in self.state_encoder])

        # instantiate world_models

        temporal_compressions = cast_tuple(temporal_compression)

        if len(temporal_compressions) > 1:
            num_world_models = len(temporal_compressions)

        assert num_world_models >= 1, 'num_world_models must be at least 1'
        self.num_world_models = num_world_models
        self.q_optimizer = None

        if exists(world_model):
            if isinstance(world_model, (list, tuple, ModuleList)):
                world_models = list(world_model)
            else:
                world_models = [world_model] + [copy.deepcopy(world_model) for _ in range(num_world_models - 1)]
        else:
            world_models = [
                WorldModel(
                    model = copy.deepcopy(model) if idx > 0 else model,
                    state_transition = copy.deepcopy(state_transition) if (exists(state_transition) and idx > 0) else state_transition,
                    state_transition_for_planning = copy.deepcopy(state_transition_for_planning) if (exists(state_transition_for_planning) and idx > 0) else state_transition_for_planning,
                    dim_state_latent = dim_state_latent,
                    dim_transition_action_input = dim_transition_action_input,
                    state_latent_clamp_value = state_latent_clamp_value,
                    ema_beta = ema_beta,
                    probabilistic_state_transition = probabilistic_state_transition,
                    probabilistic_plan_state_transition = probabilistic_plan_state_transition,
                    state_transition_eps = state_transition_eps,
                    next_encoded_state_pred_loss_weight = next_encoded_state_pred_loss_weight,
                    plan_state_pred_loss_weight = plan_state_pred_loss_weight,
                    reward_pred_loss_weight = reward_pred_loss_weight,
                    discount_pred_loss_weight = discount_pred_loss_weight,
                    reg_next_state_weight = reg_next_state_weight,
                    reg_next_encoded_weight = reg_next_encoded_weight,
                    transition_horizon = transition_horizon,
                    state_transition_depth = state_transition_depth,
                    state_transition_heads = state_transition_heads,
                    state_transition_dim_head = state_transition_dim_head,
                    transition_lookahead = transition_lookahead,
                    temporal_compression = temporal_compressions[idx if idx < len(temporal_compressions) else 0],
                    q_frac_gradients = q_frac_gradients,
                    to_q_pred = copy.deepcopy(to_q_pred) if (exists(to_q_pred) and idx > 0) else to_q_pred,
                    num_orthogonal_subspaces = num_orthogonal_subspaces,
                    orthogonal_loss_weight = orthogonal_loss_weight,
                    orthogonal_factor_activity_weight = orthogonal_factor_activity_weight,
                    orthogonal_encoder_variance_weight = orthogonal_encoder_variance_weight,
                    orthogonal_min_std = orthogonal_min_std,
                    use_dynamic_rollout_loss_weighting = use_dynamic_rollout_loss_weighting,
                    dynamic_rollout_loss_decay = dynamic_rollout_loss_decay
                ) for idx in range(num_world_models)
            ]

        self.world_models = ModuleList(world_models)

        # discount & risk embedders - the transition (aleatoric / dynamics) risk and the
        # value (epistemic / value-uncertainty) risk each condition through their own
        # embedder, so both can be taken into account separately with different values

        transition_risk_factor = default(transition_risk_factor, risk_factor)

        assert not exists(transition_risk_factor) or probabilistic_state_transition

        self.discount_factor = discount_factor
        self.transition_risk_factor = transition_risk_factor
        self.risk_factor = transition_risk_factor # deprecated alias
        self.value_risk_factor = value_risk_factor

        discount_embedder = DiscountEmbedder(dim) if exists(discount_factor) else None
        transition_risk_embedder = TransitionRiskEmbedder(dim) if exists(transition_risk_factor) else None
        value_risk_embedder = ValueRiskEmbedder(dim) if exists(value_risk_factor) else None

        # actors

        actors = dict(default(actors, dict()))

        if add_reflexive_actor:
            actors['reflexive'] = ReflexiveActor(
                dim_state_latent = dim_state_latent,
                dim_action = dim_action,
                continuous_actions = continuous_actions,
                action_eps = action_eps,
                discount_factor = discount_factor,
                transition_risk_factor = transition_risk_factor,
                value_risk_factor = value_risk_factor,
                discount_embedder = discount_embedder,
                transition_risk_embedder = transition_risk_embedder,
                value_risk_embedder = value_risk_embedder
            )

        if add_transformer_actor:
            assert exists(actor_model), 'actor_model must be provided if add_transformer_actor is True'

            num_views = len(self.state_encoder)

            actors['transformer'] = TransformerActor(
                dim = dim_state_latent,
                dim_state_latent = dim_state_latent,
                dim_action = dim_action,
                dim_transition_action_input = dim_action_latent if transition_action_space != 'raw' else dim_action,
                continuous_actions = continuous_actions,
                model = actor_model,
                num_sensory_views = num_views,
                pass_sensory_hiddens = pass_sensory_hiddens_to_actor,
                pass_world_model_hiddens = pass_world_model_hiddens_to_actor,
                dropout_all_but_state_latents = actor_dropout_all_but_state_latents,
                action_eps = action_eps,
                discount_factor = discount_factor,
                transition_risk_factor = transition_risk_factor,
                value_risk_factor = value_risk_factor,
                discount_embedder = discount_embedder,
                transition_risk_embedder = transition_risk_embedder,
                value_risk_embedder = value_risk_embedder
            )

        self.actor_residual_state_encoder = actor_residual_state_encoder

        self.actors = ModuleDict(actors)
        self.actor_state_encoders = ModuleDict({
            name: copy.deepcopy(self.state_encoder) for name in actors
        })
        self.has_actors = len(actors) > 0

        if not isinstance(actor_loss_weights, dict):
            actor_loss_weights = {name: actor_loss_weights for name in actors}

        self.actor_loss_weights = actor_loss_weights

        self.pass_sensory_hiddens_to_world_model = pass_sensory_hiddens_to_world_model

        self.continuous_actions = continuous_actions
        self.action_eps = action_eps

        # value head

        self.value_network = create_value_network(
            value_network_type,
            dim = dim,
            dim_state_latent = dim_state_latent,
            discount_factor = discount_factor,
            transition_risk_factor = transition_risk_factor,
            value_risk_factor = value_risk_factor,
            ema_beta = ema_beta,
            discount_embedder = discount_embedder,
            transition_risk_embedder = transition_risk_embedder,
            value_risk_embedder = value_risk_embedder,
            num_heads = num_value_heads,
            num_quantiles = num_value_quantiles,
            num_steps = value_flow_steps,
            num_samples = value_flow_num_samples,
            bootstrap_frac = value_bootstrap_frac
        )
        self.value_network_type = value_network_type
        self.value_state_encoder = copy.deepcopy(self.state_encoder)
        self.frac_gradient = FracGradient(frac_gradients)

        # loss related

        self.masked_loss_average_mode = masked_loss_average_mode

        self.next_encoded_state_pred_loss_weight = next_encoded_state_pred_loss_weight
        self.plan_state_pred_loss_weight = plan_state_pred_loss_weight

        self.action_recon_loss_weight = action_recon_loss_weight

        self.value_loss_weight = value_loss_weight

        self.action_latent_wasserstein_loss_weight = action_latent_wasserstein_loss_weight

        # experimental alignment between states and actions
        # note: one's actions is a special modality, should be contrasted with other actions in multiagent setting

        self.align_pre_state_action_repr_loss_weight = align_pre_state_action_repr_loss_weight
        self.align_pre_state_action_repr_sigreg_weight = align_pre_state_action_repr_sigreg_weight

        self.has_align_pre_state_action_repr_loss = align_pre_state_action_repr_loss_weight > 0.
        self.has_align_pre_state_action_repr_sigreg = align_pre_state_action_repr_sigreg_weight > 0.

        if self.has_align_pre_state_action_repr_loss:
            self.state_to_action_pred = MLP(dim, *((dim * 2,) * 2), dim)
            self.action_to_state_pred = MLP(dim, *((dim * 2,) * 2), dim)

        # cross sensory alignment (vljepa method)

        self.cross_sensory_align_pairs = cross_sensory_align_pairs
        self.cross_sensory_align_loss_weight = cross_sensory_align_loss_weight
        self.cross_sensory_align_sigreg_weight = cross_sensory_align_sigreg_weight

        self.has_cross_sensory_align = exists(cross_sensory_align_pairs) and len(cross_sensory_align_pairs) > 0
        self.has_cross_sensory_align_sigreg = cross_sensory_align_sigreg_weight > 0.

        if self.has_cross_sensory_align:
            self.cross_sensory_preds = ModuleList([])

            for src_idx, tgt_idx in self.cross_sensory_align_pairs:
                src_dim = self.num_sensory_views[src_idx] * dim
                tgt_dim = self.num_sensory_views[tgt_idx] * dim
                self.cross_sensory_preds.append(MLP(src_dim, src_dim * 2, src_dim * 2, tgt_dim))

        # goal generator

        self.learn_goal_generator = learn_goal_generator
        self.goal_loss_weight = goal_loss_weight

        if self.learn_goal_generator:
            self.goal_generator = GoalGenerator(
                dim = dim_state_latent,
                returns_norm_momentum = returns_norm_momentum # controls how fast the agent ascends the hedonic treadmill
            )
            self.goal_flow_matching = FlowMatching(model = self.goal_generator)

        # intrinsics

        self.intrinsic_loss_weight = intrinsic_loss_weight

        if not exists(intrinsics):
            intrinsics = []
        elif not isinstance(intrinsics, (list, tuple, ModuleList)):
            intrinsics = [intrinsics]

        self.intrinsics = ModuleList(intrinsics)
        self.has_intrinsics = len(self.intrinsics) > 0

        intrinsic_frac_gradient = cast_tuple(intrinsic_frac_gradient, len(self.intrinsics))
        assert len(intrinsic_frac_gradient) == len(self.intrinsics)
        self.intrinsic_frac_gradients = ModuleList([FracGradient(frac) for frac in intrinsic_frac_gradient])

        # regularizer - defaults to sigreg, any drop-in can be passed in

        self.reg = default(reg, SigReg(**default(reg_loss_kwargs, dict())))

        self.reg_next_state_weight = reg_next_state_weight
        self.reg_next_encoded_weight = reg_next_encoded_weight

        self.action_latent_wasserstein_loss_weight = action_latent_wasserstein_loss_weight
        self.temporal_straightening_loss_weight = temporal_straightening_loss_weight

        self.has_reg_next_state = reg_next_state_weight > 0.
        self.has_reg_next_encoded = reg_next_encoded_weight > 0.
        self.has_action_latent_wasserstein_loss = action_latent_wasserstein_loss_weight > 0.
        self.has_temporal_straightening_loss = temporal_straightening_loss_weight > 0.

        # perception ssl

        num_encoders = len(self.state_encoder)
        self.perception_ssl_loss_weight = perception_ssl_loss_weight

        if not exists(perception_ssl):
            perception_ssl = exists(perception_ssl_kwargs)

        if isinstance(perception_ssl, bool):
            kwargs = default(perception_ssl_kwargs, dict())
            perception_ssl = [LeVJEPA(dim = dim, **kwargs) for _ in range(num_encoders)] if perception_ssl else []
        else:
            if not isinstance(perception_ssl, (list, tuple, ModuleList)):
                perception_ssl = [perception_ssl]
            assert len(perception_ssl) == num_encoders, f'perception_ssl length ({len(perception_ssl)}) must match number of state encoders ({num_encoders})'

        self.perception_ssl = ModuleList(perception_ssl)
        self.has_perception_ssl = perception_ssl_loss_weight > 0. and any(map(exists, perception_ssl))

        # universal successor features over the final contextual state latent

        self.usf_loss_weight = usf_loss_weight
        self.usf_discount_factor = usf_discount_factor

        self.usf = None
        if use_usf:
            self.usf = UniversalSuccessorFeatures(
                dim_state_latent = dim_state_latent,
                dim_action = dim_transition_action_input,
                hidden_dim = usf_hidden_dim,
                ema_beta = default(usf_ema_beta, ema_beta),
                discount_factor = default(usf_discount_factor, discount_factor),
                frac_gradient = usf_frac_gradient,
                reg = self.reg if usf_reg_weight > 0. else None,
                reg_weight = usf_reg_weight
            )

        # DIAYN skill discovery

        self.use_diayn = use_diayn
        self.num_skills = num_skills
        self.dim_skill = dim_skill

        self.skill_latents = None
        self.skill_discriminator = None
        self.to_skill_actor_cond = None

        if use_diayn:
            self.skill_latents = SkillLatents(
                num_skills = num_skills,
                dim_skill = dim_skill,
                l2norm_skills = diayn_l2norm_skills
            )
            self.skill_discriminator = SkillDiscriminator(
                dim_state = dim_state_latent,
                num_skills = num_skills,
                dim_action = dim_action,
                depth = diayn_discriminator_depth
            )
            self.to_skill_actor_cond = LinearNoBias(dim_skill, dim_state_latent)

        # accretive world-model anchoring

        self.use_anchor = use_anchor
        self.anchor_loss_weight = anchor_loss_weight
        self.anchor = WorldModelAnchor(**(dict(anchor_every = anchor_every) | default(anchor_kwargs, dict()))) if use_anchor else None

        self.register_buffer('zero', tensor(0.), persistent = False)

    def sync_ema_(self, world_model_index: int = 0):
        sync_agent_ema_(self, world_model_index = world_model_index)

    def update_anchors(self, states: States, actions = None, **kwargs) -> int:
        assert exists(self.anchor), 'use_anchor must be True to call update_anchors'
        return self.anchor.update_anchors(self, states, actions, **kwargs)

    def get_skill(self, skill_id):
        assert self.use_diayn, 'use_diayn must be True to call get_skill'
        return self.skill_latents(skill_id)

    def get_skill_actor_cond(self, skill_id = None):
        if not self.use_diayn or not exists(skill_id):
            return None

        return self.to_skill_actor_cond(self.get_skill(skill_id))

    @property
    def world_model(self):
        return self.world_models[0]

    def get_world_model(self, world_model_index: int = 0):
        assert 0 <= world_model_index < len(self.world_models), f'world_model_index {world_model_index} is out of bounds for agent with {len(self.world_models)} world model(s)'
        return self.world_models[world_model_index]

    def chunked_transition_actions(
        self,
        raw_actions, # (b, n, d) raw actions over the full lane
        states_len,  # raw sequence length, used to derive the compressed lane bounds
        temporal_compression
    ):
        # chunk the `temporal_compression` raw actions of each compressed step into one token for
        # the prefix transition - (b, n, d) -> (b, n, c, d), encoded into the transition action space;
        # None when the sequence is too short for a full compressed lane

        compressed_len, stop_offset = compressed_lane_bounds(states_len, temporal_compression)

        if compressed_len <= 0:
            return None, None

        chunked_actions = rearrange(raw_actions.narrow(1, 0, stop_offset), 'b (n c) ... -> b n c ...', n = compressed_len, c = temporal_compression)

        if not self.is_transition_action_space_raw:
            encoded = self.encode_actions(chunked_actions)

            if self.transition_action_space == 'global':
                # rnn over the raw temporal order - chunks are contiguous across compressed steps
                encoded = rearrange(encoded, 'b n c d -> b (n c) d')
                encoded = self.action_linear_rnn(encoded)
                encoded = rearrange(encoded, 'b (n c) d -> b n c d', n = compressed_len, c = temporal_compression)

            chunked_actions = self.to_action_latent(encoded)

        return chunked_actions, stop_offset

    def encode_actions(self, actions):

        if isinstance(self.action_encoder, nn.Embedding) and actions.is_floating_point():
            actions = actions.argmax(dim = -1)
        elif not self.continuous_actions and not isinstance(self.action_encoder, nn.Embedding) and actions.ndim == 2:
            actions = F.one_hot(actions.long(), num_classes = self.dim_action).float()

        return self.action_encoder(actions)

    @property
    def device(self):
        return self.zero.device

    def parameters(self, recurse = True):
        for name, param in self.named_parameters(recurse = recurse):
            if any(keyword in name for keyword in self.only_ttt_updateable_params):
                continue
            yield param

    def encode_states(
        self,
        encoder: ModuleList,
        states: States,
        masks = None
    ):
        if is_tensor(states):
            states = [states]

        assert len(encoder) == len(states), 'number of states must match number of state encoders'

        encoded = []
        sensory_layer_hiddens = []
        sensory_for_alignment = []

        total_view_idx = 0
        masks = default(masks, (None,) * len(encoder))

        for enc, state, views, view_emb, mask in zip(encoder, states, self.num_sensory_views, self.view_embs, masks):
            has_multi_views = views > 1

            if has_multi_views:
                assert isinstance(state, (list, tuple)) and len(state) == views
                state = rearrange(list(state), 'v b ... -> (v b) ...')

            embed = enc(state)

            if has_multi_views:
                embed = rearrange(embed, '(v b) ... -> v b ...', v = views)

                if exists(view_emb):
                    embed = einx.add('v ... d, v d -> v ... d', embed, view_emb)

                sensory_for_alignment.append(rearrange(embed, 'v b ... d -> b ... (v d)'))
            else:
                sensory_for_alignment.append(embed)

            embeds = list(embed) if has_multi_views else [embed]

            if exists(mask):
                mask = rearrange(mask, 'b n -> b n 1')

            for view_embed in embeds:
                sum_embed = view_embed

                if exists(mask):
                    mask_token = self.sensory_mask_tokens[total_view_idx]
                    sum_embed = torch.where(mask, view_embed, mask_token)

                encoded.append(sum_embed)
                sensory_layer_hiddens.append(view_embed)
                total_view_idx += 1

        return sum(encoded), sensory_layer_hiddens, sensory_for_alignment

    def encode_states_noncontextual(
        self,
        states: States,
        ema = True
    ):
        encoder = self.ema_state_encoder if ema else self.state_encoder
        embed, _, _ = self.encode_states(encoder, states)
        return embed

    def compute_perception_ssl(
        self,
        states: States,
        mask: Tensor | None = None
    ):
        if not self.has_perception_ssl:
            return self.zero, tuple()

        raw_states = [states] if is_tensor(states) else states
        losses, breakdowns = [], []

        for ssl, encoder, state, views in zip(self.perception_ssl, self.state_encoder, raw_states, self.num_sensory_views):
            if not exists(ssl):
                continue

            ssl_mask = mask
            if views > 1:
                state = rearrange(list(state), 'v b ... -> (v b) ...')
                ssl_mask = maybe(repeat)(mask, 'b n -> (v b) n', v = views)

            out = ssl(state, **filter_kwargs_for_fn(
                ssl,
                encoder = encoder,
                mask = ssl_mask,
                reg = self.reg,
                return_loss_breakdown = True
            ))
            ssl_loss, breakdown = out if isinstance(out, tuple) else (out, None)

            losses.append(ssl_loss)
            breakdowns.append(breakdown)

        return sum(losses) / len(losses), tuple(breakdowns)

    def add_actor(self, name: str, actor: Module, actor_loss_weight = 1.0):
        self.actors[name] = actor
        self.actor_state_encoders[name] = copy.deepcopy(self.state_encoder)
        self.actor_loss_weights[name] = actor_loss_weight
        self.has_actors = True

    def get_actor_parameters(self, actor_name: str):
        params = list(self.actors[actor_name].parameters())
        if actor_name in self.actor_state_encoders:
            params.extend(self.actor_state_encoders[actor_name].parameters())
        return params

    def get_target_state_tokens(
        self,
        states: States,
        target_state_encoder: ModuleList | None = None,
        base_state_encoder: ModuleList | None = None,
        base_state_tokens: Tensor | None = None,
        detach_base_state_encoder = False,
        masks = None
    ):
        if exists(target_state_encoder) and not self.actor_residual_state_encoder:
            target_tokens, sensory_hiddens, _ = self.encode_states(target_state_encoder, states, masks = masks)
            return target_tokens, sensory_hiddens

        base_state_encoder = default(base_state_encoder, self.state_encoder)

        if not exists(base_state_tokens):
            context = torch.no_grad if detach_base_state_encoder else nullcontext
            with context():
                base_state_tokens, sensory_hiddens, _ = self.encode_states(base_state_encoder, states, masks = masks)
        else:
            base_state_tokens = base_state_tokens.detach() if detach_base_state_encoder else base_state_tokens
            sensory_hiddens = None

        if not exists(target_state_encoder):
            return base_state_tokens, sensory_hiddens

        target_tokens, target_sensory_hiddens, _ = self.encode_states(target_state_encoder, states, masks = masks)
        sensory_hiddens = default(sensory_hiddens, target_sensory_hiddens)

        return base_state_tokens + target_tokens, sensory_hiddens

    def get_actor_state_tokens(
        self,
        actor_name: str,
        states: States,
        base_state_encoder: ModuleList | None = None,
        base_state_tokens: Tensor | None = None,
        detach_base_state_encoder = False,
        masks = None
    ):
        target_encoder = self.actor_state_encoders[actor_name] if actor_name in self.actor_state_encoders else None
        return self.get_target_state_tokens(
            states,
            target_state_encoder = target_encoder,
            base_state_encoder = base_state_encoder,
            base_state_tokens = base_state_tokens,
            detach_base_state_encoder = detach_base_state_encoder,
            masks = masks
        )

    def get_value_parameters(self):
        params = list(self.value_network.parameters())
        if exists(self.value_state_encoder):
            params.extend(self.value_state_encoder.parameters())
        return params

    def get_usf_parameters(self):
        return list(self.usf.parameters()) if exists(self.usf) else []

    def get_value_state_tokens(
        self,
        states: States,
        base_state_encoder: ModuleList | None = None,
        value_state_encoder: ModuleList | None = None,
        base_state_tokens: Tensor | None = None,
        detach_base_state_encoder = False,
        masks = None
    ):
        value_state_encoder = default(value_state_encoder, self.value_state_encoder)
        return self.get_target_state_tokens(
            states,
            target_state_encoder = value_state_encoder,
            base_state_encoder = base_state_encoder,
            base_state_tokens = base_state_tokens,
            detach_base_state_encoder = detach_base_state_encoder,
            masks = masks
        )

    def predict_value(
        self,
        states: States,
        discount: float | Tensor | None = None,
        transition_risk: float | Tensor | None = None,
        value_risk: float | Tensor | None = None,
        ema: bool = False,
        return_uncertainty: bool = False
    ):
        is_single_step = is_tensor(states) and states.ndim == 2
        if is_single_step:
            states = rearrange(states, 'b d -> b 1 d')

        base_encoder = self.ema_state_encoder if ema else self.state_encoder
        val_state_tokens, _ = self.get_value_state_tokens(states, base_state_encoder = base_encoder)
        val_state_latents = self.to_state_latent(val_state_tokens)

        forward_fn = self.value_network.forward_ema if ema else self.value_network.forward
        pred_values = forward_fn(
            val_state_tokens,
            val_state_latents,
            discount = discount,
            transition_risk = transition_risk,
            value_risk = value_risk
        )
        mean, std = self.value_network.mean_and_uncertainty(pred_values)

        if is_single_step:
            mean = rearrange(mean, 'b 1 ... -> b ...')
            if exists(std):
                std = rearrange(std, 'b 1 ... -> b ...')

        return (mean, std) if return_uncertainty else mean

    def update(self):
        [ema.update() for ema in self.ema_state_encoder]
        for wm in self.world_models:
            wm.update()

        if exists(self.value_network):
            self.value_network.update()

        if exists(self.usf):
            self.usf.update()

    @torch.no_grad()
    def q_latents(
        self,
        states: States,
        actions,
        world_model_index: int = 0
    ):
        # Q critic inputs over the transition lane - (state latents, per-chunk action conds) in
        # the exact representation the planner's Q-filter scores (state lane: online encoders +
        # EMA transformer; conds: mean-pooled chunk actions encoded into the transition space,
        # raw actions for raw transition space)

        assert self.continuous_actions, 'the Q critic operates in continuous action space'

        world_model = self.get_world_model(world_model_index)
        c = world_model.temporal_compression

        state_len = first_tensor(states).shape[1]
        assert actions.shape[1] >= state_len - 1, 'actions must cover the state lane for q_latents'

        states_prompt = slice_state_seq(states, start = 0, step = c)
        actions_prompt = pad_right_at_dim_to(pool_actions(actions, temporal_compression = c), first_tensor(states_prompt).shape[1], dim = 1)

        state_tokens, _, _ = self.encode_states(self.state_encoder, states_prompt)
        action_tokens = self.encode_actions(actions_prompt)

        rnn_state_tokens, _ = self.state_linear_rnn(state_tokens, return_memories = True)
        rnn_action_tokens, _ = self.action_linear_rnn(action_tokens, return_memories = True)

        tokens = rearrange([rnn_state_tokens, rnn_action_tokens], 'sa b n d -> b (n sa) d')

        embeds = world_model.ema_model(tokens)
        state_embeds = rearrange(embeds, 'b (n sa) d -> sa b n d', sa = 2)[0]
        latents = self.to_state_latent(state_embeds) # (b, n, d)

        num_chunks = latents.shape[1] - 1
        pooled = reduce(actions.narrow(1, 0, num_chunks * c), 'b (t c) d -> b t d', 'mean', c = c)

        if self.is_transition_action_space_raw:
            conds = pooled
        else:
            encoded = self.encode_actions(pooled)

            if self.transition_action_space == 'global':
                encoded, _ = self.action_linear_rnn(encoded, return_memories = True)

            conds = self.to_action_latent(encoded)

        return latents, conds

    def _q_td_loss(
        self,
        world_model,
        latents,
        conds,
        returns,
        idx,
        t,
        chunk_discount,
        bootstrap_mask
    ):
        # SARSA bootstrap off the EMA Q head (no max over actions - Q is fit to the data policy,
        # the same policy whose candidate actions it filters at plan time) with HL-Gauss targets;
        # the chunk reward is recovered from the return ladder: G[t*c] - gamma^c * G[(t+1)*c]

        c = world_model.temporal_compression
        num_chunks = latents.shape[1] - 1

        s_lat = latents[idx, t]
        a_cond = conds[idx, t]

        t_next_raw = ((t + 1) * c).clamp(max = returns.shape[1] - 1)
        r_sum = returns[idx, t * c] - chunk_discount * returns[idx, t_next_raw]

        with torch.no_grad():
            target = r_sum.clone()

            if bootstrap_mask.any():
                t_next = (t[bootstrap_mask] + 1).clamp(max = num_chunks - 1)
                target[bootstrap_mask] = target[bootstrap_mask] + chunk_discount * world_model.q_value(
                    latents[idx[bootstrap_mask], t_next],
                    conds[idx[bootstrap_mask], t_next]
                )

        logits = world_model.q_logits(s_lat, a_cond)
        return world_model.q_loss(logits, target, reduction = 'none')

    def q_learning_loss(
        self,
        states: States,
        actions,
        returns,
        lens = None,
        discount = None,
        world_model_index: int = 0
    ):
        # HL-Gauss SARSA TD loss for the Q head over all valid (state, action) steps of the batch -
        # the low-level primitive; returns a scalar, ready for backward with a user-owned optimizer

        world_model = self.get_world_model(world_model_index)
        c = world_model.temporal_compression
        discount = default(discount, self.discount_factor)
        chunk_discount = discount ** c

        with torch.no_grad():
            latents, conds = self.q_latents(states, actions, world_model_index = world_model_index)

        num_chunks = latents.shape[1] - 1
        batch = latents.shape[0]
        assert num_chunks > 0, 'q learning requires sequences with at least two steps'

        device = self.device
        t = torch.arange(num_chunks, device = device).expand(batch, num_chunks)
        idx = torch.arange(batch, device = device)[:, None].expand(batch, num_chunks)

        if exists(lens):
            lens = tree_map_tensor_to_device(lens, device)
            lens_chunks = ((lens[:, None] - 1) // c).clamp(max = num_chunks)
        else:
            lens_chunks = torch.full((batch, 1), num_chunks, dtype = torch.long, device = device)

        valid_mask = t < lens_chunks
        bootstrap_mask = (t + 1) < lens_chunks

        loss = self._q_td_loss(world_model, latents, conds, returns, idx, t, chunk_discount, bootstrap_mask)
        return masked_mean(loss, mask = valid_mask)

    def train_q(
        self,
        states: States | Experience | dict | tuple,
        actions = None,
        returns = None,
        lens = None,
        *,
        steps = 1000,
        batch_size = 256,
        lr = 1e-3,
        discount = None,
        world_model_index: int = 0
    ):
        # end-to-end Q critic training - the framework owns the optimizer and EMA target updates;
        # latents are computed once over the whole experience, then each step samples a batch of
        # (episode, step) pairs (per-episode valid steps, so variable-length episodes work);
        # returns the mean loss of the final step. accepts (states, actions, returns) tensors,
        # an Experience / buffer dict (episode_len is used as lens), or a tuple of the three

        if isinstance(states, (Experience, dict)):
            experience = coerce_experience(states)
            states, actions, returns = experience.states, experience.actions, experience.returns
            if isinstance(returns, (tuple, list)):
                returns = returns[1]
            lens = default(lens, experience.episode_len)
        elif isinstance(states, (tuple, list)):
            assert not exists(actions) and not exists(returns), 'pass either a (states, actions, returns) tuple or three tensors, not both'
            states, actions, returns = states

        assert exists(actions) and exists(returns), 'states, actions and returns must all be provided to train the Q critic'

        device = self.device
        states, actions, returns = tree_map_tensor_to_device((states, actions, returns), device)
        lens = maybe(tree_map_tensor_to_device)(lens, device)

        world_model = self.get_world_model(world_model_index)
        c = world_model.temporal_compression
        discount = default(discount, self.discount_factor)
        chunk_discount = discount ** c

        with torch.no_grad():
            latents, conds = self.q_latents(states, actions, world_model_index = world_model_index)

        num_chunks = latents.shape[1] - 1
        num_episodes = latents.shape[0]
        assert num_chunks > 0, 'q training requires sequences with at least two steps'
        assert returns.shape[1] >= num_chunks * c + 1, 'returns must cover the full raw lane of the states'

        if exists(lens):
            lens_chunks = ((lens - 1) // c).clamp(max = num_chunks)
        else:
            lens_chunks = torch.full((num_episodes,), num_chunks, dtype = torch.long, device = device)

        if not exists(self.q_optimizer):
            self.q_optimizer = Adam(world_model.to_q_pred.parameters(), lr = lr)
        else:
            self.q_optimizer.param_groups[0]['lr'] = lr

        final_loss = None

        for _ in range(steps):
            idx = torch.randint(0, num_episodes, (batch_size,), device = device)
            lens_chunks_idx = lens_chunks[idx]
            sample_span = lens_chunks_idx.clamp(min = 1).to(torch.float32)
            t = torch.floor(torch.rand(batch_size, device = device) * sample_span).long()
            bootstrap_mask = (t + 1) < lens_chunks_idx

            loss = self._q_td_loss(world_model, latents, conds, returns, idx, t, chunk_discount, bootstrap_mask).mean()

            self.q_optimizer.zero_grad()
            loss.backward()
            self.q_optimizer.step()
            world_model.ema_to_q_pred.update()

            final_loss = loss

        return final_loss.detach().item()

    @torch.no_grad()
    @temp_eval
    def plan(
        self,
        states: States,
        actions,
        world_model_index: int = 0,
        fitness_fn: Callable[..., Tensor] | None = None,
        goal_state: Tensor | None = None,
        goal_dist_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        horizon = 8,
        pop_size = 1024,
        elite_frac = 0.1,
        generations = 5,
        cem_ema_decay = 1.,
        cem_min_var = 1e-5,
        cem_temperature = 0.,
        gradient_steps = 0,
        gradient_lr = 1e-2,
        gradient_optimizer: Callable[..., Optimizer] = Adam,
        seed_with_actor: str | None = None,
        seed_action: Tensor | None = None,
        include_unperturbed_seed: bool = True,
        latent_action_model = None,
        latent_action_model_steps = 10,
        latent_action_model_chunk_size = None,
        actor_temperature = 1.,
        value_filter_samples: int | None = None,       # seed actor with best-of-N actions by Q(s, a) - Q-Planning (Giridhar et al. 2026, arXiv 2608.21204); only used with seed_with_actor
        clamp_state_latent_to_range = True,
        use_ema_for_planning = False, # online model tracks planning latents better than the EMA target
        return_action_latent = False,
        search_space: Literal['raw', 'local_global'] | None = None,
        memories = None,
        return_memories = False,
        return_pred_state_latents = False,
        return_pred_states = False,
        skill_id: int | Tensor | None = None,
        transition_risk_factor: float | Tensor | None = None,
        risk_factor: float | Tensor | None = None, # deprecated alias for transition_risk_factor
        value_risk_factor: float | Tensor | None = None,
        discount_factor: float | Tensor | None = None,
        plan_lookahead: int | None = None, # prefix transition only - steps to predict per re-anchored pass, defaults to the full horizon in one parallel pass; fall back to fewer and redo the prediction until the horizon is covered
        discrete_cem: bool = False,
        discrete_prior_probs: Tensor | None = None,
        discrete_action_repeat_frac: float = 0.,
        discrete_min_prob: float = 0.02
    ):
        batch, device = first_tensor(states).shape[0], self.device
        state_len, action_len = first_tensor(states).shape[1], actions.shape[1]

        transition_risk_factor = default(transition_risk_factor, risk_factor, self.transition_risk_factor)
        value_risk_factor = default(value_risk_factor, self.value_risk_factor)
        discount_factor = resolve_discount(default(discount_factor, self.discount_factor))

        # handle skill conditioning for planning

        skill_actor_cond = self.get_skill_actor_cond(skill_id)

        # search space and some validation while it is still incomplete

        can_search_raw_actions = self.continuous_actions and self.transition_action_space != 'global' and exists(self.dim_action)
        search_space = default(search_space, 'raw' if can_search_raw_actions else 'local_global')

        if self.is_transition_action_space_raw:
            assert search_space == 'raw'
        elif self.transition_action_space == 'global':
            assert search_space == 'local_global'
        elif search_space == 'raw':
            assert self.continuous_actions and exists(self.dim_action), 'searching in raw action space requires continuous actions and `dim_action` to be set'

        world_model = self.get_world_model(world_model_index)
        is_search_space_raw_action = search_space == 'raw'
        dim_action = self.dim_action if is_search_space_raw_action else self.dim_transition_action_input

        has_reward_pred = exists(getattr(world_model, 'to_reward_pred', None))
        has_discount_pred = exists(getattr(world_model, 'to_discount_pred', None))

        has_cem_temperature = cem_temperature > 0.
        has_gradient_steps = gradient_steps > 0

        # validation

        assert at_most_one_of(seed_with_actor, latent_action_model, seed_action), 'can only seed planning with at most one of seed_with_actor, latent_action_model, or seed_action'
        assert exists(fitness_fn) or exists(goal_state) or has_reward_pred, 'either fitness_fn, goal_state, or a world model reward head must be provided'
        assert action_len == (state_len - 1)
        assert generations > 0
        assert horizon >= 1
        assert not discrete_cem or (not self.continuous_actions and exists(self.dim_action)), 'discrete_cem requires continuous_actions = False and dim_action to be set'
        assert not (discrete_cem and has_gradient_steps), 'discrete_cem cannot be combined with gradient_steps'
        assert not (discrete_cem and exists(latent_action_model)), 'discrete_cem cannot be combined with latent_action_model'
        assert 0. <= discrete_min_prob < 1.
        assert 0. <= discrete_action_repeat_frac <= 1.

        actions = pad_right_at_dim_to(actions, state_len, dim = 1)

        temporal_compression = world_model.temporal_compression
        has_temporal_compression = world_model.has_temporal_compression

        if has_temporal_compression and exists(actions) and action_len > 0 and not actions.is_floating_point():
            actions = self.encode_actions(actions)

        offset = (state_len - 1) % temporal_compression if has_temporal_compression else 0

        # handle temporal compression prompt context by slicing states and pooling actions at active lane offset

        states_prompt = slice_state_seq(states, start = offset, step = temporal_compression)
        actions_prompt = pool_actions(actions[:, offset:], temporal_compression = temporal_compression)

        if action_len > 0:
            actions_prompt = pad_right_at_dim_to(actions_prompt, first_tensor(states_prompt).shape[1], dim = 1)

        # get the state and action latents

        state_tokens, sensory_layer_hiddens, _ = self.encode_states(self.state_encoder, states_prompt)

        if action_len == 0:
            action_tokens = None
        elif has_temporal_compression:
            if self.continuous_actions:
                action_tokens = self.encode_actions(actions_prompt)
            else:
                action_tokens = actions_prompt
        else:
            action_tokens = self.encode_actions(actions_prompt)

        # handle memories

        state_rnn_memories = action_rnn_memories = model_memories = None

        if exists(memories):
            state_rnn_memories, action_rnn_memories, model_memories = memories

        next_model_memories = dict()

        # linear rnns for contextualizing states and actions separately

        rnn_state_tokens, next_state_rnn_memories = self.state_linear_rnn(
            state_tokens,
            memories = state_rnn_memories,
            return_memories = True
        )

        if action_len > 0:
            rnn_action_tokens, next_action_rnn_memories = self.action_linear_rnn(
                action_tokens,
                memories = action_rnn_memories,
                return_memories = True
            )

            tokens = rearrange([rnn_state_tokens, rnn_action_tokens], 'sa b n d -> b (n sa) d')
        else:
            next_action_rnn_memories = action_rnn_memories
            tokens = rnn_state_tokens

        wm_past_layers = None

        if self.pass_sensory_hiddens_to_world_model:
            wm_past_layers = [
                h if action_len == 0 else rearrange([h, torch.zeros_like(h)], 'sa b n d -> b (n sa) d')
                for h in sensory_layer_hiddens
            ]

        prepend_memories = None
        if self.has_episodic_mem and not exists(model_memories):
            prepend_memories = self.episodic_mems(batch)

        prompt_model = world_model.ema_model if use_ema_for_planning else world_model.model
        plan_transition = (world_model.ema_state_transition_for_planning
                           if use_ema_for_planning else world_model.state_transition_for_planning)

        (embeds, _), next_model_memories = prompt_model(
            tokens,
            past_layers = wm_past_layers,
            return_hiddens = True,
            memories = model_memories,
            prepend_memories = prepend_memories,
            return_memories = True
        )

        state_embeds = embeds[:, -1] if action_len == 0 else embeds[:, -2] # (b d)

        state_latents = self.to_state_latent(state_embeds)

        state_latents = repeat(state_latents, 'b d -> b p d', p = pop_size)

        assert divisible_by(horizon, temporal_compression), f'horizon ({horizon}) must be divisible by temporal compression ({temporal_compression})'

        # start with naive cross entropy method

        num_elites = max(int(elite_frac * pop_size), 1)

        probs = None

        if discrete_cem:
            if exists(discrete_prior_probs):
                probs = discrete_prior_probs.to(device = device, dtype = torch.float32)

                if probs.ndim == 2:
                    probs = repeat(probs, 'b a -> b h a', h = horizon)
                elif probs.shape[1] == 1 and horizon > 1:
                    probs = repeat(probs, 'b 1 a -> b h a', h = horizon)

                assert probs.shape == (batch, horizon, self.dim_action)
                probs = F.normalize(probs.clamp_min(1e-8), p = 1, dim = -1)
            else:
                probs = torch.full((batch, horizon, self.dim_action), 1. / self.dim_action, device = device)
        else:
            shape = (batch, 1, horizon, dim_action)

            if exists(seed_action):
                if seed_action.ndim == 3:
                    seed_action, _ = pack_with_inverse(seed_action, 'b * h d')

                seed_action = rearrange(seed_action, 'b 1 h d -> b 1 h d', b = batch, h = horizon, d = dim_action)
                means = seed_action.clone()
            else:
                means = torch.rand(shape, device = device) * 2. - 1.

            # a seed turns CEM into local refinement instead of a blind re-search
            stds = (torch.full(shape, .5, device = device)
                    if exists(seed_action) else torch.rand(shape, device = device))
            variances = (stds ** 2).clamp_min(cem_min_var)

        # precompute past rnn memories for rnn action latents, repeating to population size

        past_rnn_memories = tree_map_tensor(partial(batch_repeat, r = pop_size), next_action_rnn_memories)

        # helper for encoding a single action step

        def encode_action_step(action, memories):
            if not (is_search_space_raw_action and not self.is_transition_action_space_raw):
                return action, memories

            action, unpack = pack_with_inverse(action, '* d')
            encoded = self.encode_actions(action)

            if self.transition_action_space == 'global':
                encoded, memories = self.action_linear_rnn(
                    rearrange(encoded, '... d -> ... 1 d'),
                    memories = memories,
                    return_memories = True
                )
                encoded = rearrange(encoded, '... 1 d -> ... d')

            return unpack(self.to_action_latent(encoded)), memories

        # helper for advancing state

        def advance_state(state, action, return_entropy = False):
            transition = plan_transition

            if world_model.transition_is_prefix:
                # with temporal compression, one step is a chunk of `temporal_compression` raw actions

                transition_action = rearrange(action, '... c d -> ... 1 c d') if has_temporal_compression else rearrange(action, '... d -> ... 1 d')
                logits = transition.predict(rearrange(state, '... d -> ... 1 d'), transition_action)
                logits = rearrange(logits, '... 1 d -> ... d')
            else:
                logits = transition((state, action))

            if world_model.probabilistic_plan_state_transition:
                return world_model.plan_state_transition_beta_distr(logits, sample = True, return_entropy = return_entropy)

            next_state = world_model.apply_transition_residual(state, logits)

            if clamp_state_latent_to_range and self.has_state_latent_clamp:
                next_state.clamp_(-self.state_latent_clamp_value, self.state_latent_clamp_value)

            return (next_state, None) if return_entropy else next_state

        # helper for advancing one step - with temporal compression, a step is a chunk of
        # `temporal_compression` raw actions, buffered here until complete

        def step_state_by_actions(state, step_action_cond, chunk_action_conds):
            if has_temporal_compression and world_model.transition_is_prefix:
                chunk_action_conds.append(step_action_cond)

                if len(chunk_action_conds) < temporal_compression:
                    return state, chunk_action_conds

                step_action_cond = stack(chunk_action_conds, dim = -2)
                chunk_action_conds = []

            return advance_state(state, step_action_cond), chunk_action_conds

        # actor seeding logic

        seed_actor = None
        if exists(seed_with_actor) and self.has_actors and seed_with_actor in self.actors:
            seed_actor = self.actors[seed_with_actor]

        has_value_filter = exists(value_filter_samples) and value_filter_samples > 1

        if has_value_filter:
            assert exists(seed_actor), f'value_filter_samples requires seed_with_actor to name an actor present in the agent, got {seed_with_actor}'
            assert value_filter_samples > 1, f'value_filter_samples must be at least 2, got {value_filter_samples}'
            assert self.continuous_actions, 'value_filter_samples requires continuous actions'

        if exists(seed_actor):
            step_state, step_rnn_memories = state_latents, past_rnn_memories
            seeded_actions = []
            seeded_discrete_ids = [] if discrete_cem else None
            seed_actor_memory = None
            seed_last_action_cond = None
            seed_last_action_tokens = None
            chunk_action_conds = []

            # commit one seeding step action to the trajectory, encoding into the transition space

            def append_seed_step(step_action, unpack_actor, memories):
                if is_search_space_raw_action:
                    # raw search space - the sampled raw actions are the seed

                    step_action = unpack_actor(rearrange(step_action, 'b 1 ... -> b ...'))
                    step_action_cond, next_memories = encode_action_step(step_action, memories)
                    seeded_actions.append(step_action)
                else:
                    # latent search space (local/global) - encode the sampled actions to action
                    # latents, keeping the population dim

                    if self.continuous_actions:
                        step_action = unpack_actor(rearrange(step_action, 'b 1 d -> b d'))
                        flat_action = rearrange(step_action, 'b p d -> (b p) d')
                    else:
                        step_action = unpack_actor(rearrange(step_action, 'b 1 -> b 1'))
                        flat_action = rearrange(step_action, 'b p 1 -> (b p)')
                        if discrete_cem:
                            seeded_discrete_ids.append(rearrange(step_action, 'b p 1 -> b p').long())

                    encoded = self.encode_actions(flat_action)

                    if self.transition_action_space == 'global':
                        encoded = rearrange(encoded, '... d -> ... 1 d')
                        encoded, next_memories = self.action_linear_rnn(encoded, memories = memories, return_memories = True)
                        encoded = rearrange(encoded, '... 1 d -> ... d')
                    else:
                        next_memories = memories

                    step_action_cond = unpack_actor(self.to_action_latent(encoded))
                    seeded_actions.append(step_action_cond)

                return step_action_cond, next_memories

            def expand_for_actor(cond, r):
                if is_tensor(cond) and cond.ndim >= 1 and cond.shape[0] == batch:
                    return repeat(cond, 'b ... -> (b r) ...', r = r)
                return cond

            if not has_value_filter:
                for _ in range(horizon):
                    step_state_reshaped, unpack_actor = pack_with_inverse(step_state, '* d')
                    step_state_reshaped = rearrange(step_state_reshaped, 'b d -> b 1 d')

                    action_kwargs = dict(
                        state_latents = step_state_reshaped,
                        temperature = actor_temperature,
                        memories = seed_actor_memory,
                        return_memories = True,
                        discount = expand_for_actor(discount_factor, pop_size),
                        transition_risk = expand_for_actor(transition_risk_factor, pop_size),
                        value_risk = expand_for_actor(value_risk_factor, pop_size)
                    )

                    if exists(skill_actor_cond):
                        action_kwargs.update(actor_cond = skill_actor_cond)

                    if exists(seed_last_action_cond):
                        action_kwargs.update(
                            action_cond = seed_last_action_cond,
                            action_tokens = seed_last_action_tokens
                        )

                    step_action, seed_actor_memory = seed_actor.sample(**action_kwargs)

                    step_action_seq = rearrange(step_action, 'b ... -> b 1 ...')
                    seed_last_action_tokens = self.encode_actions(step_action_seq)
                    if self.is_transition_action_space_raw:
                        seed_last_action_cond = step_action_seq
                    else:
                        seed_last_action_cond = self.to_action_latent(seed_last_action_tokens)

                    step_action_cond, step_rnn_memories = append_seed_step(step_action, unpack_actor, step_rnn_memories)

                    step_state, chunk_action_conds = step_state_by_actions(step_state, step_action_cond, chunk_action_conds)
            else:
                # Q-filtered seeding - sample candidates per step, keep the best by Q_ema(s, a);
                # chunks for compressed world models. Giridhar et al. https://arxiv.org/abs/2608.21204

                step_chunk_size = temporal_compression if (world_model.transition_is_prefix and has_temporal_compression) else 1
                num_candidates = value_filter_samples

                for _ in range(horizon // step_chunk_size):
                    packed_state, unpack_actor = pack_with_inverse(step_state, '* d')

                    # sample candidate chunks, autoregressive within the chunk

                    cand_chunks = []
                    cand_last_action_cond = None
                    cand_last_action_tokens = None

                    for sub in range(step_chunk_size):
                        cand_state = repeat(packed_state, 'b d -> (b k) 1 d', k = num_candidates)

                        action_kwargs = dict(
                            state_latents = cand_state,
                            temperature = actor_temperature,
                            memories = seed_actor_memory,
                            return_memories = True,
                            discount = expand_for_actor(discount_factor, pop_size * num_candidates),
                            transition_risk = expand_for_actor(transition_risk_factor, pop_size * num_candidates),
                            value_risk = expand_for_actor(value_risk_factor, pop_size * num_candidates)
                        )

                        if exists(skill_actor_cond):
                            action_kwargs.update(actor_cond = skill_actor_cond)

                        if exists(cand_last_action_cond):
                            action_kwargs.update(
                                action_cond = cand_last_action_cond,
                                action_tokens = cand_last_action_tokens
                            )
                        elif exists(seed_last_action_cond):
                            action_kwargs.update(
                                action_cond = repeat(seed_last_action_cond, 'b ... -> (b k) ...', k = num_candidates),
                                action_tokens = repeat(seed_last_action_tokens, 'b ... -> (b k) ...', k = num_candidates)
                            )

                        step_action, cand_memories = seed_actor.sample(**action_kwargs)
                        cand_chunks.append(rearrange(step_action, 'b 1 d -> b d'))

                        # per-candidate context for the next sub-step

                        step_action_seq = rearrange(step_action, 'b ... -> b 1 ...')
                        cand_last_action_tokens = self.encode_actions(step_action_seq)
                        cand_last_action_cond = step_action_seq if self.is_transition_action_space_raw else self.to_action_latent(cand_last_action_tokens)

                    cand_chunks = stack(cand_chunks, dim = 1) # (b p k, c, d)

                    # chunk conds - mean-pool then encode (mirrors the world model's lane conds)

                    chunk_actions = reduce(cand_chunks, 'b c d -> b d', 'mean')

                    if is_search_space_raw_action and not self.is_transition_action_space_raw:
                        encoded = self.encode_actions(chunk_actions)

                        if self.transition_action_space == 'global':
                            encoded = rearrange(encoded, '... d -> ... 1 d')
                            encoded, _ = self.action_linear_rnn(encoded, memories = step_rnn_memories, return_memories = True)
                            encoded = rearrange(encoded, '... 1 d -> ... d')

                        conds = self.to_action_latent(encoded)
                    else:
                        conds = chunk_actions

                    # score(a) = Q_ema(s, chunk)

                    scores = world_model.q_value(repeat(packed_state, 'b d -> (b k) d', k = num_candidates), conds)
                    scores = rearrange(scores, '(b k) -> b k', k = num_candidates)

                    # keep the best candidate chunk

                    selected = scores.argmax(dim = -1)
                    flat_selected = selected + torch.arange(packed_state.shape[0], device = device) * num_candidates
                    selected_chunk = cand_chunks[flat_selected] # (b p, c, d)

                    if exists(cand_memories):
                        seed_actor_memory = tree_map_tensor(lambda t: t[flat_selected], cand_memories)

                    # commit the selected chunk (same path as the unfiltered loop)

                    for sub in range(step_chunk_size):
                        step_action = rearrange(selected_chunk[:, sub], 'b d -> b 1 d')
                        step_action_cond, step_rnn_memories = append_seed_step(step_action, unpack_actor, step_rnn_memories)
                        step_state, chunk_action_conds = step_state_by_actions(step_state, step_action_cond, chunk_action_conds)

                    # actor context = last action of the selected chunk

                    last_seq = rearrange(selected_chunk[:, -1], 'b d -> b 1 d')
                    seed_last_action_tokens = self.encode_actions(last_seq)
                    seed_last_action_cond = last_seq if self.is_transition_action_space_raw else self.to_action_latent(seed_last_action_tokens)

            seeded_actions = stack(seeded_actions, dim = 2)
            if discrete_cem:
                seeded_discrete_ids = stack(seeded_discrete_ids, dim = 2)

        encoded_goal = None
        goal_latent = None

        if exists(goal_state):
            if is_tensor(goal_state):
                goal_state = [goal_state]

            encoded_goal, _, _ = self.encode_states(self.ema_state_encoder, goal_state)
            encoded_goal = rearrange(encoded_goal, 'b d -> b 1 1 d')

            goal_tokens, _, _ = self.encode_states(self.state_encoder, goal_state)
            if is_shape(goal_tokens, 'b d'):
                goal_tokens = rearrange(goal_tokens, 'b d -> b 1 d')
            goal_embeds = prompt_model(self.state_linear_rnn(goal_tokens))
            goal_latent = rearrange(self.to_state_latent(goal_embeds[:, -1]), 'b d -> b 1 1 d')

        # introspect fitness_fn once

        fitness_fn_params = inspect.signature(fitness_fn).parameters if exists(fitness_fn) else None

        if exists(fitness_fn):
            # the rollout-return fitness needs the reward / continuation heads - fail loudly
            # instead of silently injecting None when the world model cannot provide them

            assert not ('pred_rewards' in fitness_fn_params and not has_reward_pred), 'fitness_fn requests pred_rewards, but the world model has no reward head (to_reward_pred)'
            assert not ('pred_discounts' in fitness_fn_params and not has_discount_pred), 'fitness_fn requests pred_discounts, but the world model has no continuation head (to_discount_pred)'

        # helper for evaluating actions

        def to_transition_action_latents(actions, chunked):
            # raw search actions converted to the transition action space (latents)

            actions, unpack = pack_with_inverse(actions, '* h n d' if chunked else '* h d')
            encoded = self.encode_actions(actions)

            # global action latents pass through linear rnn with past memories

            if self.transition_action_space == 'global':
                if chunked:
                    encoded = rearrange(encoded, 'b h n d -> b (h n) d')

                encoded = self.action_linear_rnn(encoded, memories = past_rnn_memories)

                if chunked:
                    encoded = rearrange(encoded, 'b (h n) d -> b h n d', n = temporal_compression)

            return unpack(self.to_action_latent(encoded))

        def evaluate_actions(eval_actions):
            # transition action space could be raw actions or action latents

            if has_temporal_compression:
                # mean-pooled per compressed step for the encoded-state predictor, chunked raw
                # for the prefix transition (which sees all `temporal_compression` actions per step)

                actions_cond = reduce(eval_actions, 'b p (h n) d -> b p h d', 'mean', n = temporal_compression)
                transition_actions_cond = rearrange(eval_actions, 'b p (h n) d -> b p h n d', n = temporal_compression) # (b, p, h, c, d)
            else:
                actions_cond = transition_actions_cond = eval_actions

            if is_search_space_raw_action and not self.is_transition_action_space_raw:
                actions_cond = to_transition_action_latents(actions_cond, chunked = False)
                transition_actions_cond = to_transition_action_latents(transition_actions_cond, chunked = has_temporal_compression)

            def rollout_heads(prev_state_latents, action_cond):
                # reward and continuation of each imagined transition, for rollout-return fitness

                return (
                    rearrange(world_model.to_reward_pred((prev_state_latents, action_cond)), '... 1 -> ...') if has_reward_pred else None,
                    rearrange(world_model.to_discount_pred((prev_state_latents, action_cond)), '... 1 -> ...').sigmoid() if has_discount_pred else None
                )

            pred_state_entropies = None

            if world_model.transition_is_prefix:
                # fast-lewm - all future latents predicted in parallel; with `plan_lookahead`,
                # fall back to a shorter lookahead, re-anchor on the last predicted state and
                # redo the prediction until the horizon is covered

                num_steps = transition_actions_cond.shape[2]
                chunk_size = min(max(default(plan_lookahead, num_steps), 1), num_steps)

                pred_state_latents = []
                pred_next_encoded_states = []
                pred_rewards = [] if has_reward_pred else None
                pred_discounts = [] if has_discount_pred else None
                pred_values = []
                pred_state_entropies = [] if world_model.probabilistic_plan_state_transition else None

                step_state_latents = state_latents

                for chunk_start in range(0, num_steps, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, num_steps)
                    chunk_actions_cond = transition_actions_cond[:, :, chunk_start:chunk_end]
                    chunk_step_actions_cond = actions_cond[:, :, chunk_start:chunk_end]

                    step_anchor = rearrange(step_state_latents, 'b p d -> b p 1 d')
                    pred_residuals = plan_transition.predict(step_anchor, chunk_actions_cond) # (b, p, l, d)

                    if world_model.probabilistic_plan_state_transition:
                        chunk_pred_states, chunk_entropies = world_model.plan_state_transition_beta_distr(pred_residuals, sample = True, return_entropy = True)
                        pred_state_entropies.append(chunk_entropies)
                    else:
                        chunk_pred_states = world_model.apply_transition_residual(step_anchor, pred_residuals)

                        if clamp_state_latent_to_range and self.has_state_latent_clamp:
                            chunk_pred_states.clamp_(-self.state_latent_clamp_value, self.state_latent_clamp_value)

                    # encoded-state predictions are conditioned on the state before each step, so shift latents by one

                    chunk_prev_state_latents = cat((step_anchor, chunk_pred_states[:, :, :-1]), dim = -2)
                    chunk_encoded_states = world_model.to_next_encoded_state_pred((chunk_prev_state_latents, chunk_step_actions_cond))

                    chunk_values = self.value_network(chunk_encoded_states, chunk_pred_states, discount = discount_factor, transition_risk = transition_risk_factor, value_risk = value_risk_factor)

                    chunk_rewards, chunk_discounts = rollout_heads(chunk_prev_state_latents, chunk_step_actions_cond)

                    if exists(chunk_rewards): pred_rewards.append(chunk_rewards)
                    if exists(chunk_discounts): pred_discounts.append(chunk_discounts)

                    pred_state_latents.append(chunk_pred_states)
                    pred_next_encoded_states.append(chunk_encoded_states)
                    pred_values.append(chunk_values)

                    step_state_latents = chunk_pred_states[:, :, -1]

                pred_state_latents = cat(pred_state_latents, dim = 2)
                pred_next_encoded_states = cat(pred_next_encoded_states, dim = 2)
                pred_values = cat(pred_values, dim = 2)

                if has_reward_pred:
                    pred_rewards = cat(pred_rewards, dim = 2)

                if has_discount_pred:
                    pred_discounts = cat(pred_discounts, dim = 2)

                if exists(pred_state_entropies):
                    pred_state_entropies = cat(pred_state_entropies, dim = 2)
            else:
                # classic one-step autoregressive rollout

                pred_state_latents = []
                pred_next_encoded_states = []
                pred_rewards = [] if has_reward_pred else None
                pred_discounts = [] if has_discount_pred else None
                pred_values = []
                pred_state_entropies = [] if world_model.probabilistic_plan_state_transition else None

                # step through the learnt world model

                step_state_latents = state_latents

                for step_action_cond in actions_cond.unbind(dim = 2):

                    # encoded state for goal

                    pred_next_encoded_state = world_model.to_next_encoded_state_pred((step_state_latents, step_action_cond))

                    step_rewards, step_discounts = rollout_heads(step_state_latents, step_action_cond)

                    if exists(step_rewards): pred_rewards.append(step_rewards)
                    if exists(step_discounts): pred_discounts.append(step_discounts)

                    # state transition

                    step_state_latents, step_entropy = advance_state(step_state_latents, step_action_cond, return_entropy = True)

                    if exists(step_entropy):
                        pred_state_entropies.append(step_entropy)

                    pred_state_latents.append(step_state_latents)

                    pred_next_encoded_states.append(pred_next_encoded_state)

                    step_pred_value = self.value_network(pred_next_encoded_state, step_state_latents, discount = discount_factor, transition_risk = transition_risk_factor, value_risk = value_risk_factor)
                    pred_values.append(step_pred_value)

                pred_state_latents = rearrange(pred_state_latents, 'h b p d -> b p h d')
                if exists(pred_state_entropies):
                    pred_state_entropies = rearrange(pred_state_entropies, 'h b p d -> b p h d')

                pred_next_encoded_states = rearrange(pred_next_encoded_states, 'h b p d -> b p h d')
                pred_values = rearrange(pred_values, 'h b p ... -> b p h ...')

                if has_reward_pred:
                    pred_rewards = rearrange(pred_rewards, 'h b p -> b p h')

                if has_discount_pred:
                    pred_discounts = rearrange(pred_discounts, 'h b p -> b p h')

            # evaluate

            if exists(fitness_fn):
                # introspect fitness fn params to dependency inject

                kwargs = dict(
                    pred_state_latents = pred_state_latents,
                    pred_next_encoded_states = pred_next_encoded_states,
                    pred_rewards = pred_rewards,
                    pred_discounts = pred_discounts,
                    pred_values = pred_values,
                    encoded_goal = encoded_goal,
                    goal_latent = goal_latent,
                    state_latents = state_latents,
                    actions = actions_cond,
                    usf = self.usf,
                    pred_state_entropies = pred_state_entropies,
                    skill_discriminator = self.skill_discriminator,
                    discount_factor = discount_factor
                )

                if 'pred_intrinsic_bonuses' in fitness_fn_params:
                    assert self.has_intrinsics, 'intrinsics must be passed into WorldModel'

                    flat_pred_state_latents, unpack = pack_with_inverse(pred_state_latents, '* d')
                    flat_actions, _ = pack_with_inverse(actions, '* d') if exists(actions) else (None, None)

                    bonuses = []
                    for intrinsic in self.intrinsics:
                        kw = dict(actions = flat_actions) if (accepts_kwarg(intrinsic.compute_bonus, 'actions') and exists(flat_actions)) else dict()
                        bonuses.append(unpack(intrinsic.compute_bonus(flat_pred_state_latents, **kw), '*'))

                    kwargs.update(pred_intrinsic_bonuses = tuple(bonuses))

                allowed_params = set(kwargs.keys())
                unknown_params = set(fitness_fn_params.keys()) - allowed_params
                assert is_empty(unknown_params), f"fitness_fn accepts unknown parameters: {unknown_params}. Allowed parameters are: {', '.join(allowed_params)}"

                fitness_fn_kwargs = {k: v for k, v in kwargs.items() if k in fitness_fn_params}
                fitnesses = fitness_fn(**fitness_fn_kwargs)

            elif exists(encoded_goal):
                # default to simple distance function if goal state provided

                dist_fn = default(goal_dist_fn, partial(F.smooth_l1_loss, reduction = 'none'))
                distance_to_goal = dist_fn(pred_next_encoded_states, encoded_goal.expand_as(pred_next_encoded_states))
                fitnesses = -reduce(distance_to_goal, 'b p h d -> b p', 'sum')
            else:
                # default to discounted rollout return + discounted terminal-gated value bootstrap

                fitnesses = rollout_return(
                    pred_rewards = pred_rewards,
                    pred_discounts = pred_discounts,
                    pred_values = pred_values,
                    discount_factor = discount_factor,
                    value_network = self.value_network,
                    value_risk_factor = value_risk_factor
                )

            return fitnesses, pred_state_latents

        # latent action model seeding logic

        latent_drawn_actions = None
        if exists(latent_action_model):
            curr_state_latents = self.to_state_latent(state_embeds)
            pop_state_latents = repeat(curr_state_latents, 'b d -> (b p) d', p = pop_size)
            chunk_sizes = default(latent_action_model_chunk_size, horizon)
            chunk_sizes = cast_tuple(chunk_sizes)

            assert sum(chunk_sizes) == horizon, f'latent action model chunk sizes must sum up to horizon ({horizon})'

            latent_drawn_actions = []
            step_state_latents = pop_state_latents
            step_rnn_memories = tree_map_tensor(partial(batch_repeat, r = pop_size), next_action_rnn_memories)
            chunk_action_conds = []

            for ind, chunk_size in enumerate(chunk_sizes):
                chunk_actions = latent_action_model.sample(
                    steps = latent_action_model_steps,
                    batch_size = batch * pop_size,
                    data_shape = (chunk_size, dim_action),
                    state_latent = step_state_latents
                )
                latent_drawn_actions.append(chunk_actions)

                is_last_chunk = ind == (len(chunk_sizes) - 1)

                if not is_last_chunk:
                    for step in range(chunk_size):
                        step_action = chunk_actions[:, step]
                        step_action_cond, step_rnn_memories = encode_action_step(step_action, step_rnn_memories)
                        step_state_latents, chunk_action_conds = step_state_by_actions(step_state_latents, step_action_cond, chunk_action_conds)

            latent_drawn_actions = cat(latent_drawn_actions, dim = 1)
            latent_drawn_actions = rearrange(latent_drawn_actions, '(b p) h d -> b p h d', b = batch, p = pop_size)

        # iterate

        def sample_discrete_population(probs, is_first):
            if is_first and exists(seed_actor):
                return seeded_discrete_ids, seeded_actions

            sampled = torch.multinomial(rearrange(probs, 'b h a -> (b h) a'), pop_size, replacement = True)
            ids = rearrange(sampled, '(b h) p -> b p h', b = batch, h = horizon)

            if is_first and discrete_action_repeat_frac > 0.:
                num_repeat = min(max(int(pop_size * discrete_action_repeat_frac), 1), self.dim_action, pop_size)
                repeat_ids = torch.multinomial(probs[:, 0], num_repeat, replacement = False)
                ids[:, -num_repeat:] = repeat(repeat_ids, 'b n -> b n h', h = horizon)

            if is_first and exists(seed_action) and include_unperturbed_seed:
                seed_ids = seed_action.to(device = device, dtype = torch.long)
                if seed_ids.ndim == 2:
                    seed_ids = rearrange(seed_ids, 'b h -> b 1 h')

                num_seed = min(seed_ids.shape[1], pop_size)
                ids[:, :num_seed] = seed_ids[:, :num_seed, :horizon]

            encoded = self.encode_actions(ids)

            if self.transition_action_space == 'global':
                encoded, unpack_global = pack_with_inverse(encoded, '* h d')
                encoded = unpack_global(self.action_linear_rnn(encoded, memories = past_rnn_memories))

            return ids, self.to_action_latent(encoded)

        fittest_discrete = None

        for generation in range(generations):
            is_first = generation == 0
            is_last = generation == generations - 1

            # instantiate population

            if discrete_cem:
                discrete_ids, actions = sample_discrete_population(probs, is_first)
            elif is_first and exists(seed_actor):
                actions = seeded_actions
            elif is_first and exists(latent_drawn_actions):
                actions = latent_drawn_actions
            else:
                actions = means + variances.sqrt() * torch.randn((batch, pop_size, horizon, dim_action), device = device)

                if is_first and exists(seed_action) and include_unperturbed_seed:
                    actions[:, :1] = seed_action

            if not discrete_cem:
                actions = actions.clamp(-1., 1.)

            # gradient updates for actions

            if has_gradient_steps:
                actions = actions.detach().requires_grad_()
                optimizer = gradient_optimizer([actions], lr = gradient_lr)

                with torch.enable_grad():
                    for _ in range(gradient_steps):
                        optimizer.zero_grad()
                        step_fitnesses, _ = evaluate_actions(actions)
                        loss = -step_fitnesses.sum()
                        loss.backward()
                        optimizer.step()
                        actions.data.clamp_(-1., 1.)

                actions = actions.detach()

            fitnesses, pred_state_latents = evaluate_actions(actions)

            # select the fittest

            topk = num_elites if not is_last else 1

            elite_indices = fitnesses.topk(topk, largest = True, dim = -1).indices

            # select the elites

            fittest_actions = batched_index_select(actions, elite_indices, dim = 1)
            if discrete_cem:
                fittest_discrete = batched_index_select(discrete_ids, elite_indices, dim = 1)

            if not is_last:
                if discrete_cem:
                    one_hot = F.one_hot(fittest_discrete, self.dim_action).float()

                    if has_cem_temperature:
                        weights = (fitnesses.gather(-1, elite_indices) * cem_temperature).softmax(dim = -1)
                        elite_probs = einx.dot('b p, b p h a -> b h a', weights, one_hot)
                    else:
                        elite_probs = reduce(one_hot, 'b p h a -> b h a', 'mean')

                    elite_probs = elite_probs * (1. - discrete_min_prob) + discrete_min_prob / self.dim_action
                    probs.lerp_(elite_probs, cem_ema_decay)
                    continue

                if has_cem_temperature:
                    elite_fitnesses = fitnesses.gather(-1, elite_indices)
                    weights = (elite_fitnesses * cem_temperature).softmax(dim = -1)

                    elite_means = einx.dot('b p, b p h d -> b 1 h d', weights, fittest_actions)

                    diffs = fittest_actions - elite_means
                    elite_vars = einx.dot('b p, b p h d -> b 1 h d', weights, diffs ** 2)
                else:
                    elite_means = reduce(fittest_actions, 'b p h d -> b 1 h d', 'mean')
                    elite_vars = reduce(fittest_actions, 'b p h d -> b 1 h d', partial(torch.var, unbiased = False))

                elite_vars = elite_vars.clamp_min(cem_min_var)

                # ema smoothing

                means.lerp_(elite_means, cem_ema_decay)
                variances.lerp_(elite_vars, cem_ema_decay)

        # return the top winner

        winning_actions = fittest_actions[:, 0]
        winning_pred_latents = batched_index_select(pred_state_latents, elite_indices[:, :1], dim = 1)[:, 0] if (return_pred_state_latents or return_pred_states) else None

        if discrete_cem:
            decoded_actions = fittest_discrete[:, 0]
        else:
            decoded_actions = winning_actions

            if not is_search_space_raw_action:
                decoded_actions = self.action_decoder(decoded_actions)

            if not self.continuous_actions:
                decoded_actions = decoded_actions.argmax(dim = -1)

        # return

        out = decoded_actions

        if return_action_latent:
            out = (decoded_actions, winning_actions)

        if return_pred_state_latents or return_pred_states:
            out = (*cast_tuple(out), winning_pred_latents)

        if not return_memories:
            return out

        next_memories = (next_state_rnn_memories, next_action_rnn_memories, next_model_memories)
        return out, next_memories

    @torch.no_grad()
    @temp_eval
    def plan_to_goal_embedding(
        self,
        states: States,
        actions,
        goal_embedding: Tensor,
        **plan_kwargs
    ):
        # plan against a goal already living in the non-contextual state-encoder
        # space, e.g. a c-slerp subgoal from `x_jepa.crl_planning`

        from x_jepa.crl_planning import subgoal_fitness

        assert 'fitness_fn' not in plan_kwargs, 'fitness_fn is supplied by plan_to_goal_embedding'

        return self.plan(
            states,
            actions,
            fitness_fn = subgoal_fitness(goal_embedding),
            **plan_kwargs
        )

    def crl_learner(self, *args, **kwargs):
        from x_jepa.crl_planning import XJepaCRLLearner
        return XJepaCRLLearner(self, *args, **kwargs)

    def crl_planner(self, *args, **kwargs):
        from x_jepa.crl_planning import XJepaCRLPlanner
        return XJepaCRLPlanner(self, *args, **kwargs)

    def test_time_adapter(self, *args, **kwargs):
        from x_jepa.test_time import TestTimeAdapter
        return TestTimeAdapter(self, *args, **kwargs)

    @torch.no_grad()
    def update_memories_with_action(
        self,
        action,
        memories,
        world_model_index = 0,
        use_ema_for_planning = False
    ):
        if not exists(memories):
            return memories

        state_rnn_memories, action_rnn_memories, model_memories = memories

        action = torch.as_tensor(action, device = self.device)
        action = rearrange(action, 'b ... -> b 1 ...')

        action_tokens = self.encode_actions(action)
        rnn_action_tokens, action_rnn_memories = self.action_linear_rnn(
            action_tokens,
            memories = action_rnn_memories,
            return_memories = True
        )

        world_model = self.get_world_model(world_model_index)
        prompt_model = world_model.ema_model if use_ema_for_planning else world_model.model
        _, model_memories = prompt_model(rnn_action_tokens, memories = model_memories, return_memories = True)

        return state_rnn_memories, action_rnn_memories, model_memories

    @torch.no_grad()
    @temp_eval
    def interact_with_environment(
        self,
        env,
        world_model_index: int = 0,
        max_steps = 1000,
        fitness_fn = None,
        goal_state = None,
        return_cpu = True,
        cast_double_to_float: bool = True,
        actor_module: str | None = None, # can be any custom key, but 'reflexive' or 'bc' are standard
        actor_temperature = 1.0,
        warm_start = False,
        callback: Callable[..., Any] | None = None,
        action_fn: Callable[..., Any] | None = None,
        commit_k_steps: int | None = None,
        horizon = 8,
        skill_id: int | Tensor | None = None,
        diversity_skill_loss_weight = 0.1,
        transition_risk_factor: float | Tensor | None = None,
        risk_factor: float | Tensor | None = None, # deprecated alias for transition_risk_factor
        value_risk_factor: float | Tensor | None = None,
        discount_factor: float | Tensor | None = None,
        risk_entropy_bonus_weight: float = 1.0,
        **plan_kwargs
    ):
        transition_risk_factor = default(transition_risk_factor, risk_factor, self.transition_risk_factor)
        value_risk_factor = default(value_risk_factor, self.value_risk_factor)
        discount_factor = resolve_discount(default(discount_factor, self.discount_factor))

        world_model = self.get_world_model(world_model_index)
        use_ema_for_planning = plan_kwargs.get('use_ema_for_planning', False)
        temporal_compression = world_model.temporal_compression
        has_temporal_compression = world_model.has_temporal_compression

        commit_k_steps = default(commit_k_steps, temporal_compression)
        horizon = max(horizon, commit_k_steps)

        if has_temporal_compression:
            assert divisible_by(commit_k_steps, temporal_compression), f'commit_k_steps ({commit_k_steps}) must be a multiple of temporal compression ({temporal_compression}) when using temporal compressed world model'
            horizon = round_up(horizon, temporal_compression)

        env = compose_env(
            env,
            ('tensor', dict(device = 'cpu' if return_cpu else self.device, cast_obs_to_float = cast_double_to_float)),
            'auto_batch'
        )

        states, actions, actor_log_probs, rewards, terminateds, truncateds, infos = [], [], [], [], [], [], []

        state, info = env.reset()

        first_state = state[0] if isinstance(state, (list, tuple)) else state
        batch, device = first_state.shape[0], first_state.device

        memories = None
        action_queue = []
        pred_state_latent_queue = []
        prev_plan = None

        # skills

        if self.use_diayn and not exists(skill_id):
            skill_id = torch.randint(0, self.num_skills, (batch,), device = device)

        if exists(skill_id):
            if is_tensor(skill_id):
                assert skill_id.numel() in (1, batch), f'skill_id numel ({skill_id.numel()}) must be 1 or match number of environments ({batch})'

            if not is_tensor(skill_id) or skill_id.numel() == 1:
                skill_id_val = skill_id.item() if is_tensor(skill_id) else skill_id
                skill_id = torch.full((batch,), skill_id_val, dtype = torch.long, device = device)

            skill_id = skill_id.to(device)
            assert skill_id.numel() == batch, f'skill_ids numel ({skill_id.numel()}) must equal number of environments ({batch})'

        skill_actor_cond = self.get_skill_actor_cond(skill_id)

        # some environment output related

        is_done = torch.zeros(batch, dtype = torch.bool, device = device)
        cumulative_rewards = torch.zeros(batch, device = device)
        episode_len = torch.zeros(batch, dtype = torch.long, device = device)

        for step in range(max_steps):
            is_last_step = step == (max_steps - 1)

            states.append(state)
            infos.append(info)

            empty_actions = torch.empty(batch, 0, self.dim_action, device = self.device)
            state = tree_map_tensor_to_device(state, self.device)

            # single timestep

            state_seq = tree_map_tensor(lambda t: rearrange(t, 'b ... -> b 1 ...'), state)
            prev_memories = memories

            if exists(action_fn):
                kwargs = filter_kwargs_for_fn(action_fn, step = step, state = state, env = env, info = info)
                action = action_fn(**kwargs)

                action = torch.as_tensor(action, device = self.device)

                if cast_double_to_float and action.dtype == torch.float64:
                    action = action.float()

                if action.ndim == 1:
                    action = rearrange(action, 'd -> 1 d')

            elif exists(actor_module):
                # encode state
                ema_encoded_state, ema_encoded_sensory_states, _ = self.encode_states(self.ema_state_encoder, state_seq)
                ema_state_tokens, _ = self.get_actor_state_tokens(
                    actor_module, state_seq, base_state_encoder = self.ema_state_encoder, base_state_tokens = ema_encoded_state
                )
                ema_state_latents = self.to_state_latent(ema_state_tokens)

                actor = self.actors[actor_module]

                actor_kwargs = dict(
                    state_latents = ema_state_latents,
                    state_tokens = ema_state_tokens,
                    sensory_layer_hiddens = ema_encoded_sensory_states,
                    temperature = actor_temperature,
                    return_log_prob = True,
                    discount = discount_factor,
                    transition_risk = transition_risk_factor,
                    value_risk = value_risk_factor
                )
                if exists(skill_actor_cond):
                    actor_kwargs.update(actor_cond = skill_actor_cond)

                action, step_log_prob = actor.sample(**actor_kwargs)

                action = rearrange(action, 'b 1 ... -> b ...')
                step_log_prob = rearrange(step_log_prob, 'b ... -> (b ...)')

                actor_log_probs.append(step_log_prob.cpu() if return_cpu else step_log_prob)
                memories = None
            else:
                if not action_queue:
                    if warm_start and exists(prev_plan):
                        # shift the previous plan by the committed steps, reuse it as the CEM mean
                        committed_steps = commit_k_steps
                        warm_seed = torch.cat([
                            prev_plan[:, committed_steps:],
                            prev_plan[:, -1:].expand(-1, committed_steps, -1)
                        ], dim = 1)
                        plan_kwargs = dict(plan_kwargs, seed_action = warm_seed)

                    # planning prompt carries only the current state - the executed action
                    # is appended to memory after env.step

                    plan_out, memories = self.plan(
                        states = state_seq,
                        actions = empty_actions,
                        fitness_fn = fitness_fn,
                        goal_state = goal_state,
                        memories = memories,
                        horizon = horizon,
                        return_memories = True,
                        return_pred_state_latents = True,
                        world_model_index = world_model_index,
                        skill_id = skill_id,
                        transition_risk_factor = transition_risk_factor,
                        value_risk_factor = value_risk_factor,
                        discount_factor = discount_factor,
                        **plan_kwargs
                    )

                    planned_actions, *rest = cast_tuple(plan_out)
                    pred_latents = rest[0] if rest else None
                    prev_plan = planned_actions

                    action_queue = [*planned_actions[:, :commit_k_steps].unbind(dim = 1)]
                    pred_state_latent_queue = [*pred_latents[:, :commit_k_steps].unbind(dim = 1)] if exists(pred_latents) else []

                action, *action_queue = action_queue

                if pred_state_latent_queue:
                    _, *pred_state_latent_queue = pred_state_latent_queue

            actions.append(action.cpu() if return_cpu else action)

            next_state, reward, terminated, truncated, info = env.step(action)

            if exists(memories):
                memories = self.update_memories_with_action(
                    action,
                    memories,
                    world_model_index = world_model_index,
                    use_ema_for_planning = use_ema_for_planning
                )

            # episode padding zeroes done envs' obs - restore the true terminal obs from info,
            # so the model never trains on zero states (which can masquerade as a goal)

            if isinstance(info, dict) and 'final_observation' in info:
                def restore_final_obs(real, final):
                    mask = torch.as_tensor(info['_final_observation'], dtype = torch.bool, device = real.device)

                    while mask.ndim < real.ndim:
                        mask = mask.unsqueeze(-1)

                    return torch.where(mask, torch.as_tensor(final, dtype = real.dtype, device = real.device), real)

                next_state = tree_map(restore_final_obs, next_state, info['final_observation'])

            if is_done.any():
                reward = reward.masked_fill(is_done, 0.)

            cumulative_rewards.add_(reward.flatten())
            episode_len.add_((~is_done).long())

            if is_last_step:
                truncated = truncated | ~is_done

            is_done |= terminated | truncated

            # envs freeze on done, so a dead env harmlessly consumes the remaining committed plan;
            # do not invalidate the queue on death (a mid-commit full-batch replan re-anchors the
            # model at a variable memory offset and destabilizes training)

            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)

            if exists(callback):
                kwargs = filter_kwargs_for_fn(
                    callback,
                    step = step,
                    state = state,
                    action = action,
                    next_state = next_state,
                    prev_memories = prev_memories,
                    memories = memories,
                    reward = reward,
                    terminated = terminated,
                    truncated = truncated,
                    info = info,
                    is_done = is_done,
                    cumulative_rewards = cumulative_rewards,
                    episode_len = episode_len,
                    world_model = self
                )
                callback(**kwargs)

            state = next_state

            if is_done.all():
                break

        # calculate returns

        states = tree_map(lambda *t: stack(t, dim = 1), *states)
        actions, rewards, terminateds, truncateds = tuple(torch.stack(t, dim = 1) for t in (actions, rewards, terminateds, truncateds))

        states, actions, rewards, terminateds, truncateds = tree_map_tensor_to_device((states, actions, rewards, terminateds, truncateds), self.device)

        base_reward = rewards

        # transition risk reward adjustment (aleatoric risk - exploration bonus for
        # stochastic transitions) - https://arxiv.org/abs/2102.05371

        transition_risk_reward = None
        if exists(transition_risk_factor) and world_model.probabilistic_state_transition:
            with torch.no_grad():
                state_latents = self.to_state_latent(self.encode_states(self.ema_state_encoder, states)[0])
                action_cond = actions if self.is_transition_action_space_raw else self.to_action_latent(actions)

                is_chunked = False

                if world_model.transition_is_prefix:
                    transition_state_latents, transition_action_cond = state_latents, action_cond

                    if has_temporal_compression:
                        chunked_actions, stop_offset = self.chunked_transition_actions(actions, states.shape[1], temporal_compression)

                        if exists(chunked_actions):
                            is_chunked = True
                            transition_state_latents = transition_state_latents[:, :stop_offset][:, ::temporal_compression]
                            transition_action_cond = chunked_actions

                    transition_logits, _ = world_model.state_transition(transition_state_latents, transition_action_cond, horizon = 1)

                    # mtp - risk rewards only the executed transition, so take the immediate next latent (offset 0)

                    transition_logits = transition_logits[:, :, 0, 0] if transition_logits.ndim == 5 else transition_logits[:, :, 0]
                else:
                    transition_logits = world_model.state_transition((state_latents, action_cond))

                distr = world_model.state_transition_beta_distr(transition_logits, return_distr = True)

                transition_entropy = reduce(distr.entropy().exp(), 'b n ... d -> b n', 'sum')
                transition_risk_reward = cast_tensor(transition_risk_factor) * transition_entropy * risk_entropy_bonus_weight

                if is_chunked:
                    # spread each compressed-step risk over its `temporal_compression` raw steps, zero for the tail

                    transition_risk_reward = transition_risk_reward.repeat_interleave(temporal_compression, dim = 1)
                    transition_risk_reward = F.pad(transition_risk_reward, (0, states.shape[1] - stop_offset))

                rewards = rewards + transition_risk_reward

        with torch.no_grad():
            state = tree_map_tensor_to_device(state, self.device)

            # treat as a single timestep sequence

            state_seq = tree_map_tensor(lambda t: rearrange(t, 'b ... -> b 1 ...'), state)

            ema_encoded_state, _, _ = self.encode_states(self.ema_state_encoder, state_seq)

            # encode state with ema model for bootstrapping value

            ema_val_state_tokens, _ = self.get_value_state_tokens(
                state_seq,
                base_state_encoder = self.ema_state_encoder
            )

            ema_state_tokens = rearrange(ema_val_state_tokens, 'b 1 ... -> b ...')
            ema_state_latents = self.to_state_latent(ema_state_tokens)

            # get next values

            next_values = self.value_network.forward_ema(
                ema_state_tokens,
                ema_state_latents,
                discount = discount_factor,
                transition_risk = transition_risk_factor,
                value_risk = value_risk_factor,
                squeeze_out = True
            )

        all_ema_state_latents = None
        has_diayn = self.use_diayn and diversity_skill_loss_weight > 0.
        requires_state_latents = has_diayn or exists(self.value_network)

        if requires_state_latents:

            # encode the entire trajectory to store state latents

            all_states = tree_map_tensor_to_device(states, self.device)
            all_ema_encoded_states, _, _ = self.encode_states(self.ema_state_encoder, all_states)
            all_ema_state_latents = self.to_state_latent(all_ema_encoded_states)

        # diayn

        skill_ids_tensor = None
        if exists(skill_id):
            seq_len = actions.shape[1]
            skill_ids_tensor = repeat(skill_id, 'b -> b t', t = seq_len) if is_tensor(skill_id) else torch.full((batch, seq_len), fill_value = skill_id, dtype = torch.long, device = self.device)

        has_intrinsic_skill_reward = self.use_diayn and diversity_skill_loss_weight > 0. and exists(skill_ids_tensor)
        skill_reward = None

        if has_intrinsic_skill_reward:
            with torch.no_grad():
                diversity_skill_reward = self.skill_discriminator.compute_intrinsic_reward(
                    all_ema_state_latents,
                    skill_ids_tensor,
                    actions = actions
                )
                skill_reward = diversity_skill_reward * diversity_skill_loss_weight

            rewards = rewards + skill_reward

        # returns

        returns = calc_returns(rewards, terminateds, next_values, discount_factor)

        batch_discount = cast_tensor(discount_factor).to(self.device).expand(batch)
        returns = (batch_discount, returns)

        # actor log prob for ppo

        actor_log_probs = actor_log_probs if not is_empty(actor_log_probs) else None
        actor_log_probs = maybe(stack)(actor_log_probs, dim = 1)

        experience = Experience(
            states = states,
            actions = actions,
            actor_log_probs = actor_log_probs,
            rewards = rewards,
            terminated = terminateds,
            truncated = truncateds,
            infos = infos,
            episode_len = episode_len,
            cumulative_rewards = cumulative_rewards,
            returns = returns,
            state_latents = all_ema_state_latents,
            skill_ids = skill_ids_tensor,
            discount_factor = discount_factor,
            transition_risk_factor = transition_risk_factor,
            value_risk_factor = value_risk_factor,
            base_reward = base_reward,
            transition_risk_reward = transition_risk_reward,
            skill_reward = skill_reward
        )

        if return_cpu:
            experience = tree_map_tensor_to_device(experience, 'cpu')

        return experience

    def forward(
        self,
        states: States,
        actions,
        world_model_index: int = 0,
        mask: Tensor | None = None,
        lens: Tensor | None = None,
        returns = None,
        rewards = None,
        dones = None,
        discounts = None,
        discount_factor = None,
        n_step: int | None = None,
        behavior_clone: bool | str | tuple[str, ...] | list[str] = True,
        behavior_clone_weight: Tensor | None = None, # Float['batch'] - per-trajectory weight on the behavior-clone loss, generalizing a mask (0./1. weights recover masking); when given, the actor loss is returned per-batch (b,) and excluded from the total loss, so the caller owns the weighted reduction
        return_loss = True,
        return_outputs = False,
        memories = None,
        return_memories = False,
        masked_loss_average_mode: str | None = None
    ):
        assert not (exists(mask) and exists(lens)), 'cannot pass both mask and lens'

        device = self.device

        batch, state_len = shape(first_tensor(states), '[b n] ...')
        action_len = size(actions, 'b [n] ...')
        assert action_len in {state_len, state_len - 1}

        if exists(lens):
            mask = lens_to_mask(lens, max_len = state_len)

        masked_loss_average_mode = default(masked_loss_average_mode, self.masked_loss_average_mode)

        if exists(behavior_clone_weight):
            behavior_clone_weight = behavior_clone_weight.to(device)

        world_model = self.get_world_model(world_model_index)
        temporal_compression = world_model.temporal_compression
        has_temporal_compression = world_model.has_temporal_compression

        if has_temporal_compression and exists(actions) and action_len > 0 and not actions.is_floating_point():
            actions = self.encode_actions(actions)

        states, orig_actions, mask, returns, rewards, dones = extract_temporal_compressed_lanes(
            states, actions, mask = mask, returns = returns, rewards = rewards, dones = dones, temporal_compression = temporal_compression
        )

        # with temporal compression, the prefix transition consumes the `temporal_compression` raw
        # actions of each compressed step as a flattened chunk (instead of the mean-pooled action),
        # so build the chunked action lane here

        transition_action_cond = None

        if has_temporal_compression and world_model.transition_is_prefix:
            transition_action_cond, _ = self.chunked_transition_actions(actions, state_len, temporal_compression)

        batch, state_len = shape(first_tensor(states), '[b n] ...')
        action_len = size(orig_actions, 'b [n] ...')
        valid_target_mask = mask[:, 1:] if exists(mask) else None
        valid_input_mask = mask[:, :-1] if exists(mask) else None
        actions = pad_right_at_dim_to(orig_actions, state_len, dim = 1)

        # handle memories

        state_rnn_memories = action_rnn_memories = model_memories = None

        if exists(memories):
            state_rnn_memories, action_rnn_memories, model_memories = memories

        next_model_memories = dict()

        # generate structured dropout mask

        sensory_layer_masks = None

        if self.training and (self.has_sensory_dropout or self.use_structured_sensory_dropout):
            num_senses = len(self.state_encoder)
            sensory_layer_masks = torch.ones((num_senses, batch, state_len), dtype = torch.bool, device = device)

            if self.has_sensory_dropout:
                keep_sensory = torch.rand((num_senses, batch, 1), device = device) > self.sensory_dropout_prob
                sensory_layer_masks &= keep_sensory

            if self.use_structured_sensory_dropout:
                keep_structured = torch.rand((num_senses, batch, state_len), device = device) < self.structured_sensory_dropout_keep_prob
                sensory_layer_masks &= keep_structured

            sensory_layer_masks = sensory_layer_masks.unbind(dim = 0)

        # encode the states and actions, todo: do mixture of transformers, a la VLAs

        state_tokens, sensory_layer_hiddens, sensory_for_alignment = self.encode_states(self.state_encoder, states, sensory_layer_masks)
        ema_encoded_state, _, _ = self.encode_states(self.ema_state_encoder, states)

        # perceptual gating

        if self.use_perception_film:
            state_tokens = self.perception_film(state_tokens)

        action_tokens = self.encode_actions(actions)

        # linear rnns for contextualizing states and actions separately, and for potential path integration and idm

        rnn_state_tokens, next_state_rnn_memories = self.state_linear_rnn(
            state_tokens,
            memories = state_rnn_memories,
            return_memories = True
        )

        rnn_action_tokens, next_action_rnn_memories = self.action_linear_rnn(
            action_tokens,
            memories = action_rnn_memories,
            return_memories = True
        )

        # levljepa cross-modal prediction between states and actions

        align_pre_state_action_repr_loss = self.zero
        align_pre_state_action_repr_sigreg_loss = self.zero

        if (
            self.has_align_pre_state_action_repr_loss or
            self.has_align_pre_state_action_repr_sigreg
        ):
            align_next_state_tokens, align_curr_state_tokens, align_action_tokens = rnn_state_tokens[:, 1:], rnn_state_tokens[:, :-1], rnn_action_tokens[:, :-1]

            if self.has_align_pre_state_action_repr_loss:
                pred_action_from_state = self.state_to_action_pred(align_next_state_tokens)
                pred_state_from_action = self.action_to_state_pred(align_action_tokens)

                raw_action_loss_from_state = F.mse_loss(pred_action_from_state, align_action_tokens, reduction = 'none')
                raw_state_loss_from_action = F.mse_loss(pred_state_from_action, align_curr_state_tokens, reduction = 'none')

                action_loss_from_state = masked_mean(raw_action_loss_from_state, valid_input_mask, average_mode = masked_loss_average_mode)
                state_loss_from_action = masked_mean(raw_state_loss_from_action, valid_input_mask, average_mode = masked_loss_average_mode)

                align_pre_state_action_repr_loss = (action_loss_from_state + state_loss_from_action) / 2

            if self.has_align_pre_state_action_repr_sigreg:
                align_pre_state_action_repr_sigreg_loss = (
                    self.reg(apply_mask(align_next_state_tokens, valid_input_mask)) +
                    self.reg(apply_mask(align_action_tokens, valid_input_mask))
                ) / 2

        # cross sensory alignment (vljepa method)

        cross_sensory_align_loss = self.zero
        cross_sensory_align_sigreg_loss = self.zero
        cross_sensory_align_breakdown = tuple()

        if self.has_cross_sensory_align:
            if self.has_cross_sensory_align_sigreg:
                unique_indices = {idx for pair in self.cross_sensory_align_pairs for idx in pair}
                cross_sensory_align_sigreg_loss = sum(
                    self.reg(apply_mask(sensory_for_alignment[idx], mask))
                    for idx in unique_indices
                ) / len(unique_indices)

            pair_losses = []
            for (src_idx, tgt_idx), predictor in zip(self.cross_sensory_align_pairs, self.cross_sensory_preds):
                pred_tgt = predictor(sensory_for_alignment[src_idx])
                raw_pair_loss = F.mse_loss(pred_tgt, sensory_for_alignment[tgt_idx], reduction = 'none')
                pair_loss = masked_mean(raw_pair_loss, mask, average_mode = masked_loss_average_mode)
                pair_losses.append(CrossSensoryPairLoss(src_idx, tgt_idx, pair_loss))

            cross_sensory_align_loss = sum(p.loss for p in pair_losses) / len(pair_losses)
            cross_sensory_align_breakdown = tuple(pair_losses)

        # now we interleave the states and actions

        tokens = rearrange([rnn_state_tokens, rnn_action_tokens], 'sa b n d -> b (n sa) d')

        # pass sensory hiddens as attention residual layer hiddens

        wm_past_layers = None
        wm_past_layers_mask = None

        if self.pass_sensory_hiddens_to_world_model:
            wm_past_layers = [rearrange([h, torch.zeros_like(h)], 'sa b n d -> b (n sa) d') for h in sensory_layer_hiddens]

            wm_past_layers_mask = []
            masks = default(sensory_layer_masks, (None,) * len(self.num_sensory_views))

            for views, sensory_m in zip(self.num_sensory_views, masks):
                state_mask = and_masks([mask, sensory_m])

                if not exists(state_mask):
                    state_mask = torch.ones((batch, state_len), dtype = torch.bool, device = device)

                action_mask = torch.zeros_like(state_mask)

                interleaved_mask = rearrange([state_mask, action_mask], 'sa b n -> b (n sa)')

                for _ in range(views):
                    wm_past_layers_mask.append(interleaved_mask)

        # the action conditioning for the state latents that determine its transition

        if self.transition_action_space == 'raw':
            action_cond = orig_actions

        elif self.transition_action_space == 'local':
            action_cond = self.to_action_latent(action_tokens)

        elif self.transition_action_space == 'global':
            action_cond = self.to_action_latent(rnn_action_tokens)

        action_cond = action_cond[:, :orig_actions.shape[1]]

        # forward world model

        world_model = self.get_world_model(world_model_index)

        (wm_total_loss, wm_loss_breakdown), agent_outputs = world_model(
            tokens = tokens,
            action_cond = action_cond,
            ema_encoded_state = ema_encoded_state,
            to_state_latent = self.to_state_latent,
            mask = mask,
            valid_target_mask = valid_target_mask,
            masked_loss_average_mode = masked_loss_average_mode,
            reg = self.reg,
            past_layers = wm_past_layers,
            past_layers_mask = wm_past_layers_mask,
            model_memories = model_memories,
            prepend_memories = None,
            has_episodic_mem = self.has_episodic_mem,
            episodic_mems = getattr(self, 'episodic_mems', None),
            transition_action_cond = transition_action_cond,
            rewards = rewards,
            dones = dones
        )

        embeds = agent_outputs['embeds']
        world_model_hiddens = agent_outputs['world_model_hiddens']
        next_model_memories = agent_outputs['next_model_memories']
        state_latents_full = agent_outputs['state_latents_full']

        # memories from world model

        next_memories = (next_state_rnn_memories, next_action_rnn_memories, next_model_memories)

        # early return with embed for testing

        if not return_loss:
            out = dict(embeds = embeds)
            return (out, next_memories) if return_memories else out

        # action decoder

        action_recon_loss = self.zero

        if self.need_learned_action_decoder:
            decoded_actions = self.action_decoder(action_cond)

            recon_orig_actions = orig_actions[:, :decoded_actions.shape[1]]

            if self.continuous_actions:
                raw_action_loss = F.mse_loss(recon_orig_actions, decoded_actions, reduction = 'none')
            else:
                raw_action_loss = F.cross_entropy(
                    rearrange(decoded_actions, 'b n c -> b c n'),
                    recon_orig_actions.long(),
                    reduction = 'none'
                )

            valid_action_mask = mask[:, :raw_action_loss.shape[1]] if exists(mask) else None
            action_recon_loss = masked_mean(raw_action_loss, valid_action_mask, average_mode = masked_loss_average_mode)

        # resolve discount conditioning (supports scalar, per-batch / per-step tensor, or (min, max) UVFA range)

        tuple_discounts, returns_tensor = returns if isinstance(returns, (tuple, list)) else (None, returns)
        has_custom_discounts = exists(discounts) or exists(discount_factor) or (isinstance(self.discount_factor, tuple) and not exists(tuple_discounts))
        discounts = resolve_discount(
            default(discounts, discount_factor, tuple_discounts, self.discount_factor),
            batch = batch,
            device = device,
            dtype = self.zero.dtype,
            sample = True
        )

        # universal successor features - reward-free TD on the final contextual state latents

        usf_loss = self.zero

        if exists(self.usf) and self.usf_loss_weight != 0.:
            usf_loss = self.usf.compute_loss(
                state_latents_full,
                action_cond,
                discount = default(self.usf_discount_factor, discounts),
                mask = mask,
                dones = dones
            )

        # behavior clone
        # with a per-batch weight, the weighted per-batch loss stays for the caller and the aggregate stays zero

        actor_bc_loss = self.zero
        actor_losses = dict()

        has_bc_weight = exists(behavior_clone_weight)

        bc_seq_len = state_tokens.shape[1] - 1

        if self.has_actors and behavior_clone and bc_seq_len > 0:
            if isinstance(behavior_clone, str):
                behavior_clone_actors = [behavior_clone]
            elif isinstance(behavior_clone, (tuple, list)):
                behavior_clone_actors = behavior_clone
            else:
                behavior_clone_actors = list(self.actors.keys())

            actor_discounts = cap_at_seq_len(discounts, bc_seq_len) if (is_tensor(discounts) and discounts.ndim == 2) else discounts

            for name, actor in self.actors.items():
                if name not in behavior_clone_actors:
                    continue

                loss_weight = self.actor_loss_weights[name]

                if loss_weight == 0.:
                    continue

                actor_state_tokens, actor_sensory_hiddens = self.get_actor_state_tokens(
                    name,
                    tree_map_tensor(lambda t: t[:, :bc_seq_len], states),
                    base_state_tokens = tree_map_detach(state_tokens[:, :bc_seq_len])
                )
                actor_state_latents = self.to_state_latent(actor_state_tokens)

                actor_bc_loss_for_name = actor(
                    target_actions = orig_actions[:, :bc_seq_len],
                    mask = valid_input_mask,
                    masked_loss_average_mode = masked_loss_average_mode,
                    per_batch = has_bc_weight,
                    state_latents = actor_state_latents,
                    state_tokens = actor_state_tokens,
                    action_cond = tree_map_detach(action_cond),
                    action_tokens = tree_map_detach(action_tokens),
                    sensory_layer_hiddens = actor_sensory_hiddens,
                    world_model_hiddens = tree_map_detach(world_model_hiddens) if exists(world_model_hiddens) else None,
                    discount = actor_discounts,
                    memories = model_memories[name] if exists(model_memories) and name in model_memories else None,
                    return_memories = return_memories
                )

                if return_memories:
                    actor_bc_loss_for_name, next_actor_memory = actor_bc_loss_for_name
                    next_model_memories[name] = next_actor_memory

                if has_bc_weight:
                    actor_bc_loss_for_name = actor_bc_loss_for_name * behavior_clone_weight

                actor_losses[name] = actor_bc_loss_for_name

                if not has_bc_weight:
                    actor_bc_loss = actor_bc_loss + actor_bc_loss_for_name * loss_weight

        # value head

        value_loss = self.zero

        if exists(rewards) and (has_custom_discounts or (not exists(returns_tensor) and exists(n_step))):
            with torch.no_grad():
                r_len = rewards.shape[1]
                target_state_latents_full = agent_outputs['target_state_latents_full']
                ema_val_all = self.value_network.forward_ema(
                    ema_encoded_state,
                    target_state_latents_full,
                    discounts
                )
                ema_val_mean, _ = self.value_network.mean_and_uncertainty(ema_val_all)

                state_valid_len = mask.long().sum(dim = -1) if exists(mask) else torch.full((batch,), state_len, device = device, dtype = torch.long)
                last_state_idx = (state_valid_len - 1).clamp(min = 0, max = state_len - 1)
                next_values = ema_val_mean.gather(1, last_state_idx[:, None]).squeeze(1)

                dones_for_ret = dones[:, :r_len].bool() if exists(dones) else torch.zeros((batch, r_len), dtype = torch.bool, device = device)
                r_mask = (mask[:, :r_len] if (action_len == state_len or r_len == state_len) else valid_target_mask[:, :r_len]) if exists(mask) else None

                returns_tensor = calc_returns(
                    rewards[:, :r_len],
                    dones_for_ret,
                    next_values,
                    default(discounts, 0.99),
                    mask = r_mask
                )

        if exists(n_step) and exists(returns_tensor):
            with torch.no_grad():
                seq_len = returns_tensor.shape[1]
                target_state_latents_full = agent_outputs['target_state_latents_full']
                disc_seq = cap_at_seq_len(discounts, seq_len) if (is_tensor(discounts) and discounts.ndim == 2) else discounts

                ema_values = self.value_network.forward_ema(
                    cap_at_seq_len(ema_encoded_state, seq_len),
                    cap_at_seq_len(target_state_latents_full, seq_len),
                    disc_seq
                )
                if returns_tensor.ndim == 2:
                    ema_values, _ = self.value_network.mean_and_uncertainty(ema_values)

                val_mask = (mask[:, :seq_len] if (action_len == state_len or seq_len == state_len) else valid_target_mask[:, :seq_len]) if exists(mask) else None
                valid_len = val_mask.long().sum(dim = -1, keepdim = True) if exists(val_mask) else None

                returns_tensor = n_step_td_target(
                    returns_tensor,
                    ema_values,
                    discounts = disc_seq,
                    n_step = n_step,
                    valid_len = valid_len,
                    dones = dones
                )

        val_state_tokens, _ = self.get_value_state_tokens(states, base_state_tokens = state_tokens)
        val_state_latents = self.frac_gradient(self.to_state_latent(val_state_tokens))
        pred_values = self.value_network(val_state_tokens, val_state_latents, discounts)

        if exists(returns_tensor):
            seq_len = returns_tensor.shape[1]
            val_loss_mask = (mask[:, :seq_len] if (action_len == state_len or seq_len == state_len) else valid_target_mask[:, :seq_len]) if exists(mask) else None

            value_loss = self.value_network.compute_loss(
                cap_at_seq_len(pred_values, seq_len),
                returns_tensor,
                cond = cap_at_seq_len((val_state_tokens, val_state_latents), seq_len),
                mask = val_loss_mask,
                average_mode = masked_loss_average_mode
            )

            plan_cond = (ema_encoded_state.detach(), state_latents_full.detach())
            plan_pred_values = self.value_network(*plan_cond, discounts)

            plan_value_loss = self.value_network.compute_loss(
                cap_at_seq_len(plan_pred_values, seq_len),
                returns_tensor,
                cond = cap_at_seq_len(plan_cond, seq_len),
                mask = val_loss_mask,
                average_mode = masked_loss_average_mode
            )

            value_loss = (value_loss + plan_value_loss) * 0.5

        # action latent uniform loss

        action_latent_wasserstein_loss = self.zero

        if self.has_action_latent_wasserstein_loss:
            action_latent_wasserstein_loss = uniform_wasserstein_loss(action_cond)

        # temporal straightening loss

        temporal_straightening_loss_val = self.zero

        if self.has_temporal_straightening_loss:
            temporal_straightening_loss_val = temporal_straightening_loss(state_latents_full)

        # goal generator loss

        goal_loss = self.zero

        if self.learn_goal_generator and exists(returns_tensor):
            seq_len = returns_tensor.shape[1]
            flat_state_latents = rearrange(cap_at_seq_len(state_latents_full, seq_len).detach(), '... d -> (...) d')

            flat_returns = rearrange(returns_tensor, '... -> (...)')

            goal_loss = self.goal_flow_matching(flat_state_latents, returns = flat_returns)

        # intrinsics loss

        intrinsics_loss = self.zero
        intrinsics_breakdown = tuple()

        if self.has_intrinsics:
            flat_state_latents, _ = pack_with_inverse(state_latents_full, '* d')
            flat_actions, _ = pack_with_inverse(orig_actions, '* d') if exists(orig_actions) else (None, None)

            # pair each action with the state it was taken from, within its own trajectory - actions can be one shorter than states

            flat_state_latents_for_actions = None

            if exists(orig_actions):
                flat_state_latents_for_actions, _ = pack_with_inverse(state_latents_full[:, :orig_actions.shape[1]], '* d')

            ind_losses = []
            for intrinsic, frac_grad_fn in zip(self.intrinsics, self.intrinsic_frac_gradients):
                intrinsic_latents = frac_grad_fn(flat_state_latents)

                if accepts_kwarg(intrinsic.compute_loss, 'actions') and exists(flat_actions):
                    ind_loss = intrinsic.compute_loss(frac_grad_fn(flat_state_latents_for_actions), actions = flat_actions)
                else:
                    ind_loss = intrinsic.compute_loss(intrinsic_latents)

                ind_losses.append(ind_loss)

            if not is_empty(ind_losses):
                intrinsics_loss = sum(ind_losses)
                intrinsics_breakdown = tuple(ind_losses)

        # perception ssl

        perception_ssl_loss, perception_ssl_breakdown = self.compute_perception_ssl(states, mask = mask)

        # accretive world-model anchor loss

        anchor_loss = self.anchor.loss(self) if (exists(self.anchor) and self.anchor_loss_weight != 0.) else self.zero

        # losses

        loss_breakdown = Losses(
            wm_total_loss,
            *wm_loss_breakdown,
            action_recon_loss,
            actor_bc_loss,
            actor_losses,
            value_loss,
            action_latent_wasserstein_loss,
            goal_loss,
            temporal_straightening_loss_val,
            align_pre_state_action_repr_loss,
            align_pre_state_action_repr_sigreg_loss,
            cross_sensory_align_loss,
            cross_sensory_align_sigreg_loss,
            cross_sensory_align_breakdown,
            intrinsics_loss,
            intrinsics_breakdown,
            usf_loss,
            perception_ssl_loss,
            perception_ssl_breakdown,
            anchor_loss
        )

        total_loss = (
            wm_total_loss +
            action_recon_loss * self.action_recon_loss_weight +
            actor_bc_loss +
            value_loss * self.value_loss_weight +
            action_latent_wasserstein_loss * self.action_latent_wasserstein_loss_weight +
            goal_loss * self.goal_loss_weight +
            temporal_straightening_loss_val * self.temporal_straightening_loss_weight +
            align_pre_state_action_repr_loss * self.align_pre_state_action_repr_loss_weight +
            align_pre_state_action_repr_sigreg_loss * self.align_pre_state_action_repr_sigreg_weight +
            cross_sensory_align_loss * self.cross_sensory_align_loss_weight +
            cross_sensory_align_sigreg_loss * self.cross_sensory_align_sigreg_weight +
            intrinsics_loss * self.intrinsic_loss_weight +
            usf_loss * self.usf_loss_weight +
            perception_ssl_loss * self.perception_ssl_loss_weight +
            anchor_loss * self.anchor_loss_weight
        )

        out = (total_loss, loss_breakdown)
        if return_outputs:
            out = (*out, agent_outputs)

        return (out, next_memories) if return_memories else out

# test-time training

class TTTModuleWrapper(Module):
    def __init__(self, module: Module):
        super().__init__()
        self.module = module
        self.batch_params = None

    def forward(self, *args, **kwargs):
        if not exists(self.batch_params):
            return self.module(*args, **kwargs)

        def call_single(params, *args_single):
            return functional_call(self.module, params, args_single, kwargs)

        return vmap(call_single)(self.batch_params, *args)

class TTTMetaLearningLoss(Module):
    def __init__(
        self,
        *,
        dim,
        num_classes,
        depth = 1,
        heads = 4,
        dim_head = 64
    ):
        super().__init__()
        self.encoder = Transformer(
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            causal = False
        )

        self.to_prediction = nn.Sequential(
            RMSNorm(dim),
            LinearNoBias(dim, num_classes)
        )
        self.to_meta_prediction = nn.Sequential(
            RMSNorm(dim),
            LinearNoBias(dim, num_classes)
        )

    def forward(self, hiddens, mask = None):
        pred = self.to_prediction(hiddens)

        encoded = self.encoder(hiddens)
        meta_pred = self.to_meta_prediction(encoded)

        prob_earlier = pred.softmax(dim = -1)
        log_prob_encoded = meta_pred.log_softmax(dim = -1)

        loss = F.kl_div(log_prob_encoded, prob_earlier, reduction = 'none').sum(dim = -1)
        return masked_mean(loss, mask)

class TestTimeTrainer(Module):
    def __init__(
        self,
        model: Module,
        ttt_module_paths: tuple[str, ...],
        ttt_loss_module: Module,
        ttt_lr = 1e-3,
        ttt_wd = 0.01
    ):
        super().__init__()
        self.model = model
        self.ttt_module_paths = ttt_module_paths
        self.ttt_lr = ttt_lr
        self.ttt_wd = ttt_wd

        self.ttt_loss_module = ttt_loss_module
        self.ttt_wrappers = dict()

        for path in self.ttt_module_paths:
            if path in self.ttt_wrappers:
                continue

            mod = get_module_by_path(model, path)
            wrapper = TTTModuleWrapper(mod)
            set_module_by_path(model, path, wrapper)
            self.ttt_wrappers[path] = wrapper

    @property
    def has_ttt(self):
        return len(self.ttt_wrappers) > 0

    def init_ttt(self, batch):
        if not self.has_ttt:
            return

        for wrapper in self.ttt_wrappers.values():
            wrapper.batch_params = tree_map_tensor(
                lambda t: repeat(t, '... -> b ...', b = batch),
                dict(wrapper.module.named_parameters())
            )

    def detach_params(self):
        if not self.has_ttt:
            return

        for wrapper in self.ttt_wrappers.values():
            wrapper.batch_params = tree_map_detach(
                wrapper.batch_params,
                preserve_requires_grad = True
            )

    def update(
        self,
        hiddens,
        mask = None,
        create_graph = False
    ):
        if not self.has_ttt:
            return

        loss_t_per_batch = self.ttt_loss_module(hiddens, mask = mask)

        all_batch_params = [
            param
            for path in self.ttt_module_paths
            for param in self.ttt_wrappers[path].batch_params.values()
        ]

        grads = torch.autograd.grad(
            loss_t_per_batch.sum(),
            all_batch_params,
            create_graph = create_graph,
            retain_graph = create_graph,
            allow_unused = True
        )

        # update parameters with gradients

        grads_iter = iter(grads)

        for path in self.ttt_module_paths:
            wrapper = self.ttt_wrappers[path]

            new_batch_params = dict()
            for tgt_name, tgt_param in wrapper.batch_params.items():
                grad = next(grads_iter)
                if exists(grad):
                    grad_update = self.ttt_lr * grad
                    wd_update = self.ttt_lr * self.ttt_wd * tgt_param
                    tgt_param = tgt_param - grad_update - wd_update

                if not create_graph:
                    tgt_param = tgt_param.detach().requires_grad_()

                new_batch_params[tgt_name] = tgt_param

            wrapper.batch_params = new_batch_params

# rollout wrapper for chunking and test-time training

class AgentRolloutWrapper(Module):
    def __init__(
        self,
        agent: Module,
        world_model_index = 0,
        chunk_size = 128,
        tbptt_steps = 2,
        ttt_module_paths: tuple[str, ...] = tuple(),
        ttt_update_perception_film = False,
        ttt_lr = 1e-3,
        ttt_wd = 0.01,
        ttt_loss_module: Module | None = None
    ):
        super().__init__()
        self.agent = agent
        assert 0 <= world_model_index < len(agent.world_models), f'world_model_index {world_model_index} is invalid for agent with {len(agent.world_models)} world model(s)'
        self.world_model_index = world_model_index
        self.chunk_size = chunk_size
        self.tbptt_steps = tbptt_steps

        # append perception film to ttt paths if enabled

        if ttt_update_perception_film:
            assert agent.use_perception_film, 'Agent must have use_perception_film=True to update it via TTT'
            ttt_module_paths = (*ttt_module_paths, 'perception_film')

        self.has_ttt = len(ttt_module_paths) > 0
        self.ttt_trainer = None

        if self.has_ttt:
            assert exists(ttt_loss_module), 'ttt_loss_module must be provided if ttt_module_paths is provided'

            mapped_ttt_module_paths = []
            for path in ttt_module_paths:
                if path.startswith('model.'):
                    mapped_ttt_module_paths.append(f'world_models.{world_model_index}.{path}')
                else:
                    mapped_ttt_module_paths.append(path)

            self.ttt_trainer = TestTimeTrainer(
                model = agent,
                ttt_module_paths = tuple(mapped_ttt_module_paths),
                ttt_loss_module = ttt_loss_module,
                ttt_lr = ttt_lr,
                ttt_wd = ttt_wd
            )
            assert tbptt_steps > 1, 'tbptt_steps must be greater than 1 if ttt is turned on'

        # hook to capture hiddens during ttt

        self._captured_hiddens = None
        if self.has_ttt:
            def hook(module, args, kwargs, output):
                _, layer_hiddens = output[0]
                *_, last_layer_hidden = layer_hiddens
                self._captured_hiddens = last_layer_hidden

            world_model = agent.get_world_model(world_model_index)
            world_model.model.register_forward_hook(hook, with_kwargs = True)

    def forward(
        self,
        states,
        actions = None,
        world_model_index: int | None = None,
        returns = None,
        memories = None,
        return_memories = False,
        behavior_clone = True,
        return_loss = True
    ):
        state_tensor = first_tensor(states)
        batch, seq_len = state_tensor.shape[:2]

        # auto-initialize ttt if starting a new sequence

        if self.has_ttt and not exists(memories):
            self.ttt_trainer.init_ttt(batch)

        # iterate over chunks

        num_chunks = math.ceil(seq_len / self.chunk_size)
        total_loss_accum = 0.
        last_loss_breakdown = None
        out_embeds = []

        forward_context = torch.enable_grad if self.has_ttt else nullcontext

        with forward_context():
            for idx in range(num_chunks):
                is_last_chunk = (idx == num_chunks - 1)
                should_detach = divisible_by(idx + 1, self.tbptt_steps)

                # fetch chunk inputs

                start, end = idx * self.chunk_size, (idx + 1) * self.chunk_size

                def get_chunk(t):
                    return t[:, start:end] if is_tensor(t) and t.ndim > 1 else t

                tree_map_get_chunk = maybe(partial(tree_map, get_chunk))

                chunk_states = tree_map(get_chunk, states)
                chunk_actions = tree_map_get_chunk(actions)
                chunk_returns = tree_map_get_chunk(returns)

                chunk_len = first_tensor(chunk_states).shape[1]
                loss_weight = chunk_len / seq_len

                # forward agent

                world_model_index = default(world_model_index, self.world_model_index)

                agent_out = self.agent(
                    states = chunk_states,
                    actions = chunk_actions,
                    returns = chunk_returns,
                    memories = memories,
                    return_memories = True,
                    behavior_clone = behavior_clone,
                    return_loss = return_loss,
                    world_model_index = world_model_index
                )

                if return_loss:
                    chunk_out, next_memories = agent_out
                    chunk_total_loss, chunk_breakdown = chunk_out
                    total_loss_accum = total_loss_accum + chunk_total_loss * loss_weight
                    last_loss_breakdown = chunk_breakdown
                else:
                    out, next_memories = agent_out
                    out_embeds.append(out['embeds'])

                # ttt update

                skip_ttt_update = is_last_chunk and not return_memories

                if self.has_ttt and not skip_ttt_update and exists(self._captured_hiddens):
                    self.ttt_trainer.update(
                        hiddens = self._captured_hiddens,
                        create_graph = self.training
                    )
                    self._captured_hiddens = None

                memories = next_memories

                if should_detach:
                    if self.has_ttt:
                        self.ttt_trainer.detach_params()

                    memories = tree_map_detach(memories)

        out = (total_loss_accum, last_loss_breakdown) if return_loss else dict(embeds = cat(out_embeds, dim = 1))
        return (out, memories) if return_memories else out
