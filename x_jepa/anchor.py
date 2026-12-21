# accretive world-model anchoring
#
# pins mastered (low-surprise) regions across both x-jepa representation stages:
#   1. non-contextual perception embeddings: e_t = state_encoder(s_t)
#   2. contextual world-model latents:       z_t = to_state_latent(world_model(minGRU(e, a)))
# eliminates O(d) rotational gauge drift so USF task vectors, value/reward heads,
# decoders, and downstream RL policies stay valid across continual world-model updates
# while keeping newly explored regions plastic.

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, cat, is_tensor
from torch.nn import Module
from torch.utils._pytree import tree_flatten, tree_map

from einops import rearrange, reduce
from torch_einops_utils import (
    pad_right_at_dim_to,
    temp_eval,
    tree_map_tensor,
    tree_map_tensor_to_device
)

from x_jepa.utils import default, divisible_by, exists

# tree helpers (vector, image, and multimodal state inputs)

def first_tensor(t) -> Tensor:
    return tree_flatten(t)[0][0]

def index_batch(tree, idx: Tensor):
    return tree_map_tensor(lambda t: t[idx], tree)

def slice_batch(tree, start: int, stop: int):
    return tree_map_tensor(lambda t: t[start:stop], tree)

def slice_seq(tree, length: int):
    return tree_map_tensor(lambda t: t[:, :length], tree)

def cat_batch(a, b):
    return tree_map(lambda x, y: cat((x, y), dim = 0) if is_tensor(x) else x, a, b)

def cpu_clone(tree):
    return tree_map_tensor(lambda t: t.detach().cpu().clone(), tree)

# geometry & selection helpers

@torch.no_grad()
def effective_rank(z: Tensor) -> float:
    x = rearrange(z.detach(), '... d -> (...) d').cpu().double()
    x = x - x.mean(dim = 0, keepdim = True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * p.log()).sum()))

@torch.no_grad()
def farthest_point_indices(
    latents: Tensor,
    k: int,
    existing: Tensor | None = None
) -> Tensor:
    # greedy farthest-point spread in standardized latent space
    # locks all d orthogonal axes initially, and targets newly explored frontier states on accretion

    n = latents.shape[0]
    if k >= n:
        return torch.arange(n)

    pts = reduce(latents.float(), 'n t d -> n d', 'mean')
    scale = pts.std(dim = 0, unbiased = False).clamp_min(1e-4)
    pts = pts / scale

    if exists(existing) and existing.shape[0] > 0:
        ref = reduce(existing.float(), 'n t d -> n d', 'mean') / scale
        min_dist = torch.cdist(pts, ref).min(dim = 1).values
        chosen = []
    else:
        medoid = int((pts - pts.mean(dim = 0)).norm(dim = -1).argmin())
        chosen = [medoid]
        min_dist = (pts - pts[medoid]).norm(dim = -1)
        min_dist[medoid] = -1.

    while len(chosen) < k:
        nxt = int(min_dist.argmax())
        chosen.append(nxt)
        min_dist = torch.minimum(min_dist, (pts - pts[nxt]).norm(dim = -1))
        min_dist[nxt] = -1.

    return torch.tensor(chosen, dtype = torch.long)

# EMA sync & dual-stage representation extraction

@torch.no_grad()
def sync_agent_ema_(agent, world_model_index = 0):
    # hard-sync EMA modules to online parameters (tau = 1) before snapshotting anchors

    for ema_enc in agent.ema_state_encoder:
        ema_enc.copy_params_from_model_to_ema()

    world_model = agent.get_world_model(world_model_index)
    world_model.ema_model.copy_params_from_model_to_ema()
    world_model.ema_state_transition.copy_params_from_model_to_ema()
    world_model.ema_state_transition_for_planning.copy_params_from_model_to_ema()
    world_model.ema_to_q_pred.copy_params_from_model_to_ema()

def encode_states_only(agent, states, use_ema = False) -> Tensor:
    state_enc = agent.ema_state_encoder if use_ema else agent.state_encoder
    state_tokens, _, _ = agent.encode_states(state_enc, states)

    if agent.use_perception_film:
        state_tokens = agent.perception_film(state_tokens)

    return state_tokens

def encode_wm_pair(
    agent,
    states,
    actions: Tensor | None = None,
    *,
    world_model_index = 0,
    use_ema = False
) -> tuple[Tensor, Tensor]:
    # single pass extracting both x-jepa representation stages:
    #   state_tokens:  (b, n, dim)              non-contextual perception embeddings
    #   state_latents: (b, n, dim_state_latent) contextual world-model latents

    world_model = agent.get_world_model(world_model_index)
    backbone = world_model.ema_model if use_ema else world_model.model

    state_tokens = encode_states_only(agent, states, use_ema = use_ema)
    rnn_state = agent.state_linear_rnn(state_tokens)

    batch, seq_len = state_tokens.shape[:2]
    prepend_memories = agent.episodic_mems(batch) if agent.has_episodic_mem else None

    if exists(actions) and actions.shape[1] > 0:
        padded_actions = pad_right_at_dim_to(actions, seq_len, dim = 1)
        action_tokens = agent.encode_actions(padded_actions)
        rnn_action = agent.action_linear_rnn(action_tokens)

        tokens = rearrange([rnn_state, rnn_action], 'sa b n d -> b (n sa) d')
        embeds = backbone(tokens, prepend_memories = prepend_memories)
        state_embeds, _ = rearrange(embeds, 'b (n sa) d -> sa b n d', sa = 2)
    else:
        state_embeds = backbone(rnn_state, prepend_memories = prepend_memories)

    state_latents = agent.to_state_latent(state_embeds)
    return state_tokens, state_latents

# accretive anchor bank

class WorldModelAnchor(Module):
    def __init__(
        self,
        *,
        anchor_weight = 1.,
        encoded_weight = 1.,
        latent_weight = 1.,
        batch_size = 16,
        max_anchors = 256,
        mastered_frac = 0.5,
        selection = 'diverse', # 'diverse' | 'random'
        anchor_seq_len: int | None = None,
        normalize_by_var = True,
        anchor_every = 4,
        world_model_index = 0
    ):
        super().__init__()
        assert selection in ('diverse', 'random'), f'unknown anchor selection: {selection}'
        assert anchor_every >= 1, 'anchor_every must be >= 1'

        self.anchor_weight = anchor_weight
        self.encoded_weight = encoded_weight
        self.latent_weight = latent_weight
        self.batch_size = batch_size
        self.max_anchors = max_anchors
        self.mastered_frac = mastered_frac
        self.selection = selection
        self.anchor_seq_len = anchor_seq_len
        self.normalize_by_var = normalize_by_var
        self.anchor_every = anchor_every
        self.world_model_index = world_model_index

        self.clear()
        self._scoring = False

    def clear(self):
        self._states = None
        self._actions: Tensor | None = None
        self._encoded: Tensor | None = None
        self._latents: Tensor | None = None
        self._encoded_var = 1.
        self._latent_var = 1.
        self._step_counter = 0

    @property
    def num_anchors(self) -> int:
        return 0 if not exists(self._states) else first_tensor(self._states).shape[0]

    @property
    def num_anchor_points(self) -> int:
        if not exists(self._states):
            return 0

        t = first_tensor(self._states)
        return t.shape[0] * t.shape[1]

    @property
    def anchor_rank(self) -> float:
        return 0. if not exists(self._latents) else effective_rank(self._latents)

    @torch.no_grad()
    def _score_surprise(
        self,
        agent,
        states,
        actions: Tensor | None,
        chunk_size = 64
    ) -> Tensor:
        # per-snippet planning transition + next-encoded-state error (lower = more mastered)
        # uses state_transition_for_planning to avoid SigReg k=0 distortion on state_transition

        first = first_tensor(states)
        n, seq_len = first.shape[:2]

        if not exists(actions) or seq_len < 2:
            return torch.zeros(n)

        device = agent.device
        errors = []

        self._scoring = True
        try:
            with temp_eval(agent):
                for i in range(0, n, chunk_size):
                    s = tree_map_tensor_to_device(slice_batch(states, i, i + chunk_size), device)
                    a = actions[i:i + chunk_size].to(device)

                    _, _, out = agent(
                        s, a,
                        world_model_index = self.world_model_index,
                        behavior_clone = False,
                        return_outputs = True
                    )

                    enc_err = reduce(out['next_encoded_state_loss'], 'b ... -> b', 'mean')
                    lat_err = reduce(out['plan_state_transition_loss'], 'b ... -> b', 'mean')
                    errors.append((enc_err + lat_err).cpu())
        finally:
            self._scoring = False

        return cat(errors, dim = 0)

    @torch.no_grad()
    def update_anchors(
        self,
        agent,
        cand_states,
        cand_actions: Tensor | None = None,
        *,
        num = 64,
        reset = False,
        sync_ema = False,
        chunk_size = 64
    ) -> int:
        # snapshot and reset or accrete mastered (states, [actions], ema_encoded, ema_latents)
        # accepts (n, l, ...), vector (n, d) [auto-expanded to l = 1], or multimodal state trees

        cand_states = tree_map_tensor(lambda t: rearrange(t, 'n d -> n 1 d') if t.ndim == 2 else t, cand_states)

        if exists(cand_actions) and cand_actions.ndim == 1:
            cand_actions = rearrange(cand_actions, 'n -> n 1')

        first = first_tensor(cand_states)
        n_total, seq_len = first.shape[:2]

        if n_total == 0:
            return 0

        cap = num if reset else min(num, self.max_anchors - self.num_anchors)
        if cap <= 0:
            return 0

        if sync_ema:
            sync_agent_ema_(agent, world_model_index = self.world_model_index)

        # filter to mastered (lowest-surprise) subset

        if exists(cand_actions) and seq_len >= 2 and 0. < self.mastered_frac < 1.:
            surprise = self._score_surprise(agent, cand_states, cand_actions, chunk_size = chunk_size)
            keep_n = min(n_total, max(cap, math.ceil(n_total * self.mastered_frac)))
            mastered_idx = surprise.topk(keep_n, largest = False).indices

            pool_s = index_batch(cand_states, mastered_idx)
            pool_a = cand_actions[mastered_idx]
        else:
            pool_s, pool_a = cand_states, cand_actions

        # align snippet length (explicit anchor_seq_len or existing bank length on accretion)

        target_len = self.anchor_seq_len
        if not reset and exists(self._states) and not exists(target_len):
            target_len = first_tensor(self._states).shape[1]

        if exists(target_len):
            pool_len = first_tensor(pool_s).shape[1]
            length = min(target_len, pool_len)
            pool_s = slice_seq(pool_s, length)
            pool_a = pool_a[:, :length - 1] if (exists(pool_a) and length > 1) else None

        # encode mastered pool once with EMA modules

        device = agent.device
        pool_n = first_tensor(pool_s).shape[0]
        e_chunks, z_chunks = [], []

        with temp_eval(agent):
            for i in range(0, pool_n, chunk_size):
                sb = tree_map_tensor_to_device(slice_batch(pool_s, i, i + chunk_size), device)
                ab = pool_a[i:i + chunk_size].to(device) if exists(pool_a) else None

                eb, zb = encode_wm_pair(agent, sb, ab, world_model_index = self.world_model_index, use_ema = True)
                e_chunks.append(eb.cpu())
                z_chunks.append(zb.cpu())

        pool_e = cat(e_chunks, dim = 0)
        pool_z = cat(z_chunks, dim = 0)

        # select diverse (or random) anchors

        k = min(cap, pool_n)
        existing_z = None if reset else self._latents

        if self.selection == 'random':
            sel = torch.randperm(pool_n)[:k]
        else:
            sel = farthest_point_indices(pool_z, k, existing = existing_z)

        new_s = cpu_clone(index_batch(pool_s, sel))
        new_a = pool_a[sel].detach().cpu().clone() if exists(pool_a) else None
        new_e = pool_e[sel].detach().cpu().clone()
        new_z = pool_z[sel].detach().cpu().clone()

        if reset or not exists(self._states):
            self._states = new_s
            self._actions = new_a
            self._encoded = new_e
            self._latents = new_z
            self._encoded_var = float(new_e.var().clamp_min(1e-2))
            self._latent_var = float(new_z.var().clamp_min(1e-2))
        else:
            assert exists(self._actions) == exists(new_a), 'cannot mix action-conditioned and action-free anchors without reset = True'
            assert first_tensor(self._states).shape[1] == first_tensor(new_s).shape[1], 'accreted anchor seq_len must match existing anchors'

            self._states = cat_batch(self._states, new_s)
            if exists(self._actions):
                self._actions = cat((self._actions, new_a), dim = 0)
            self._encoded = cat((self._encoded, new_e), dim = 0)
            self._latents = cat((self._latents, new_z), dim = 0)

        return k

    def _normalized_mse(self, pred: Tensor, target: Tensor, var: float) -> Tensor:
        loss = F.mse_loss(pred, target)
        return loss / var if self.normalize_by_var else loss

    def loss(self, agent, *, step: int | None = None) -> Tensor:
        # need at least d anchor points to fix an O(d) orthogonal frame

        if self._scoring or self.anchor_weight <= 0. or self.num_anchor_points < agent.dim_state_latent:
            return agent.zero

        cur_step = default(step, self._step_counter)
        if agent.training:
            self._step_counter += 1

        if self.anchor_every > 1 and not divisible_by(cur_step, self.anchor_every):
            return agent.zero

        w_e, w_z = self.encoded_weight, self.latent_weight
        w_sum = w_e + w_z
        if w_sum <= 0.:
            return agent.zero

        # lazy regularization scaling preserves expected anchor gradient across anchor_every

        scale = self.anchor_weight * float(self.anchor_every)

        device = agent.device
        k = min(self.batch_size, self.num_anchors)
        idx = torch.randperm(self.num_anchors)[:k]

        s_b = tree_map_tensor_to_device(index_batch(self._states, idx), device)
        a_b = self._actions[idx].to(device) if exists(self._actions) else None
        e_tgt = self._encoded[idx].to(device)
        z_tgt = self._latents[idx].to(device)

        # fast path: skip minGRU + transformer when pinning perception encoder only

        if w_z <= 0.:
            e_on = encode_states_only(agent, s_b)
            return scale * self._normalized_mse(e_on, e_tgt, self._encoded_var)

        e_on, z_on = encode_wm_pair(agent, s_b, a_b, world_model_index = self.world_model_index)

        total = agent.zero
        if w_e > 0.:
            total = total + (w_e / w_sum) * self._normalized_mse(e_on, e_tgt, self._encoded_var)

        if w_z > 0.:
            total = total + (w_z / w_sum) * self._normalized_mse(z_on, z_tgt, self._latent_var)

        return scale * total

    forward = loss
