# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "ale-py",
#     "einops>=0.8.1",
#     "fire",
#     "gymnasium>=1.0",
#     "imageio[ffmpeg]",
#     "Pillow",
#     "torch>=2.4",
#     "x-mlps-pytorch>=0.7.0"
# ]
# ///
#
# Domain-general x-jepa exploration + world-model planning (demonstrated on Atari Montezuma's Revenge)
#
# - Raw pixels only (read-only RAM is logged only inside evaluation for room / level telemetry)
# - VisionSimba + CoordConv visual encoders from x-mlps-pytorch (zero manual conv/coord/frame-diff hacks)
# - Zero HUD masking, symlog / symexp value scaling, global pairwise-distance episodic bandwidth
# - High-res 64x64 visual distillation + reservoir CoinFlipNetwork firewalled against noisy TVs
#   by x_jepa.LearnableNoveltyReward.learnability_gate()

from __future__ import annotations

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import csv
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fire
import numpy as np
from PIL import Image
from einops import rearrange

import torch
from torch import nn, cat, stack, tensor, zeros, ones
import torch.nn.functional as F
from torch.nn import Module
from torch.optim import Adam

import gymnasium as gym
import ale_py
from ale_py.vector_env import AtariVectorEnv

from x_mlps_pytorch import MLP, VisionSimba
from x_jepa import Agent, LearnableNovelty, LearnableNoveltyReward, rollout_return
from x_jepa.x_jepa import Transformer, calc_returns
from x_jepa.intrinsic import CoinFlipNetwork
from x_jepa.regularizers import VISReg
from x_jepa.utils import exists, default, divisible_by

gym.register_envs(ale_py)

NUM_ACTIONS = 18

# helpers

def coerce_bool(val) -> bool:
    if isinstance(val, str):
        return val.strip().lower() in ('true', '1', 'yes', 'y')
    return bool(val)

def symlog(x):
    return x.sign() * torch.log1p(x.abs())

def symexp(x):
    return x.sign() * torch.expm1(x.abs().clamp(max = 20.))

def np_symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))

def to_tensor(arr: np.ndarray, device: torch.device, dtype = None):
    t = torch.from_numpy(arr)
    return t.to(device = device, dtype = dtype) if exists(dtype) else t.to(device)

def frames_to_tensor(obs_u8: np.ndarray, device: torch.device):
    t = torch.as_tensor(obs_u8, device = device, dtype = torch.float32).div_(255.)
    return rearrange(t, '... s h w c -> ... (s c) h w')

def make_scalars(prev_ext, prev_int, beta, prev_lost):
    return np.stack((np_symlog(prev_ext), prev_int, beta, prev_lost), axis = -1).astype(np.float32)

def make_vision_encoder(
    channels: int,
    dim_out: int,
    frame_size = 64,
    dim = 32,
    depth = 2,
    downsample_factor = 8,
    **kwargs
):
    return VisionSimba(
        dim = dim,
        channels = channels,
        dim_out = dim_out,
        depth = depth,
        image_size = frame_size,
        downsample_factor = downsample_factor,
        coord_conv = True,
        **kwargs
    )

def make_beta_schedule(num_envs: int, beta_max = 3.5):
    if num_envs == 1:
        return np.array([0.5], dtype = np.float32)

    xs = np.linspace(-1., 1., num_envs)
    betas = beta_max / (1. + np.exp(-5. * xs))
    betas[0] = 0.
    betas[-1] = beta_max
    return betas.astype(np.float32)

def compute_returns(rewards: np.ndarray, terminated: np.ndarray, gamma: float):
    returns = np.zeros_like(rewards, dtype = np.float32)
    running = 0.

    for t in reversed(range(len(rewards))):
        running = float(rewards[t]) + gamma * running * (0. if terminated[t] else 1.)
        returns[t] = running

    return returns

def compute_gae(rewards, values, next_value, dones, gamma: float, lam: float):
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype = np.float32)
    gae = np.zeros(N, dtype = np.float32)

    for t in reversed(range(T)):
        next_val = next_value if t == T - 1 else values[t + 1]
        not_done = 1. - dones[t]
        delta = rewards[t] + gamma * next_val * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae

    return advantages

def compute_learnability_gate(
    ln_gate: LearnableNoveltyReward,
    feats: np.ndarray,
    dones: np.ndarray,
    win_len = 32
):
    T, N = dones.shape
    wlen = min(win_len, T)
    stride = max(wlen // 2, 8)

    starts = list(range(0, T - wlen + 1, stride))
    if starts[-1] + wlen < T:
        starts.append(T - wlen)

    seqs = []
    meta = []

    for s0 in starts:
        s1 = s0 + wlen
        valid = dones[s0:s1].sum(axis = 0) == 0.
        if valid.any():
            env_idxs = np.where(valid)[0]
            seqs.append(rearrange(feats[s0 : s1 + 1, env_idxs], 'l n d -> n l d'))
            meta.append((s0, s1, env_idxs))

    gate_sum = np.zeros((T, N), dtype = np.float32)
    gate_cnt = np.zeros((T, N), dtype = np.float32)

    if seqs:
        window_batch = torch.from_numpy(np.concatenate(seqs, axis = 0))
        window_gates = ln_gate.learnability_gate(window_batch).numpy()

        offset = 0
        for s0, s1, env_idxs in meta:
            count = len(env_idxs)
            gate_sum[s0:s1, env_idxs] += window_gates[offset : offset + count][None, :]
            gate_cnt[s0:s1, env_idxs] += 1.
            offset += count

    has_gate = gate_cnt > 0.
    step_gate = np.divide(gate_sum, gate_cnt, out = np.zeros_like(gate_sum), where = has_gate)
    global_mean = float(step_gate[has_gate].mean()) if has_gate.any() else 1.

    env_cnt = has_gate.sum(axis = 0)
    env_fallback = np.full(N, global_mean, dtype = np.float32)
    env_mean = np.divide(step_gate.sum(axis = 0), env_cnt, out = env_fallback, where = env_cnt > 0)

    return np.where(has_gate, step_gate, env_mean[None, :])

def save_checkpoint(path: Path, **payload):
    tmp = Path(f'{path}.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)

# running statistics

class RunningMeanStd:
    def __init__(self, ema_beta = 0.99):
        self.mean = 0.
        self.var = 1.
        self.ema_beta = ema_beta
        self._inited = False

    def update(self, arr: np.ndarray):
        flat = np.asarray(arr, dtype = np.float64).reshape(-1)
        if flat.size == 0:
            return

        batch_mean = float(flat.mean())
        batch_var = float(flat.var())

        if not self._inited:
            self.mean = batch_mean
            self.var = max(batch_var, 1e-6)
            self._inited = True
            return

        beta = self.ema_beta
        delta = batch_mean - self.mean
        self.mean = beta * self.mean + (1. - beta) * batch_mean
        self.var = max(beta * self.var + (1. - beta) * (batch_var + delta * delta), 1e-8)

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-8))

    def state_dict(self):
        return dict(mean = self.mean, var = self.var, inited = self._inited)

    def load_state_dict(self, sd):
        self.mean = float(sd.get('mean', 0.))
        self.var = float(sd.get('var', 1.))
        self._inited = bool(sd.get('inited', False))

class RunningImageNorm:
    def __init__(self, shape = (3, 64, 64), eps = 1e-4):
        self.mean = np.zeros(shape, dtype = np.float64)
        self.var = np.ones(shape, dtype = np.float64)
        self.count = eps

    def update(self, x: np.ndarray):
        if x.shape[0] == 0:
            return

        batch_mean = x.mean(axis = 0, dtype = np.float64)
        batch_var = x.var(axis = 0, dtype = np.float64)
        batch_count = float(x.shape[0])

        delta = batch_mean - self.mean
        total = self.count + batch_count

        self.mean = self.mean + delta * (batch_count / total)
        m2 = self.var * self.count + batch_var * batch_count + (delta ** 2) * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x: torch.Tensor):
        mean = torch.from_numpy(self.mean.astype(np.float32)).to(x.device)
        std = torch.from_numpy(np.sqrt(np.maximum(self.var, 1e-4)).astype(np.float32)).to(x.device).clamp_min(0.05)
        return ((x - mean) / std).clamp(-5., 5.)

    def state_dict(self):
        return dict(mean = self.mean, var = self.var, count = self.count)

    def load_state_dict(self, sd):
        self.mean = sd['mean']
        self.var = sd['var']
        self.count = sd['count']

# networks

class ControllableEncoder(Module):
    def __init__(self, frame_size = 64, dim_ctrl = 32):
        super().__init__()
        self.encoder = make_vision_encoder(channels = 3, dim_out = dim_ctrl, frame_size = frame_size)

    def forward(self, x):
        return F.normalize(self.encoder(x[..., -3:, :, :]), p = 2, dim = -1, eps = 1e-8)

class VisualDistillation(Module):
    def __init__(self, frame_size = 64, dim_out = 64):
        super().__init__()
        self.target = make_vision_encoder(channels = 3, dim_out = dim_out, frame_size = frame_size, depth = 1)
        self.predictor = make_vision_encoder(channels = 3, dim_out = dim_out, frame_size = frame_size, depth = 2)
        self.target.requires_grad_(False).eval()

    def forward(self, x_norm):
        with torch.no_grad():
            target = self.target(x_norm)
        return self.predictor(x_norm), target

    @torch.no_grad()
    def bonus(self, x_norm):
        pred, target = self.forward(x_norm)
        return (pred - target).square().mean(dim = -1)

class RecurrentTwoHeadActorCritic(Module):
    def __init__(
        self,
        frame_size = 64,
        hidden_dim = 256,
        num_actions = NUM_ACTIONS,
        dim_scalar = 4
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        self.encoder = make_vision_encoder(
            channels = 6,
            dim_out = hidden_dim,
            frame_size = frame_size,
            pool_kwargs = dict(final_activation = nn.SiLU())
        )
        self.gru = nn.GRUCell(hidden_dim + num_actions + dim_scalar, hidden_dim)
        self.post_norm = nn.LayerNorm(hidden_dim)

        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.v_ext_head = MLP(hidden_dim, 128, 1, activation = nn.SiLU(), squeeze_out = True)
        self.v_int_head = MLP(hidden_dim, 128, 1, activation = nn.SiLU(), squeeze_out = True)

        nn.init.orthogonal_(self.policy_head.weight, gain = 0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.v_ext_head.layers[-1].weight, gain = 0.01)
        nn.init.zeros_(self.v_ext_head.layers[-1].bias)

    def _heads(self, h):
        h = self.post_norm(h)
        return self.policy_head(h), self.v_ext_head(h), self.v_int_head(h)

    def step(self, x, prev_act, scalars, h):
        vis = self.encoder(x)
        prev_act_oh = F.one_hot(prev_act, self.num_actions).float()
        h_next = self.gru(cat((vis, prev_act_oh, scalars), dim = -1), h)
        return (*self._heads(h_next), h_next)

    def forward_sequence(self, x_seq, prev_act_seq, scalar_seq, done_ep_seq, h0):
        vis_seq = self.encoder(x_seq)
        prev_act_oh = F.one_hot(prev_act_seq, self.num_actions).float()
        gru_in = cat((vis_seq, prev_act_oh, scalar_seq), dim = -1)

        h = h0
        hiddens = []
        for t in range(x_seq.shape[1]):
            h = self.gru(gru_in[:, t], h * (1. - done_ep_seq[:, t : t + 1]))
            hiddens.append(h)

        return self._heads(stack(hiddens, dim = 1))

# episodic memory

class EpisodicMemoryBank:
    def __init__(
        self,
        num_envs: int,
        capacity = 2048,
        dim_ctrl = 32,
        k = 10,
        device = torch.device('cpu'),
        init_global_d2: float | None = None
    ):
        self.capacity = capacity
        self.k = k
        self.device = device
        self.global_d2 = init_global_d2

        self.mem_c = zeros((num_envs, capacity, dim_ctrl), device = device)
        self.mem_len = zeros((num_envs,), device = device, dtype = torch.long)
        self.mem_ptr = zeros((num_envs,), device = device, dtype = torch.long)

    @torch.no_grad()
    def reset_envs(self, env_mask):
        if env_mask.any():
            self.mem_len[env_mask] = 0
            self.mem_ptr[env_mask] = 0

    @torch.no_grad()
    def query_and_insert(self, c_t):
        max_len = int(self.mem_len.max().item())

        if max_len == 0:
            self.mem_c[:, 0] = c_t
            self.mem_ptr.fill_(1 % self.capacity)
            self.mem_len.fill_(1)
            return ones((c_t.shape[0],), device = self.device)

        sim = torch.einsum('n m d, n d -> n m', self.mem_c[:, :max_len], c_t)
        d2 = (2. - 2. * sim).clamp_min(0.)
        valid = torch.arange(max_len, device = self.device).unsqueeze(0) < self.mem_len.unsqueeze(1)

        # track global pairwise distance scale across diverse episodes

        obs_d2 = None
        if max_len >= 24:
            valid_diverse = (valid & (self.mem_len >= 24).unsqueeze(1)).float()
            denom = float(valid_diverse.sum().item())
            if denom > 0.:
                obs_d2 = max(float((d2 * valid_diverse).sum().item()) / denom, 1e-4)

        if not exists(obs_d2) and c_t.shape[0] >= 8:
            obs_d2 = max(float((2. - 2. * (c_t @ c_t.T)).clamp_min(0.).mean().item()), 1e-4)

        if exists(obs_d2):
            self.global_d2 = obs_d2 if not exists(self.global_d2) else (0.95 * self.global_d2 + 0.05 * obs_d2)

        bandwidth = max(0.36 * default(self.global_d2, 1.), 1e-4)
        masked_d2 = torch.where(valid, d2, torch.full_like(d2, 1e6))
        topk_d2 = masked_d2.topk(min(self.k, max_len), dim = -1, largest = False).values

        kern = torch.where(topk_d2 < 1e5, torch.exp(-topk_d2 / bandwidth), torch.zeros_like(topk_d2))
        sum_k = kern.sum(dim = -1)

        r_ep = torch.where(sum_k > 4., torch.zeros_like(sum_k), 0.5 / (sum_k.sqrt() + 0.5))
        r_ep = torch.where(valid.any(dim = -1), r_ep.clamp(0., 1.), ones((c_t.shape[0],), device = self.device))

        insert_mask = r_ep > 0.15
        if insert_mask.any():
            env_idxs = torch.where(insert_mask)[0]
            ptrs = self.mem_ptr[env_idxs]
            self.mem_c[env_idxs, ptrs] = c_t[env_idxs]
            self.mem_ptr[env_idxs] = (ptrs + 1) % self.capacity
            self.mem_len[env_idxs] = (self.mem_len[env_idxs] + 1).clamp(max = self.capacity)

        return r_ep

# replay & self-imitation buffer

@dataclass
class SILEpisode:
    frames_u8: np.ndarray
    actions: np.ndarray
    ext_rewards: np.ndarray
    life_lost: np.ndarray
    terminated: np.ndarray
    returns_ext: np.ndarray
    max_score: float = 0.
    steps_to_max: int = 0

class ReplayBuffer:
    def __init__(self, max_recent_eps = 120, max_sil_eps = 24):
        self.recent: deque[SILEpisode] = deque(maxlen = max_recent_eps)
        self.sil: list[SILEpisode] = []
        self.max_sil_eps = max_sil_eps

    def add_raw(self, frames, actions, rewards, lost, term, gamma: float, max_score: float):
        if len(actions) < 8:
            return

        r_arr = np.asarray(rewards, dtype = np.float32)
        t_arr = np.asarray(term, dtype = bool)
        steps_to_max = int(np.argmax(np.cumsum(r_arr))) + 1 if max_score > 0. else len(r_arr)

        ep = SILEpisode(
            frames_u8 = np.stack(frames, axis = 0),
            actions = np.asarray(actions, dtype = np.int64),
            ext_rewards = r_arr,
            life_lost = np.asarray(lost, dtype = bool),
            terminated = t_arr,
            returns_ext = compute_returns(r_arr, t_arr, gamma),
            max_score = float(max_score),
            steps_to_max = steps_to_max
        )
        self.recent.append(ep)

        if ep.max_score > 0.:
            self.sil.append(ep)
            if len(self.sil) > self.max_sil_eps:
                self.sil.sort(key = lambda e: (e.max_score, -e.steps_to_max), reverse = True)
                self.sil = self.sil[:self.max_sil_eps]

    @staticmethod
    def _stack2(frames_u8, idxs):
        return np.stack((frames_u8[np.maximum(idxs - 1, 0)], frames_u8[idxs]), axis = -4)

    def sample_wm_windows(self, batch_size: int, window_len: int, rng: np.random.Generator):
        pool = list(self.recent)
        has_sil = bool(self.sil)
        h, w = (self.sil[0] if has_sil else pool[0]).frames_u8.shape[1:3]

        s_u8 = np.zeros((batch_size, window_len, 2, h, w, 3), dtype = np.uint8)
        act = np.zeros((batch_size, window_len), dtype = np.int64)
        rew = np.zeros((batch_size, window_len), dtype = np.float32)
        done = np.zeros((batch_size, window_len), dtype = np.float32)
        lens = np.zeros(batch_size, dtype = np.int64)

        for b in range(batch_size):
            use_sil = has_sil and (not pool or rng.random() < 0.45)
            source = self.sil if use_sil else pool
            ep = source[int(rng.integers(0, len(source)))]

            T = len(ep.actions)
            L = min(window_len, T)

            if T > L:
                hits = np.where((ep.ext_rewards > 0.) | ep.life_lost)[0]
                if len(hits) > 0 and rng.random() < 0.40:
                    center = int(hits[rng.integers(0, len(hits))])
                    start = int(np.clip(center - int(rng.integers(1, max(L - 2, 2))), 0, T - L))
                else:
                    start = int(rng.integers(0, T - L + 1))
            else:
                start = 0

            s_u8[b, :L] = self._stack2(ep.frames_u8, np.arange(start, start + L))
            act[b, :L] = ep.actions[start : start + L]
            rew[b, :L] = ep.ext_rewards[start : start + L]
            done[b, :L] = (ep.life_lost[start : start + L] | ep.terminated[start : start + L]).astype(np.float32)
            lens[b] = L

        return s_u8, act, rew, done, lens

    def sample_sil_chunks(
        self,
        batch_chunks: int,
        chunk_len: int,
        rng: np.random.Generator,
        burn_in = 16,
        beta_max = 3.5
    ):
        if not self.sil:
            return None

        scores = np.array([ep.max_score for ep in self.sil], dtype = np.float64)
        weights = np.exp(3. * (scores - scores.max()) / (0.25 * max(float(scores.max()), 1.)))
        probs = weights / weights.sum()

        h, w = self.sil[0].frames_u8.shape[1:3]
        total_len = burn_in + chunk_len

        s_u8 = np.zeros((batch_chunks, total_len, 2, h, w, 3), dtype = np.uint8)
        act = np.zeros((batch_chunks, total_len), dtype = np.int64)
        prev_act = np.zeros((batch_chunks, total_len), dtype = np.int64)
        ret_ext = np.zeros((batch_chunks, total_len), dtype = np.float32)
        scalars = np.zeros((batch_chunks, total_len, 4), dtype = np.float32)
        mask = np.zeros((batch_chunks, total_len), dtype = np.float32)

        for b in range(batch_chunks):
            ep = self.sil[int(rng.choice(len(self.sil), p = probs))]
            T = len(ep.actions)
            L = min(total_len, T)

            rew_ts = np.where(ep.ext_rewards > 0.)[0]
            if len(rew_ts) > 0:
                first_r, last_r = int(rew_ts[0]), int(rew_ts[-1])
                prior_deaths = np.where(ep.life_lost[:first_r])[0]
                life_start = int(prior_deaths[-1]) + 1 if len(prior_deaths) > 0 else 0
                lo = max(life_start, last_r - 180) if rng.random() < 0.55 else life_start
                anchor = int(rng.integers(lo, last_r + 1))
                max_start = max(T - L, 0)
                jitter = int(rng.integers(0, max(chunk_len // 2, 1)))
                start = int(np.clip(anchor - burn_in - jitter, min(life_start, max_start), max_start))
            else:
                start = int(rng.integers(0, max(T - L + 1, 1)))

            idxs = np.arange(start, start + L)
            prev_idxs = np.maximum(idxs - 1, 0)

            s_u8[b, :L] = self._stack2(ep.frames_u8, idxs)
            act[b, :L] = ep.actions[start : start + L]
            prev_act[b, :L] = np.where(idxs > 0, ep.actions[prev_idxs], 0)
            ret_ext[b, :L] = ep.returns_ext[start : start + L]

            prev_r = np.where(idxs > 0, ep.ext_rewards[prev_idxs], 0.)
            prev_lost = np.where(idxs > 0, ep.life_lost[prev_idxs].astype(np.float32), 0.)
            beta = np.full_like(prev_r, float(rng.uniform(0., min(1.4, beta_max))))
            scalars[b, :L] = make_scalars(prev_r, np.zeros_like(prev_r), beta, prev_lost)
            mask[b, min(burn_in, max(L - 4, 0)) : L] = 1.

        return s_u8, act, prev_act, ret_ext, scalars, mask

# exploration & world-model system

class XJepaExplorer:
    _STATE_ATTRS = (
        'policy', 'ctrl_encoder', 'idm_head', 'ln_gate', 'img_norm', 'vis_distill',
        'nov_rms', 'coinflip', 'cf_rms', 'rff_int_rms', 'agent', 'pixel_decoder'
    )

    def __init__(
        self,
        device: torch.device,
        frame_size = 64,
        dim_wm = 96,
        dim_ctrl = 32,
        hidden_dim = 256,
        lr_ppo = 2.5e-4,
        lr_wm = 1e-3,
        seed = 0
    ):
        self.device = device
        self.frame_size = frame_size
        self.dim_wm = dim_wm
        self.dim_ctrl = dim_ctrl
        self.hidden_dim = hidden_dim

        # actor-critic

        self.policy = RecurrentTwoHeadActorCritic(frame_size, hidden_dim, NUM_ACTIONS, dim_scalar = 4).to(device)
        self.ppo_opt = Adam(self.policy.parameters(), lr = lr_ppo, eps = 1e-5)

        # controllable encoder + inverse dynamics

        self.ctrl_encoder = ControllableEncoder(frame_size, dim_ctrl).to(device)
        self.idm_head = MLP(dim_ctrl * 3, 160, 128, NUM_ACTIONS, activation = nn.SiLU()).to(device)
        self.idm_opt = Adam(
            [*self.ctrl_encoder.parameters(), *self.idm_head.parameters()],
            lr = 1e-3,
            weight_decay = 1e-5
        )

        # epiplexity-gated lifelong novelty

        self.ln_dim = 8
        gen = torch.Generator().manual_seed(seed + 137)
        self.ln_proj = torch.linalg.qr(torch.randn(16 * 16 * 3, self.ln_dim, generator = gen))[0].to(device)

        novelty = LearnableNovelty(
            dim_data = self.ln_dim,
            mlp_reservoir_dim = 48,
            mlp_reservoir_layers = 3,
            ridge_penalty = 0.10,
            target_scale = 0.08,
            eta = 10.,
            use_loo = True
        )
        self.ln_gate = LearnableNoveltyReward(novelty, horizon = 1, clamp_min = None)

        self.img_norm = RunningImageNorm(shape = (3, frame_size, frame_size))
        self.vis_distill = VisualDistillation(frame_size = frame_size, dim_out = 64).to(device)
        self.distill_opt = Adam(self.vis_distill.predictor.parameters(), lr = 1e-4)
        self.nov_rms = RunningMeanStd(ema_beta = 0.75)

        self.coinflip = CoinFlipNetwork(net = MLP(dim_ctrl, 128, 128, dim_ctrl), dim = dim_ctrl).to(device)
        self.cf_opt = Adam(self.coinflip.parameters(), lr = 5e-4)
        self.cf_total_seen = 0
        self.cf_rms = RunningMeanStd(ema_beta = 0.985)
        self.rff_int_rms = RunningMeanStd(ema_beta = 0.995)

        # x-jepa world model

        self.agent = Agent(
            state_encoder = make_vision_encoder(channels = 6, dim_out = dim_wm, frame_size = frame_size),
            action_encoder = nn.Embedding(NUM_ACTIONS, dim_wm),
            action_decoder = nn.Linear(16, NUM_ACTIONS),
            model = Transformer(dim = dim_wm, depth = 2, heads = 4, dim_head = dim_wm // 4, causal = True),
            dim_action = NUM_ACTIONS,
            dim_state_latent = dim_wm,
            dim_action_latent = 16,
            continuous_actions = False,
            transition_action_space = 'local',
            state_linear_rnn_depth = 1,
            action_linear_rnn_depth = 1,
            episodic_mem_len = 8,
            transition_horizon = 6,
            state_transition_depth = 2,
            state_transition_heads = 4,
            state_transition_dim_head = 16,
            reg = VISReg(num_slices = 128),
            reg_next_state_weight = 0.1,
            reg_next_encoded_weight = 0.1,
            temporal_straightening_loss_weight = 0.05,
            align_pre_state_action_repr_loss_weight = 0.2,
            value_network_type = 'ensemble',
            num_value_heads = 5,
            discount_factor = (0.95, 0.997),
            value_loss_weight = 1.,
            reward_pred_loss_weight = 2.,
            discount_pred_loss_weight = 2.,
            add_reflexive_actor = True
        ).to(device)

        for ema in self.agent.ema_state_encoder:
            ema.beta = 0.99
            ema.update_after_step = 20

        self.enc_visreg = VISReg(num_slices = 128)
        self.pixel_decoder = MLP(dim_wm, 256, 16 * 16 * 6, activation = nn.SiLU()).to(device)

        enc_ids = {id(p) for p in self.agent.state_encoder.parameters()}
        other_params = [p for p in self.agent.parameters() if id(p) not in enc_ids]
        self.wm_opt = Adam([
            dict(params = list(self.agent.state_encoder.parameters()), lr = lr_wm * 0.25),
            dict(params = other_params + list(self.pixel_decoder.parameters()), lr = lr_wm)
        ], weight_decay = 1e-5)

        self._train_modules = (
            self.policy, self.ctrl_encoder, self.idm_head,
            self.coinflip, self.agent, self.pixel_decoder
        )

    @torch.no_grad()
    def encode_ln_feature(self, x_t):
        pooled = F.avg_pool2d(x_t[:, -3:], 4, 4)
        return rearrange(pooled, 'b c h w -> b (c h w)') @ self.ln_proj

    def eval_mode(self):
        for m in (*self._train_modules, self.vis_distill):
            m.eval()

    def train_mode(self):
        for m in self._train_modules:
            m.train()
        self.vis_distill.predictor.train()
        self.vis_distill.target.eval()

    def state_dict(self) -> dict[str, Any]:
        sd = {k: getattr(self, k).state_dict() for k in self._STATE_ATTRS}
        sd['ln_proj'] = self.ln_proj.cpu()
        sd['cf_total_seen'] = self.cf_total_seen
        return sd

    def load_state_dict(self, sd: dict[str, Any]):
        for k in self._STATE_ATTRS:
            if k in sd:
                getattr(self, k).load_state_dict(sd[k])
        if 'ln_proj' in sd:
            self.ln_proj = sd['ln_proj'].to(self.device)
        self.cf_total_seen = int(sd.get('cf_total_seen', 0))

    def update_idm(self, x_b, act_b, dn_b):
        bi, ti = torch.where(dn_b[:, 1:] < 0.5)
        if bi.shape[0] < 16:
            return None

        num_samples = min(256, bi.shape[0])
        perm = torch.randperm(bi.shape[0], device = self.device)[:num_samples]
        b_s, t_s = bi[perm], ti[perm]

        ct = self.ctrl_encoder(x_b[b_s, t_s])
        cn = self.ctrl_encoder(x_b[b_s, t_s + 1])
        sa = act_b[b_s, t_s]

        idm_logits = self.idm_head(cat((ct, cn, cn - ct), dim = -1))
        step_dist = 1. - (ct * cn).sum(dim = -1)
        noop_mask = (sa == 0).float()

        off_diag = ~torch.eye(num_samples, device = self.device, dtype = torch.bool)
        sim_off = (ct @ ct.T)[off_diag]
        pw_d2 = (2. - 2. * sim_off).mean().detach()

        unif_w = 0.02 + 0.50 * ((0.80 - pw_d2) / 0.80).clamp(0., 1.)
        slow_gate = ((pw_d2 - 0.80) / 0.40).clamp(0., 1.)
        l_unif = torch.logsumexp(2. * sim_off, dim = 0) - math.log(max(int(off_diag.sum().item()), 1))
        l_slow = 1.5 * (step_dist * noop_mask).sum() / noop_mask.sum().clamp_min(1.) + 0.15 * step_dist.mean()

        loss = 2.5 * F.cross_entropy(idm_logits, sa) + slow_gate * l_slow + unif_w * l_unif

        self.idm_opt.zero_grad(set_to_none = True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*self.ctrl_encoder.parameters(), *self.idm_head.parameters()], 2.)
        self.idm_opt.step()

        return float((idm_logits.argmax(dim = -1) == sa).float().mean().item())

    def update_ppo(self, chunks, rng, ppo_epochs, batch_chunks, clip_eps, ent_coef, beta_max, has_sil):
        self.train_mode()
        total_chunks = chunks['obs'].shape[0]
        ppo_sum = ent_sum = idm_sum = 0.
        n_mb = n_idm = 0

        for ep_i in range(ppo_epochs):
            perm = rng.permutation(total_chunks)

            for st in range(0, total_chunks, batch_chunks):
                idx = perm[st : st + batch_chunks]
                if len(idx) < 4:
                    continue

                x_b = frames_to_tensor(chunks['obs'][idx], self.device)
                act_b = to_tensor(chunks['act'][idx], self.device)
                pa_b = to_tensor(chunks['pa'][idx], self.device)
                sc_b = to_tensor(chunks['sc'][idx], self.device)
                dn_b = to_tensor(chunks['dn'][idx], self.device)
                lp_old = to_tensor(chunks['lp'][idx], self.device)
                adv_b = to_tensor(chunks['adv'][idx], self.device)
                re_b = to_tensor(chunks['re'][idx], self.device)
                ri_b = to_tensor(chunks['ri'][idx], self.device)
                h0_b = to_tensor(chunks['h0'][idx], self.device)

                logits, v_e, v_i = self.policy.forward_sequence(x_b, pa_b, sc_b, dn_b, h0_b)
                log_probs = logits.log_softmax(dim = -1)
                act_lp = log_probs.gather(-1, act_b.unsqueeze(-1)).squeeze(-1)
                ratio = (act_lp - lp_old).exp()

                pol_loss = -torch.min(ratio * adv_b, ratio.clamp(1. - clip_eps, 1. + clip_eps) * adv_b).mean()
                val_loss = 0.5 * (F.smooth_l1_loss(v_e, re_b) + F.smooth_l1_loss(v_i, ri_b))

                ent_tok = -(log_probs * log_probs.exp()).sum(dim = -1)
                beta_frac = (sc_b[..., 2] / max(float(beta_max), 1e-4)).clamp(0., 1.)
                ent_weight = ent_coef * ((0.1 + 3.9 * beta_frac) if has_sil else (0.7 + 3.3 * beta_frac))

                loss = pol_loss + val_loss - (ent_weight * ent_tok).mean()

                self.ppo_opt.zero_grad(set_to_none = True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.ppo_opt.step()

                ppo_sum += float(loss.item())
                ent_sum += float(ent_tok.mean().item())
                n_mb += 1

                if ep_i < 2:
                    acc = self.update_idm(x_b, act_b, dn_b)
                    if exists(acc):
                        idm_sum += acc
                        n_idm += 1

        return ppo_sum / max(n_mb, 1), ent_sum / max(n_mb, 1), idm_sum / max(n_idm, 1)

    def update_distillation(self, buf_obs, learn_mask, rng, steps = 12, batch_size = 256):
        lt, le = np.where(learn_mask)
        if len(lt) < 16:
            return

        pick = rng.choice(len(lt), size = min(1024, len(lt)), replace = False)
        sample_rgb = rearrange(buf_obs[lt[pick], le[pick], -1], 'n h w c -> n c h w').astype(np.float32) / 255.
        self.img_norm.update(sample_rgb)

        self.vis_distill.predictor.train()
        for _ in range(steps):
            bp = rng.choice(len(lt), size = min(batch_size, len(lt)), replace = False)
            rgb = to_tensor(buf_obs[lt[bp], le[bp], -1], self.device, dtype = torch.float32).div_(255.)
            rgb = rearrange(rgb, 'n h w c -> n c h w')

            pred, target = self.vis_distill(self.img_norm.normalize(rgb))
            loss = F.mse_loss(pred, target)

            self.distill_opt.zero_grad(set_to_none = True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.vis_distill.predictor.parameters(), 2.)
            self.distill_opt.step()

    def update_coinflip_reservoir(self, new_x, grad_steps = 12, batch_size = 512, capacity = 65_536):
        if new_x.shape[0] == 0:
            return

        self.coinflip.train()
        x = new_x.detach().to(self.device)
        flips = self.coinflip.sample_coin_flips(x.shape[0], device = self.device)

        cur_n = self.coinflip.stored_inputs.shape[0]
        if cur_n < capacity:
            take = min(x.shape[0], capacity - cur_n)
            if cur_n == 0:
                self.coinflip.stored_inputs = x[:take].clone()
                self.coinflip.stored_flips = flips[:take].clone()
            else:
                self.coinflip.stored_inputs = cat((self.coinflip.stored_inputs, x[:take]), dim = 0)
                self.coinflip.stored_flips = cat((self.coinflip.stored_flips, flips[:take]), dim = 0)
            self.cf_total_seen += take
            x = x[take:]
            flips = flips[take:]

        rem = x.shape[0]
        if rem > 0:
            t_idx = torch.arange(
                self.cf_total_seen,
                self.cf_total_seen + rem,
                device = self.device,
                dtype = torch.float32
            ) + 1.
            keep = torch.rand(rem, device = self.device) < (float(capacity) / t_idx)
            if keep.any():
                slots = torch.randint(0, capacity, (int(keep.sum().item()),), device = self.device)
                self.coinflip.stored_inputs[slots] = x[keep]
                self.coinflip.stored_flips[slots] = flips[keep]
            self.cf_total_seen += rem

        num_pairs = self.coinflip.stored_inputs.shape[0]
        bs = min(batch_size, num_pairs)

        for _ in range(grad_steps):
            idx = torch.randint(0, num_pairs, (bs,), device = self.device)
            loss = F.mse_loss(self.coinflip(self.coinflip.stored_inputs[idx]), self.coinflip.stored_flips[idx])

            self.cf_opt.zero_grad(set_to_none = True)
            loss.backward()
            self.cf_opt.step()

        self.coinflip.eval()

    def update_sil(self, buffer: ReplayBuffer, chunk_len: int, rng, sil_steps = 6, beta_max = 3.5):
        if not buffer.sil or sil_steps <= 0:
            return 0.

        self.policy.train()
        loss_sum = 0.
        num_chunks = min(16, max(4, len(buffer.sil) * 2))

        for _ in range(sil_steps):
            batch = buffer.sample_sil_chunks(num_chunks, chunk_len, rng, burn_in = 16, beta_max = beta_max)
            if not exists(batch):
                break

            s_u8, s_act, s_pa, s_ret, s_sc, s_m = batch
            sx = frames_to_tensor(s_u8, self.device)
            sr_sym = symlog(to_tensor(s_ret, self.device))
            sm = to_tensor(s_m, self.device)

            logits, v_e, _ = self.policy.forward_sequence(
                sx,
                to_tensor(s_pa, self.device),
                to_tensor(s_sc, self.device),
                zeros(sx.shape[:2], device = self.device),
                zeros((sx.shape[0], self.hidden_dim), device = self.device)
            )
            act_lp = logits.log_softmax(dim = -1).gather(-1, to_tensor(s_act, self.device).unsqueeze(-1)).squeeze(-1)
            adv_pos = torch.maximum(F.relu(sr_sym - v_e.detach()), 0.35 * F.relu(sr_sym)).clamp(max = 5.)
            loss = (-(act_lp * adv_pos * sm).sum() + 0.25 * (F.relu(sr_sym - v_e) * sm).sum()) / sm.sum().clamp_min(1.)

            self.ppo_opt.zero_grad(set_to_none = True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.ppo_opt.step()
            loss_sum += float(loss.item())

        return loss_sum / max(sil_steps, 1)

    def train_world_model(self, buffer: ReplayBuffer, rng, wm_steps = 4, batch_size = 16, window_len = 24):
        if not buffer.recent and not buffer.sil:
            return 0.

        self.agent.train()
        self.pixel_decoder.train()
        loss_sum = 0.

        for _ in range(wm_steps):
            s_u8, act_np, rew_np, done_np, lens_np = buffer.sample_wm_windows(batch_size, window_len, rng)
            states = frames_to_tensor(s_u8, self.device)
            actions = to_tensor(act_np, self.device)
            dones = to_tensor(done_np, self.device)
            lens = to_tensor(lens_np, self.device)

            shaped_r = symlog(to_tensor(rew_np, self.device)) - 2. * dones
            returns = calc_returns(shaped_r, dones.bool(), zeros(batch_size, device = self.device), 0.99)
            discounts = torch.full((batch_size,), 0.99, device = self.device)

            loss, _ = self.agent(
                states,
                actions,
                lens = lens,
                returns = (discounts, returns),
                rewards = shaped_r,
                dones = dones,
                behavior_clone = True
            )

            sub_x = rearrange(states[:, ::4], 'b t c h w -> (b t) c h w')
            sub_e = self.agent.state_encoder[0](sub_x)
            target = rearrange(F.avg_pool2d(sub_x, 4, 4), 'n c h w -> n (c h w)')

            loss = loss + 3. * self.enc_visreg(sub_e) + 3. * F.smooth_l1_loss(self.pixel_decoder(sub_e), target)

            self.wm_opt.zero_grad(set_to_none = True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*self.agent.parameters(), *self.pixel_decoder.parameters()], 2.)
            self.wm_opt.step()
            self.agent.update()
            loss_sum += float(loss.item())

        return loss_sum / max(wm_steps, 1)

    @torch.no_grad()
    def plan_with_xjepa(
        self,
        obs_batch,
        prior_probs,
        horizon = 6,
        pop_size = 32,
        generations = 2,
        gamma = 0.99
    ):
        self.eval_mode()
        all_actions = torch.arange(NUM_ACTIONS, device = self.device)
        all_a_lat = self.agent.to_action_latent(self.agent.encode_actions(all_actions))
        prior_lp = prior_probs.clamp_min(1e-6).log()

        def fitness_fn(pred_state_latents, pred_rewards, pred_discounts, pred_values, actions):
            val_mean, val_std = self.agent.value_network.mean_and_uncertainty(pred_values)
            score = rollout_return(
                pred_rewards,
                pred_discounts,
                val_mean,
                discount_factor = gamma,
                termination_threshold = 0.5
            )
            surv = pred_discounts.clamp(min = 1e-3)

            first_actions = torch.cdist(actions[:, :, 0], all_a_lat).argmin(dim = -1)
            prior_lp0 = prior_lp.gather(1, first_actions)

            z_delta = pred_state_latents[:, :, -1, :] - pred_state_latents[:, :, 0, :]
            z_disp = z_delta.norm(dim = -1) * surv.prod(dim = -1)
            z_disp_z = (z_disp - z_disp.mean(dim = -1, keepdim = True)) / (z_disp.std(dim = -1, keepdim = True) + 1e-3)

            return (
                score
                + 0.50 * surv.log().sum(dim = -1)
                + 0.45 * prior_lp0
                + 0.15 * z_disp_z.clamp(-2., 2.)
                + 0.10 * val_std.mean(dim = -1).clamp(max = 2.)
            )

        empty_actions = torch.empty(obs_batch.shape[0], 0, NUM_ACTIONS, device = self.device)

        return self.agent.plan(
            states = obs_batch.unsqueeze(1),
            actions = empty_actions,
            fitness_fn = fitness_fn,
            horizon = horizon,
            pop_size = pop_size,
            generations = generations,
            elite_frac = 0.20,
            discrete_cem = True,
            discrete_prior_probs = prior_probs,
            discrete_action_repeat_frac = 0.20,
            discrete_min_prob = 0.02,
            discount_factor = gamma
        )

# stock ALE evaluator

def evaluate_agent(
    explorer: XJepaExplorer,
    max_steps = 3000,
    num_episodes = 5,
    seed = 777,
    use_jepa_plan = True,
    use_tta = False,
    init_global_d2 = None,
    record_video_path = None
):
    explorer.eval_mode()
    rng = np.random.default_rng(seed)

    adapter = None
    if use_tta:
        adapter = explorer.agent.test_time_adapter(
            lora_last_swiglu_ffn = True,
            lora_rank = 4,
            lr_lora = 3e-4,
            buffer_size = 6,
            steps = 1
        )

    eval_betas = (0.05, 0.25, 0.60, 1.50, 3.00)
    best_key = (-1., -1)
    best_frames = []
    all_scores, all_rooms, all_lvls = [], [], []
    rooms_union = set()

    def resize_frame(rgb):
        img = Image.fromarray(rgb).resize((explorer.frame_size, explorer.frame_size), Image.BILINEAR)
        return np.asarray(img, dtype = np.uint8)

    try:
        for ep_idx in range(num_episodes):
            cur_beta = eval_betas[ep_idx % len(eval_betas)]
            if exists(adapter):
                adapter.reset()

            env = gym.make(
                'ALE/MontezumaRevenge-v5',
                frameskip = 4,
                repeat_action_probability = 0.25,
                full_action_space = False
            )
            rgb, info = env.reset(seed = seed + ep_idx)
            f64 = resize_frame(rgb)
            frame_stack = deque([f64, f64], maxlen = 2)

            ram = env.unwrapped.ale.getRAM()
            rooms = {int(ram[3])}
            max_lvl = int(ram[57])
            lives = int(info.get('lives', 1))

            cum_rew = prev_ext = prev_int = prev_lost = 0.
            prev_a = 0
            h = zeros((1, explorer.hidden_dim), device = explorer.device)
            ep_mem = EpisodicMemoryBank(
                1,
                capacity = 2048,
                dim_ctrl = explorer.dim_ctrl,
                k = 10,
                device = explorer.device,
                init_global_d2 = init_global_d2
            )
            ep_frames = [rgb.copy()] if record_video_path else []

            for step in range(max_steps):
                x_t = frames_to_tensor(np.stack(list(frame_stack), axis = 0)[None], explorer.device)

                with torch.no_grad():
                    r_ep = ep_mem.query_and_insert(explorer.ctrl_encoder(x_t))
                    sc_np = make_scalars([prev_ext], [prev_int], [cur_beta], [prev_lost])
                    logits, _, _, h = explorer.policy.step(
                        x_t, tensor([prev_a], device = explorer.device), to_tensor(sc_np, explorer.device), h
                    )
                    probs = (logits / 0.85).softmax(dim = -1)

                p_np = probs[0].cpu().numpy()
                p_np /= p_np.sum()

                if use_jepa_plan and divisible_by(step, 4):
                    with torch.no_grad():
                        z_t = explorer.agent.to_state_latent(explorer.agent.state_encoder[0](x_t))
                        a_lat = explorer.agent.to_action_latent(explorer.agent.encode_actions(probs.argmax(dim = -1)))
                        surv = explorer.agent.get_world_model(0).to_discount_pred((z_t, a_lat)).sigmoid().item()

                    if surv < 0.35:
                        action = int(explorer.plan_with_xjepa(x_t, probs)[0, 0].item())
                    else:
                        action = int(rng.choice(NUM_ACTIONS, p = p_np))
                else:
                    action = int(rng.choice(NUM_ACTIONS, p = p_np))

                next_rgb, rew, term, trunc, next_info = env.step(action)
                frame_stack.append(resize_frame(next_rgb))

                if exists(adapter) and divisible_by(step, 4):
                    next_x = frames_to_tensor(np.stack(list(frame_stack), axis = 0)[None], explorer.device)
                    adapter.observe(
                        step = step,
                        state = x_t,
                        action = tensor([action], device = explorer.device),
                        next_state = next_x
                    )

                if record_video_path:
                    ep_frames.append(next_rgb.copy())

                ram = env.unwrapped.ale.getRAM()
                rooms.add(int(ram[3]))
                max_lvl = max(max_lvl, int(ram[57]))

                next_lives = int(next_info.get('lives', lives))
                prev_lost = 1. if next_lives < lives else 0.
                lives = next_lives
                prev_ext = float(rew)
                prev_int = float(r_ep[0].item())
                prev_a = action
                cum_rew += float(rew)

                if term or trunc:
                    break

            env.close()
            all_scores.append(cum_rew)
            all_rooms.append(len(rooms))
            all_lvls.append(max_lvl)
            rooms_union.update(rooms)

            if (cum_rew, len(rooms)) > best_key:
                best_key = (cum_rew, len(rooms))
                best_frames = ep_frames
    finally:
        if exists(adapter):
            adapter.remove()

    if record_video_path and best_frames:
        import imageio.v2 as imageio
        Path(record_video_path).parent.mkdir(parents = True, exist_ok = True)
        imageio.mimsave(record_video_path, best_frames, fps = 15, codec = 'libx264', quality = 8)

    return dict(
        eval_max_score = float(max(all_scores)) if all_scores else 0.,
        eval_mean_score = float(np.mean(all_scores)) if all_scores else 0.,
        eval_max_rooms = int(max(all_rooms)) if all_rooms else 1,
        eval_rooms_union = sorted(rooms_union),
        eval_max_level = int(max(all_lvls)) if all_lvls else 0,
        beat_level_1 = bool(max(all_lvls) >= 1) if all_lvls else False
    )

# train

def main(
    num_iters = 550,
    num_envs = 64,
    rollout_len = 128,
    chunk_len = 32,
    ppo_epochs = 3,
    batch_chunks = 32,
    gamma_ext = 0.997,
    gamma_int = 0.99,
    gae_lambda = 0.95,
    beta_max = 3.5,
    ent_coef = 0.004,
    lr_ppo = 2.5e-4,
    clip_eps = 0.15,
    max_ep_steps = 4500,
    wm_every = 4,
    wm_steps = 4,
    sil_steps = 6,
    eval_every = 40,
    eval_episodes = 5,
    use_jepa_plan_eval = True,
    use_tta_eval = False,
    eval_only = False,
    run_dir = './runs/montezuma_xjepa_explore',
    init_from: str | None = None,
    resume = False,
    seed = 0,
    cpu = False,
    smoke = False
):
    resume = coerce_bool(resume)
    cpu = coerce_bool(cpu)
    smoke = coerce_bool(smoke)
    use_jepa_plan_eval = coerce_bool(use_jepa_plan_eval)
    use_tta_eval = coerce_bool(use_tta_eval)
    eval_only = coerce_bool(eval_only)

    if smoke:
        num_iters, num_envs, rollout_len, chunk_len = 4, 12, 64, 16
        ppo_epochs, batch_chunks, wm_every, wm_steps, eval_every, eval_episodes = 2, 8, 2, 2, 2, 1
        run_dir = './runs/montezuma_xjepa_explore_smoke'

    assert divisible_by(rollout_len, chunk_len)
    use_mps = not cpu and torch.backends.mps.is_available()
    device = torch.device('mps' if use_mps else 'cpu')
    Path(run_dir).mkdir(parents = True, exist_ok = True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    print(
        f'[x-jepa explore] device={device} | envs={num_envs} | T={rollout_len} | iters={num_iters} | run_dir={run_dir}',
        flush = True
    )

    frame_size = 64
    vec_env = AtariVectorEnv(
        'montezuma_revenge',
        num_envs = num_envs,
        img_height = frame_size,
        img_width = frame_size,
        grayscale = False,
        stack_num = 2,
        frameskip = 4,
        repeat_action_probability = 0.25,
        max_num_frames_per_episode = max_ep_steps * 4,
        noop_max = 0,
        use_fire_reset = False,
        reward_clipping = False,
        episodic_life = False,
        life_loss_info = False
    )

    explorer = XJepaExplorer(device = device, lr_ppo = lr_ppo, seed = seed)
    ep_mem = EpisodicMemoryBank(num_envs, capacity = 2048, dim_ctrl = explorer.dim_ctrl, k = 10, device = device)
    buffer = ReplayBuffer(max_recent_eps = 120, max_sil_eps = 24)
    betas_np = make_beta_schedule(num_envs, beta_max = beta_max)

    ckpt_path = Path(run_dir) / 'latest.pt'
    best_ckpt_path = Path(run_dir) / 'best.pt'
    csv_path = Path(run_dir) / 'metrics.csv'

    start_iter = 1
    total_steps = 0
    best_roll = 0.
    best_eval = 0.
    best_rooms = 1

    load_src = None
    if resume and ckpt_path.exists():
        load_src = ckpt_path
    elif exists(init_from) and Path(init_from).exists():
        load_src = Path(init_from)

    if exists(load_src):
        ckpt = torch.load(load_src, map_location = device, weights_only = False)
        explorer.load_state_dict(ckpt.get('explorer', ckpt.get('system', {})))
        total_steps = int(ckpt.get('total_steps', 0))
        best_roll = float(ckpt.get('best_roll_score', 0.))
        best_eval = float(ckpt.get('best_eval_score', 0.))
        best_rooms = int(ckpt.get('best_eval_rooms', 1))
        if exists(ckpt.get('ep_global_d2')):
            ep_mem.global_d2 = float(ckpt['ep_global_d2'])
        if resume and load_src == ckpt_path:
            start_iter = int(ckpt.get('iter', 0)) + 1
        print(
            f'Loaded {load_src} (steps={total_steps/1e6:.2f}M, best_eval={best_eval:.0f}, best_rooms={best_rooms})',
            flush = True
        )

    if eval_only:
        vid = str(Path(run_dir) / 'best_eval.mp4')
        res = evaluate_agent(
            explorer,
            max_steps = 4000,
            num_episodes = eval_episodes,
            seed = seed + 9000,
            use_jepa_plan = use_jepa_plan_eval,
            use_tta = use_tta_eval,
            init_global_d2 = ep_mem.global_d2,
            record_video_path = vid
        )
        print(f'[EVAL ONLY] {res} | video={vid}', flush = True)
        vec_env.close()
        return

    obs, info = vec_env.reset(seed = seed)
    if explorer.img_norm.count < 1.:
        explorer.img_norm.update(rearrange(obs[:, -1], 'n h w c -> n c h w').astype(np.float32) / 255.)

    lives = np.asarray(info.get('lives', np.ones(num_envs)), dtype = np.int16).copy()
    cum_rew = np.zeros(num_envs, dtype = np.float32)
    prev_ext = np.zeros(num_envs, dtype = np.float32)
    prev_int = np.zeros(num_envs, dtype = np.float32)
    prev_lost = np.zeros(num_envs, dtype = np.float32)
    prev_done_ep = np.zeros(num_envs, dtype = np.float32)
    rff_int = np.zeros(num_envs, dtype = np.float32)
    prev_act = np.zeros(num_envs, dtype = np.int64)
    h = zeros((num_envs, explorer.hidden_dim), device = device)

    ep_frames = [[obs[i, -1].copy()] for i in range(num_envs)]
    ep_acts: list[list[int]] = [[] for _ in range(num_envs)]
    ep_rews: list[list[float]] = [[] for _ in range(num_envs)]
    ep_losts: list[list[bool]] = [[] for _ in range(num_envs)]
    ep_terms: list[list[bool]] = [[] for _ in range(num_envs)]
    recent_scores: deque[float] = deque(maxlen = 100)
    recent_lens: deque[int] = deque(maxlen = 100)

    fieldnames = [
        'iter', 'elapsed_s', 'total_steps', 'sps', 'roll_max_score', 'ep_mean_100', 'best_roll_score',
        'mean_r_ep', 'mean_alpha', 'idm_acc', 'wm_loss', 'ppo_loss', 'sil_loss', 'ent',
        'eval_max_score', 'eval_mean_score', 'eval_max_rooms', 'eval_max_level'
    ]
    write_header = not (resume and csv_path.exists())
    t_global = time.time()

    with open(csv_path, 'a' if not write_header else 'w', newline = '') as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames = fieldnames)
        if write_header:
            writer.writeheader()

        for it in range(start_iter, num_iters + 1):
            t_it = time.time()
            T, N = rollout_len, num_envs

            buf_obs = np.zeros((T, N, 2, frame_size, frame_size, 3), dtype = np.uint8)
            buf_act = np.zeros((T, N), dtype = np.int64)
            buf_prev_act = np.zeros((T, N), dtype = np.int64)
            buf_scalars = np.zeros((T, N, 4), dtype = np.float32)
            buf_h_init = np.zeros((T // chunk_len, N, explorer.hidden_dim), dtype = np.float32)
            buf_ln_feat = np.zeros((T + 1, N, explorer.ln_dim), dtype = np.float32)

            buf_done_in = np.zeros((T, N), dtype = np.float32)
            buf_logp = np.zeros((T, N), dtype = np.float32)
            buf_v_ext = np.zeros((T, N), dtype = np.float32)
            buf_v_int = np.zeros((T, N), dtype = np.float32)
            buf_r_ext = np.zeros((T, N), dtype = np.float32)
            buf_r_int = np.zeros((T, N), dtype = np.float32)
            buf_r_ep = np.zeros((T, N), dtype = np.float32)
            buf_cf_z = np.zeros((T, N), dtype = np.float32)
            buf_nov = np.zeros((T, N), dtype = np.float32)
            buf_done_ep = np.zeros((T, N), dtype = np.float32)
            buf_done_ext = np.zeros((T, N), dtype = np.float32)
            buf_done_int = np.zeros((T, N), dtype = np.float32)

            explorer.eval_mode()
            r_ep_sum = 0.
            roll_max = 0.
            cf_append = []

            for t in range(T):
                buf_obs[t] = obs
                buf_prev_act[t] = prev_act
                buf_done_in[t] = prev_done_ep
                if divisible_by(t, chunk_len):
                    buf_h_init[t // chunk_len] = h.cpu().numpy()

                x_t = frames_to_tensor(obs, device)
                sc_np = make_scalars(prev_ext, prev_int, betas_np, prev_lost)
                buf_scalars[t] = sc_np

                with torch.no_grad():
                    h = h * (1. - to_tensor(prev_done_ep, device).unsqueeze(-1))
                    logits, v_e_sym, v_i, h = explorer.policy.step(
                        x_t,
                        to_tensor(prev_act, device, dtype = torch.long),
                        to_tensor(sc_np, device),
                        h
                    )
                    dist = torch.distributions.Categorical(logits = logits)
                    act_t = dist.sample()
                    logp_t = dist.log_prob(act_t)

                    c_t = explorer.ctrl_encoder(x_t)
                    r_ep = ep_mem.query_and_insert(c_t)
                    ln_f = explorer.encode_ln_feature(x_t)
                    nov_raw = explorer.vis_distill.bonus(explorer.img_norm.normalize(x_t[:, -3:])).clamp(max = 50.)
                    cf_in = c_t * math.sqrt(explorer.dim_ctrl)
                    cf_raw = explorer.coinflip.compute_bonus(cf_in).clamp(max = 5.)
                    if divisible_by(t, 4):
                        cf_append.append(cf_in.cpu())

                act_np = act_t.cpu().numpy().astype(np.int32)
                r_ep_np = r_ep.cpu().numpy()
                cf_np = cf_raw.cpu().numpy()
                nov_np = nov_raw.cpu().numpy()

                explorer.cf_rms.update(cf_np)
                cf_z = (cf_np - explorer.cf_rms.mean) / (explorer.cf_rms.std + 1e-4)
                nov_z_est = (nov_np - explorer.nov_rms.mean) / (explorer.nov_rms.std + 1e-4)
                r_int_est = (
                    r_ep_np * np.clip(1. + 0.75 * nov_z_est + 0.65 * cf_z, 1., 5.)
                    + 0.25 * np.clip(nov_z_est - 0.5, 0., 6.)
                ) / (explorer.rff_int_rms.std + 1e-4)

                buf_r_ep[t] = r_ep_np
                buf_cf_z[t] = cf_z
                buf_nov[t] = nov_np
                buf_ln_feat[t] = ln_f.cpu().numpy()
                r_ep_sum += float(r_ep_np.mean())

                next_obs, rew, term, trunc, next_info = vec_env.step(act_np)
                next_lives = np.asarray(next_info.get('lives', lives), dtype = np.int16)
                done_ep = term | trunc
                lost = (next_lives < lives) | term

                buf_act[t] = act_np
                buf_logp[t] = logp_t.cpu().numpy()
                buf_v_ext[t] = symexp(v_e_sym.clamp(-12., 12.)).cpu().numpy()
                buf_v_int[t] = v_i.cpu().numpy()
                buf_r_ext[t] = np.asarray(rew, dtype = np.float32)
                buf_done_ep[t] = done_ep.astype(np.float32)
                buf_done_ext[t] = term.astype(np.float32)
                buf_done_int[t] = lost.astype(np.float32)

                for i in range(N):
                    r_i = float(rew[i])
                    ep_acts[i].append(int(act_np[i]))
                    ep_rews[i].append(r_i)
                    ep_losts[i].append(bool(lost[i]))
                    ep_terms[i].append(bool(term[i]))
                    ep_frames[i].append(next_obs[i, -1].copy())

                    new_cum = cum_rew[i] + r_i
                    roll_max = max(roll_max, new_cum)
                    best_roll = max(best_roll, new_cum)

                    if r_i > 0. and not done_ep[i]:
                        buffer.add_raw(
                            ep_frames[i], ep_acts[i], ep_rews[i], ep_losts[i], ep_terms[i], gamma_ext, new_cum
                        )

                    if done_ep[i]:
                        recent_scores.append(new_cum)
                        recent_lens.append(len(ep_acts[i]))
                        if new_cum > 0. or i < 8:
                            buffer.add_raw(
                                ep_frames[i], ep_acts[i], ep_rews[i], ep_losts[i], ep_terms[i], gamma_ext, new_cum
                            )
                        ep_frames[i] = [next_obs[i, -1].copy()]
                        ep_acts[i], ep_rews[i], ep_losts[i], ep_terms[i] = [], [], [], []
                        cum_rew[i] = 0.
                    else:
                        cum_rew[i] = new_cum

                if done_ep.any():
                    ep_mem.reset_envs(to_tensor(done_ep, device))

                prev_ext = np.where(done_ep, 0., rew).astype(np.float32)
                prev_int = np.where(done_ep, 0., r_int_est)
                prev_lost = np.where(done_ep, 0., lost.astype(np.float32))
                prev_act = np.where(done_ep, 0, act_np).astype(np.int64)
                prev_done_ep = done_ep.astype(np.float32)
                lives = next_lives
                obs = next_obs

            total_steps += T * N

            # epiplexity noisy-TV firewall + intrinsic reward assembly

            with torch.no_grad():
                buf_ln_feat[T] = explorer.encode_ln_feature(frames_to_tensor(obs, device)).cpu().numpy()

            learn_gate = compute_learnability_gate(explorer.ln_gate, buf_ln_feat, buf_done_ep)
            nov_gated = buf_nov * learn_gate
            learn_mask = learn_gate > 0.5
            if learn_mask.any():
                explorer.nov_rms.update(nov_gated[learn_mask])

            nov_z = (nov_gated - explorer.nov_rms.mean) / (explorer.nov_rms.std + 1e-4)
            alpha_mat = np.clip(1. + 0.75 * nov_z + 0.65 * buf_cf_z, 1., 5.)
            r_int_raw = (buf_r_ep * alpha_mat + 0.25 * np.clip(nov_z - 0.5, 0., 6.)) * learn_gate

            for t in range(T):
                lost_prev = buf_done_int[t - 1] if t > 0 else 0.
                rff_int = gamma_int * rff_int * (1. - lost_prev) + r_int_raw[t]
                explorer.rff_int_rms.update(rff_int)
                buf_r_int[t] = r_int_raw[t] / (explorer.rff_int_rms.std + 1e-4)

            # decoupled two-head GAE

            with torch.no_grad():
                sc_last = make_scalars(prev_ext, prev_int, betas_np, prev_lost)
                _, nv_e_sym, nv_i_t, _ = explorer.policy.step(
                    frames_to_tensor(obs, device),
                    to_tensor(prev_act, device, dtype = torch.long),
                    to_tensor(sc_last, device),
                    h * (1. - to_tensor(prev_done_ep, device).unsqueeze(-1))
                )
                nv_ext = symexp(nv_e_sym.clamp(-12., 12.)).cpu().numpy()
                nv_int = nv_i_t.cpu().numpy()

            adv_ext = compute_gae(buf_r_ext, buf_v_ext, nv_ext, buf_done_ext, gamma_ext, gae_lambda)
            adv_int = compute_gae(buf_r_int, buf_v_int, nv_int, buf_done_int, gamma_int, gae_lambda)
            adv_int_n = (adv_int - adv_int.mean()) / (adv_int.std() + 1e-6)

            if float(np.abs(buf_r_ext).max()) > 0. and float(adv_ext.std()) > 1e-3:
                adv_ext_n = (adv_ext - adv_ext.mean()) / (float(adv_ext.std()) + 1e-6)
                adv_tot = (2.5 * adv_ext_n + betas_np[None, :] * adv_int_n) / (2.5 + betas_np[None, :])
            else:
                adv_tot = adv_int_n
            adv_tot = (adv_tot - adv_tot.mean()) / (adv_tot.std() + 1e-6)

            def to_chunks(a):
                return rearrange(a, '(k l) n ... -> (k n) l ...', l = chunk_len)

            chunks = dict(
                obs = to_chunks(buf_obs),
                act = to_chunks(buf_act),
                pa = to_chunks(buf_prev_act),
                sc = to_chunks(buf_scalars),
                dn = to_chunks(buf_done_in),
                lp = to_chunks(buf_logp),
                adv = to_chunks(adv_tot),
                re = to_chunks(np_symlog(adv_ext + buf_v_ext)),
                ri = to_chunks(adv_int + buf_v_int),
                h0 = rearrange(buf_h_init, 'k n d -> (k n) d')
            )

            # updates

            ppo_loss, ent_avg, idm_avg = explorer.update_ppo(
                chunks, rng, ppo_epochs, batch_chunks, clip_eps, ent_coef, beta_max, bool(buffer.sil)
            )
            explorer.update_distillation(buf_obs, learn_mask, rng)
            if cf_append:
                explorer.update_coinflip_reservoir(cat(cf_append, dim = 0))
            sil_loss = explorer.update_sil(buffer, chunk_len, rng, sil_steps = sil_steps, beta_max = beta_max)
            wm_loss = explorer.train_world_model(buffer, rng, wm_steps = wm_steps) if divisible_by(it, wm_every) else 0.

            # periodic stock ALE eval & checkpointing

            def save_ckpt(path):
                save_checkpoint(
                    path,
                    explorer = explorer.state_dict(),
                    iter = it,
                    total_steps = total_steps,
                    best_roll_score = best_roll,
                    best_eval_score = best_eval,
                    best_eval_rooms = best_rooms,
                    ep_global_d2 = ep_mem.global_d2
                )

            eval_m = dict(
                eval_max_score = -1.,
                eval_mean_score = -1.,
                eval_max_rooms = -1,
                eval_max_level = -1,
                beat_level_1 = False
            )

            if divisible_by(it, eval_every) or it == num_iters:
                vid = str(Path(run_dir) / f'eval_iter_{it:04d}.mp4') if not smoke else None
                eval_m = evaluate_agent(
                    explorer,
                    max_steps = 3000 if not smoke else 120,
                    num_episodes = eval_episodes,
                    seed = seed + 9000 + it,
                    use_jepa_plan = use_jepa_plan_eval,
                    use_tta = use_tta_eval,
                    init_global_d2 = ep_mem.global_d2,
                    record_video_path = vid
                )
                if (eval_m['eval_max_score'], eval_m['eval_max_rooms']) >= (best_eval, best_rooms):
                    best_eval = max(best_eval, eval_m['eval_max_score'])
                    best_rooms = max(best_rooms, eval_m['eval_max_rooms'])
                    save_ckpt(best_ckpt_path)

            if divisible_by(it, 5) or it == num_iters or eval_m['eval_max_score'] >= 0:
                save_ckpt(ckpt_path)

            dt = time.time() - t_it
            elapsed = time.time() - t_global
            sps = (T * N) / max(dt, 1e-4)
            ep_mean = float(np.mean(recent_scores)) if recent_scores else 0.
            ep_len = float(np.mean(recent_lens)) if recent_lens else 0.

            writer.writerow(dict(
                iter = it,
                elapsed_s = round(elapsed, 1),
                total_steps = total_steps,
                sps = round(sps, 1),
                roll_max_score = roll_max,
                ep_mean_100 = round(ep_mean, 1),
                best_roll_score = best_roll,
                mean_r_ep = round(r_ep_sum / T, 3),
                mean_alpha = round(float(alpha_mat.mean()), 3),
                idm_acc = round(idm_avg, 3),
                wm_loss = round(wm_loss, 3),
                ppo_loss = round(ppo_loss, 4),
                sil_loss = round(sil_loss, 4),
                ent = round(ent_avg, 3),
                eval_max_score = eval_m['eval_max_score'],
                eval_mean_score = round(eval_m['eval_mean_score'], 1),
                eval_max_rooms = eval_m['eval_max_rooms'],
                eval_max_level = eval_m['eval_max_level']
            ))
            csv_f.flush()

            eval_s = ''
            if eval_m['eval_max_score'] >= 0:
                eval_s = (
                    f" | EVAL max={eval_m['eval_max_score']:.0f} mean={eval_m['eval_mean_score']:.0f}"
                    f" rooms={eval_m['eval_max_rooms']} ({eval_m.get('eval_rooms_union', [])})"
                    f" lvl={eval_m['eval_max_level']}"
                )

            if it <= 5 or divisible_by(it, 5) or eval_m['eval_max_score'] >= 0 or roll_max > 0.:
                print(
                    f'it {it:4d} {dt:4.1f}s ({sps:5.0f} sps) | steps {total_steps/1e6:5.2f}M'
                    f' | score max={roll_max:5.0f} avg100={ep_mean:5.1f} best={best_roll:5.0f}'
                    f' len={ep_len:4.0f} (sil={len(buffer.sil):2d})'
                    f' | r_ep={r_ep_sum/T:.2f} alp={float(alpha_mat.mean()):.2f} gate={learn_gate.mean():.2f}'
                    f' | idm={idm_avg*100:4.1f}% wm={wm_loss:.2f} ent={ent_avg:.2f}{eval_s}',
                    flush = True
                )

            if eval_m.get('beat_level_1', False):
                print(f'>>> LEVEL 1 BEATEN AT ITER {it} ({total_steps/1e6:.2f}M steps) <<<', flush = True)
                break

    vec_env.close()
    print(
        f'Done | steps={total_steps/1e6:.2f}M | best_roll={best_roll:.0f}'
        f' | best_eval={best_eval:.0f} | best_rooms={best_rooms}',
        flush = True
    )


if __name__ == '__main__':
    fire.Fire(main)
