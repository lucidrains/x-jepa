# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "einops>=0.8.0",
#     "einx>=0.3.0",
#     "fire",
#     "gymnasium",
#     "memmap-replay-buffer",
#     "pillow",
#     "torch>=2.4",
# ]
# ///
#
# Accretive world-model anchoring during x-jepa training, adapted from
# x-ppo/train_population_jepa_misl.py to x-jepa's two-stage representation stack:
#   1. non-contextual perception embeddings: e_t = state_encoder(s_t)
#   2. contextual world-model latents:       z_t = to_state_latent(world_model(minGRU(e, a)))
#
# Validates stability, rotational O(d) drift, frozen downstream readout survival,
# new-region plasticity, and online control across three benchmarks:
#   - continual_maze : expanding-region CirculationMaze (JEPA + SigReg + USF + StateDecoder + Goal Cache)
#   - online_ppo_wm  : online continual WM updates + concurrent detached PPO actor (ContinuousCartPole)
#   - cartpole_cem   : standard train_cartpole.py pure CEM world-model planning loop
#
# Usage:
#   python train_anchored_wm.py --benchmark all
#   python train_anchored_wm.py --benchmark continual_maze --seeds 0,1,2
#   python train_anchored_wm.py --benchmark online_ppo_wm --seeds 0,1,2,3,4
#   python train_anchored_wm.py --benchmark cartpole_cem --seeds 0,1,2

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import fire
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, cat, stack
from torch.nn import Module
from torch.optim import Adam

from accelerate import Accelerator
import einx
from einops import rearrange, reduce
from torch_einops_utils import pad_right_at_dim_to, temp_eval, tree_map_tensor_to_device
from x_mlps_pytorch import MLP

from x_jepa import Agent, StateDecoder, WorldModelAnchor, encode_wm_pair, rollout_return, sync_agent_ema_
from x_jepa.rl import ppo_loss
from x_jepa.utils import default, divisible_by, exists, store_experience_in_replay_buffer
from x_jepa.x_jepa import Transformer, calc_returns

from env_cartpole import BatchedEnv
from train_lunar_usf import BatchedLunarEnv, make_usf_fitness as make_lunar_usf_fitness
from train_toy_crl_usf import (
    TEST_REWARD_TASKS,
    CirculationMaze,
    centered_rewards,
    collect_exploratory_trajectories,
    eval_usf_q_corr,
    gaussian_bump,
    infer_task,
    pearson_corr,
    rollout_usf,
)

# helpers

def seed_everything(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

def parse_seeds(seeds) -> list[int]:
    if isinstance(seeds, int):
        return [seeds]
    if isinstance(seeds, (list, tuple)):
        return [int(s) for s in seeds]
    return [int(s.strip()) for s in str(seeds).split(',') if s.strip()]

# geometric drift & Procrustes diagnostics

@torch.no_grad()
def compute_drift_metrics(ref: Tensor, cur: Tensor) -> dict[str, float]:
    """
    Decomposes representation drift between ref (N, d) and cur (N, d) into:
      - raw_drift:        ||cur - ref||_F / ||ref||_F
      - procrustes_drift: min_{Q in O(d)} ||cur @ Q - ref||_F / ||ref||_F
      - rot_frac:         fraction of squared drift explained by pure O(d) rotation
      - rot_dev:          ||Q* - I||_F / sqrt(2d)  (0 = aligned, 1 = 90 deg avg)
      - cos_sim:          mean sample-wise cosine similarity
    """
    x0 = ref.detach().reshape(-1, ref.shape[-1]).cpu().double()
    xt = cur.detach().reshape(-1, cur.shape[-1]).cpu().double()
    d = x0.shape[-1]

    ref_norm = x0.norm().clamp_min(1e-8)
    raw_sq = (xt - x0).square().sum()
    raw_drift = float(raw_sq.sqrt() / ref_norm)

    # orthogonal Procrustes: Q* = argmin_{Q in O(d)} ||xt @ Q - x0||_F
    u, _, vh = torch.linalg.svd(xt.T @ x0, full_matrices = True)
    q = u @ vh
    proc_sq = (xt @ q - x0).square().sum()
    proc_drift = float(proc_sq.sqrt() / ref_norm)

    rot_frac = float((1.0 - proc_sq / raw_sq.clamp_min(1e-12)).clamp(0.0, 1.0)) if raw_sq > 1e-10 else 0.0
    rot_dev = float((q - torch.eye(d, dtype = torch.float64)).norm() / math.sqrt(2.0 * d))
    cos_sim = float(F.cosine_similarity(xt, x0, dim = -1).mean())

    return dict(
        raw_drift = raw_drift,
        procrustes_drift = proc_drift,
        rot_frac = rot_frac,
        rot_dev = rot_dev,
        cos_sim = cos_sim,
    )

@torch.no_grad()
def effective_rank(z: Tensor) -> float:
    """Roy-Vetterli effective rank exp(H(sigma_norm)) of centered representations."""
    x = z.detach().reshape(-1, z.shape[-1]).cpu().double()
    x = x - x.mean(dim = 0, keepdim = True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * p.log()).sum()))

# =============================================================================
# Benchmark 1: Continual Expanding-Region CirculationMaze (JEPA + SigReg + USF)
# =============================================================================

MAZE_TASKS = {
    'region_a_left':  lambda xy: 2.5 * gaussian_bump(xy, (0.18, 0.80), 0.16) - 1.5 * gaussian_bump(xy, (0.18, 0.20), 0.16),
    'region_b_right': lambda xy: 2.5 * gaussian_bump(xy, (0.82, 0.25), 0.16) - 1.5 * gaussian_bump(xy, (0.82, 0.80), 0.16),
}

def collect_region_episodes(
    env: CirculationMaze,
    region: str,
    num_episodes: int,
    ep_len: int = 48,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """
    Collect trajectories with identical CirculationMaze physics across expanding regions:
      - 'A' (left room)       : starts in left room, mostly stays x < 0.50
      - 'B' (top + right)     : starts top-left / top corridor / right room, covers x > 0.55
      - 'C' (bottom + full)   : starts anywhere, emphasizes bottom corridor & full loops
    """
    rng = np.random.default_rng(seed)
    states_list, actions_list = [], []
    attempts = 0

    while len(states_list) < num_episodes and attempts < num_episodes * 20:
        attempts += 1
        if region == 'A':
            sx = float(rng.uniform(0.06, 0.36))
            sy = float(rng.uniform(0.14, 0.86))
        elif region == 'B':
            if rng.random() < 0.45:
                sx, sy = float(rng.uniform(0.24, 0.56)), float(rng.uniform(0.78, 0.94))
            else:
                sx, sy = float(rng.uniform(0.62, 0.94)), float(rng.uniform(0.14, 0.90))
        else:
            if rng.random() < 0.45:
                sx, sy = float(rng.uniform(0.42, 0.82)), float(rng.uniform(0.06, 0.22))
            else:
                sx, sy = env.sample_valid_pos()

        if env.in_wall(sx, sy, pad = env.margin):
            continue

        obs = env.reset(start = (sx, sy))
        s_ep = np.zeros((ep_len + 1, 4), dtype = np.float32)
        a_ep = np.zeros((ep_len, 2), dtype = np.float32)
        s_ep[0] = obs

        hold, act = 0, np.zeros(2, dtype = np.float32)
        for t in range(ep_len):
            if hold <= 0:
                hold = int(rng.integers(4, 10))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                mag = float(rng.uniform(0.65, 1.0))
                act = np.array([mag * math.cos(ang), mag * math.sin(ang)], dtype = np.float32)
                if region == 'A' and obs[0] > 0.34:
                    act[0] = -abs(act[0])
            step_act = np.clip(act + rng.normal(0.0, 0.12, size = 2).astype(np.float32), -1.0, 1.0)
            obs = env.step(step_act)
            a_ep[t], s_ep[t + 1] = step_act, obs
            hold -= 1

        xs = s_ep[:, 0]
        if region == 'A' and xs.max() > 0.52:
            continue
        if region == 'B' and xs.max() < 0.62:
            continue

        states_list.append(s_ep)
        actions_list.append(a_ep)

    return torch.from_numpy(np.stack(states_list)), torch.from_numpy(np.stack(actions_list))

def sample_snippets(states: Tensor, actions: Tensor, num: int, seq_len: int) -> tuple[Tensor, Tensor]:
    n, t = actions.shape[:2]
    L = min(seq_len, t + 1)
    idx = torch.randint(0, n, (num,))
    max_start = max(t - (L - 1), 0)
    starts = torch.randint(0, max_start + 1, (num,))
    s_out = stack([states[i, st : st + L] for i, st in zip(idx.tolist(), starts.tolist())])
    a_out = stack([actions[i, st : st + L - 1] for i, st in zip(idx.tolist(), starts.tolist())])
    return s_out, a_out

@torch.no_grad()
def fit_linear_decoder(z: Tensor, states: Tensor, ridge: float = 1e-2) -> Tensor:
    zf = z.detach().reshape(-1, z.shape[-1]).cpu().double()
    sf = states.detach().reshape(-1, states.shape[-1]).cpu().double()
    n = max(zf.shape[0], 1)
    design = cat((zf, torch.ones(zf.shape[0], 1, dtype = torch.float64)), dim = -1)
    cov = (design.T @ design) / n
    rhs = (design.T @ sf) / n
    reg = torch.eye(design.shape[1], dtype = torch.float64) * ridge
    reg[-1, -1] = 0.0
    return torch.linalg.solve(cov + reg, rhs).float()

@torch.no_grad()
def eval_linear_decoder(w: Tensor, z: Tensor, states: Tensor) -> tuple[float, float]:
    zf = z.detach().reshape(-1, z.shape[-1]).float().cpu()
    sf = states.detach().reshape(-1, states.shape[-1]).float().cpu()
    pred = cat((zf, torch.ones(zf.shape[0], 1)), dim = -1) @ w.cpu()
    pos_rmse = float((pred[:, :2] - sf[:, :2]).square().mean().sqrt())
    ss_res = (pred - sf).square().sum()
    ss_tot = (sf - sf.mean(dim = 0, keepdim = True)).square().sum().clamp_min(1e-8)
    r2 = float(1.0 - ss_res / ss_tot)
    return pos_rmse, r2

def fit_mlp_decoder(z: Tensor, states: Tensor, device: torch.device, steps: int = 250) -> StateDecoder:
    zf = z.detach().reshape(-1, z.shape[-1]).to(device)
    sf = states.detach().reshape(-1, states.shape[-1]).to(device)
    dec = StateDecoder(zf.shape[-1], sf.shape[-1], hidden = 128).to(device)
    opt = Adam(dec.parameters(), lr = 3e-3)
    n = zf.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (min(256, n),), device = device)
        loss = F.mse_loss(dec(zf[idx]), sf[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    dec.eval()
    return dec

@torch.no_grad()
def eval_mlp_decoder(dec: StateDecoder, z: Tensor, states: Tensor, device: torch.device) -> float:
    pred = dec(z.detach().reshape(-1, z.shape[-1]).to(device)).cpu()
    sf = states.detach().reshape(-1, states.shape[-1]).cpu()
    return float((pred[:, :2] - sf[:, :2]).square().mean().sqrt())

@torch.no_grad()
def eval_dynamics_error(agent: Agent, states: Tensor, actions: Tensor, device: torch.device) -> dict[str, float]:
    """Scale-normalized multi-step planning dynamics MSE (uses state_transition_for_planning)."""
    with temp_eval(agent):
        s, a = states.to(device), actions.to(device)
        _, _, out = agent(s, a, behavior_clone = False, return_outputs = True)
        wmod = agent.get_world_model(0)
        _, plan_pred, _ = wmod._compute_transition_loss(
            wmod.state_transition_for_planning,
            out['state_latents'], out['action_cond'],
            out['target_state_latents_full'][:, 1:], None,
            wmod.probabilistic_plan_state_transition,
            getattr(wmod, 'plan_state_transition_beta_distr', None),
        )
        tgt_z = out['target_state_latents_full'][:, 1:]
        if plan_pred.ndim >= 4:
            p0 = plan_pred[:, 0, :, 0, :] if plan_pred.ndim == 5 else plan_pred[:, 0]
            h = min(p0.shape[1], tgt_z.shape[1])
            z_mse = F.mse_loss(p0[:, :h], tgt_z[:, :h])
            z_var = tgt_z[:, :h].var().clamp_min(1e-4)
        else:
            z_mse = F.mse_loss(plan_pred, tgt_z)
            z_var = tgt_z.var().clamp_min(1e-4)

        ema_e = agent.encode_states_noncontextual(s, ema = True)[:, 1:]
        pred_e = out['pred_next_encoded_state']
        e_mse = F.mse_loss(pred_e, ema_e)
        e_var = ema_e.var().clamp_min(1e-4)

    return dict(
        z_rel_mse = float((z_mse / z_var).item()),
        e_rel_mse = float((e_mse / e_var).item()),
    )

@torch.no_grad()
def eval_cached_goal_cem(
    agent: Agent,
    env: CirculationMaze,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    cached_encoded_goal: Tensor,
    device: torch.device,
    *,
    max_steps: int = 35,
    horizon: int = 6,
    pop_size: int = 128,
    generations: int = 3,
    seed: int = 0,
) -> float:
    """CEM planning toward a FROZEN cached encoded_goal (never re-encoded after Stage 1)."""
    torch.manual_seed(seed)
    goal_emb = rearrange(cached_encoded_goal.to(device), 'd -> 1 1 1 d')

    def cached_goal_fitness(pred_next_encoded_states):
        dist = F.smooth_l1_loss(pred_next_encoded_states, goal_emb.expand_as(pred_next_encoded_states), reduction = 'none')
        return -reduce(dist, 'b p h d -> b p', 'sum')

    obs = env.reset(start = start_xy)
    s_hist = [torch.from_numpy(obs).to(device)]
    a_hist = []
    min_dist = math.hypot(obs[0] - goal_xy[0], obs[1] - goal_xy[1])

    with temp_eval(agent):
        for step in range(max_steps):
            k = min(len(s_hist), 8)
            s_ctx = stack(s_hist[-k:]).unsqueeze(0)
            a_ctx = stack(a_hist[-(k - 1):]).unsqueeze(0) if k > 1 else torch.empty((1, 0, 2), device = device)
            planned = agent.plan(
                s_ctx, a_ctx,
                fitness_fn = cached_goal_fitness,
                horizon = horizon, pop_size = pop_size, generations = generations,
            )
            for act in planned[0, :2]:
                obs = env.step(act.cpu().numpy())
                a_hist.append(act)
                s_hist.append(torch.from_numpy(obs).to(device))
                min_dist = min(min_dist, math.hypot(obs[0] - goal_xy[0], obs[1] - goal_xy[1]))
                if len(a_hist) >= max_steps:
                    break
            if len(a_hist) >= max_steps:
                break

    return float(min_dist)

def build_maze_agent(dim: int, hidden_dim: int, depth: int, horizon: int, device: torch.device) -> Agent:
    return Agent(
        state_encoder = nn.Sequential(MLP(4, hidden_dim, hidden_dim, dim), nn.RMSNorm(dim)),
        action_encoder = MLP(2, hidden_dim, dim),
        model = Transformer(dim = dim, depth = depth, causal = True),
        dim_action = 2,
        continuous_actions = True,
        transition_action_space = 'raw',
        state_linear_rnn_depth = 1,
        action_linear_rnn_depth = 1,
        value_loss_weight = 0.0,
        reward_pred_loss_weight = 0.0,
        discount_pred_loss_weight = 0.0,
        discount_factor = 0.95,
        reg_next_state_weight = 0.05,
        reg_loss_kwargs = dict(num_slices = 128),
        transition_horizon = horizon,
        transition_lookahead = 3,
        use_usf = True,
        usf_loss_weight = 1.0,
        usf_hidden_dim = dim * 3,
        usf_discount_factor = (0.50, 0.97),
        usf_frac_gradient = 0.1,
        usf_reg_weight = 0.0,
    ).to(device)

def train_maze_stage(
    agent: Agent,
    optimizer: Adam,
    cur_data: tuple[Tensor, Tensor],
    old_data: tuple[Tensor, Tensor] | None,
    *,
    steps: int,
    batch_size: int,
    window: int,
    device: torch.device,
    anchor: WorldModelAnchor | None = None,
    ema_self_weight: float = 0.0,
    replay_frac: float = 0.2,
) -> dict[str, float]:
    agent.train()
    s_cur, a_cur = cur_data
    s_old, a_old = old_data if exists(old_data) else (None, None)
    n_old = int(round(batch_size * replay_frac)) if exists(s_old) else 0
    n_cur = batch_size - n_old

    wm_losses, anc_losses = [], []
    t0 = time.perf_counter()

    for step in range(steps):
        sc, ac = sample_snippets(s_cur, a_cur, n_cur, window + 1)
        if n_old > 0:
            so, ao = sample_snippets(s_old, a_old, n_old, window + 1)
            sb, ab = cat((sc, so), dim = 0).to(device), cat((ac, ao), dim = 0).to(device)
        else:
            sb, ab = sc.to(device), ac.to(device)

        if ema_self_weight > 0.0:
            wm_loss, _, out = agent(sb, ab, behavior_clone = False, return_outputs = True)
            z_on, z_ema = out['state_latents_full'], out['target_state_latents_full'].detach()
            anc_loss = ema_self_weight * F.mse_loss(z_on, z_ema) / z_ema.var().clamp_min(1e-2)
        else:
            wm_loss, _ = agent(sb, ab, behavior_clone = False)
            anc_loss = anchor.loss(agent, step = step) if exists(anchor) else agent.zero
        loss = wm_loss + anc_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        optimizer.step()
        agent.update()

        wm_losses.append(float(wm_loss.detach().item()))
        anc_losses.append(float(anc_loss.detach().item()))

    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) / max(1, steps) * 1000.0
    return dict(
        wm_loss = float(np.mean(wm_losses)),
        anc_loss = float(np.mean(anc_losses)),
        ms_per_step = ms_per_step,
    )

def run_continual_maze_benchmark(
    seeds: list[int],
    device: torch.device,
    *,
    dim: int = 64,
    hidden_dim: int = 128,
    depth: int = 2,
    lr: float = 2e-3,
    batch_size: int = 32,
    window: int = 24,
    stage1_steps: int = 180,
    continual_steps: int = 150,
    anchor_weight: float = 2.0,
    run_ablations: bool = True,
) -> dict:
    print('\n' + '=' * 84)
    print('BENCHMARK 1: Continual Expanding-Region CirculationMaze (x-jepa + SigReg + USF)')
    print('=' * 84, flush = True)

    variants = {
        'unanchored':         dict(mode = 'unanchored'),
        'ema_self_1line':     dict(mode = 'ema_self', ema_self_weight = anchor_weight),
        'frozen_encoder':     dict(mode = 'frozen_encoder'),
        'anchored':           dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0, seq_len = 8, selection = 'diverse', accretive = True, anchor_every = 1),
        'anchored_lazy4':     dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0, seq_len = 8, selection = 'diverse', accretive = True, anchor_every = 4),
    }
    if run_ablations:
        variants.update({
            'anc_static':       dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0, seq_len = 8, selection = 'diverse', accretive = False, anchor_every = 4),
            'anc_encoded_only': dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 0.0, seq_len = 8, selection = 'diverse', accretive = True,  anchor_every = 4),
            'anc_latent_only':  dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 0.0, latent_weight = 1.0, seq_len = 8, selection = 'diverse', accretive = True,  anchor_every = 4),
            'anc_single_step':  dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0, seq_len = 1, selection = 'diverse', accretive = True,  anchor_every = 4),
            'anc_random':       dict(mode = 'anchored', anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0, seq_len = 8, selection = 'random',  accretive = True,  anchor_every = 4),
        })

    per_variant = {name: [] for name in variants}

    for seed in seeds:
        seed_everything(seed)
        env = CirculationMaze(max_episode_steps = 64, seed = seed)

        # identical physics, expanding spatial coverage across stages
        sA, aA = collect_region_episodes(env, 'A', num_episodes = 140, ep_len = 48, seed = seed * 100 + 1)
        sB, aB = collect_region_episodes(env, 'B', num_episodes = 140, ep_len = 48, seed = seed * 100 + 2)
        sC, aC = collect_region_episodes(env, 'C', num_episodes = 140, ep_len = 48, seed = seed * 100 + 3)

        # held-out probe trajectories (NEVER used for training or anchor bank)
        pA_s, pA_a = collect_region_episodes(env, 'A', num_episodes = 32, ep_len = 24, seed = seed * 100 + 11)
        pB_s, pB_a = collect_region_episodes(env, 'B', num_episodes = 32, ep_len = 24, seed = seed * 100 + 12)
        pC_s, pC_a = collect_region_episodes(env, 'C', num_episodes = 32, ep_len = 24, seed = seed * 100 + 13)

        # Stage 1 shared pretraining on Region A
        base_wm = build_maze_agent(dim, hidden_dim, depth, horizon = 6, device = device)
        base_opt = Adam(base_wm.parameters(), lr = lr)
        t_s1 = train_maze_stage(
            base_wm, base_opt, (sA, aA), None,
            steps = stage1_steps, batch_size = batch_size, window = window, device = device,
        )
        sync_agent_ema_(base_wm)

        # snapshot Stage-1 probes & fit frozen downstream consumers
        with torch.no_grad(), temp_eval(base_wm):
            ref_eA, ref_zA = encode_wm_pair(base_wm, pA_s.to(device), pA_a.to(device), use_ema = True)
            tr_eA, tr_zA = encode_wm_pair(base_wm, sA.to(device), aA.to(device), use_ema = True)
            goal_a_xy = (0.18, 0.80)
            goal_a_state = torch.from_numpy(env.make_state(*goal_a_xy)).view(1, 1, 4).to(device)
            cached_goal_a = base_wm.encode_states_noncontextual(goal_a_state, ema = True)[0, 0].detach().clone()

        lin_dec_A = fit_linear_decoder(tr_zA, sA)
        mlp_dec_A = fit_mlp_decoder(tr_zA, sA, device)
        task_w_A, _, _ = infer_task(base_wm, tr_zA, sA, MAZE_TASKS['region_a_left'], ridge_lambda = 1e-2)

        s1_lin_rmse, s1_lin_r2 = eval_linear_decoder(lin_dec_A, ref_zA, pA_s)
        s1_mlp_rmse = eval_mlp_decoder(mlp_dec_A, ref_zA, pA_s, device)
        s1_usf_q95 = eval_usf_q_corr(base_wm, ref_zA, pA_a, pA_s, MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.95)
        s1_usf_q97 = eval_usf_q_corr(base_wm, ref_zA, pA_a, pA_s, MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.97)
        s1_goal_dist = eval_cached_goal_cem(base_wm, env, (0.18, 0.22), goal_a_xy, cached_goal_a, device, seed = seed)
        s1_usf_1step = rollout_usf(base_wm, env, (0.18, 0.30), MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.95, mode = 'usf_1step', max_steps = 40, seed = seed, device = device).total_reward
        s1_usf_ret = rollout_usf(base_wm, env, (0.18, 0.30), MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.95, mode = 'wm_usf', max_steps = 40, horizon = 6, pop_size = 128, generations = 3, seed = seed, device = device).total_reward
        with torch.no_grad(), temp_eval(base_wm):
            ref_psiA = base_wm.usf.successor_features(ref_zA[:, :-1], pA_a.to(device), discount = 0.95, ema = True)

        print(
            f'\n[seed {seed}] Stage 1 done (wm={t_s1["wm_loss"]:.4f}) | '
            f'A-baseline: lin_R2={s1_lin_r2:.3f} usf_Q95={s1_usf_q95:.3f} Q97={s1_usf_q97:.3f} '
            f'1step={s1_usf_1step:+.1f} plan={s1_usf_ret:+.1f} goal_d={s1_goal_dist:.3f}',
            flush = True,
        )

        base_state = copy.deepcopy(base_wm.state_dict())

        for vname, cfg in variants.items():
            seed_everything(seed * 1000 + 7)
            wm = build_maze_agent(dim, hidden_dim, depth, horizon = 6, device = device)
            wm.load_state_dict(copy.deepcopy(base_state))

            if cfg['mode'] == 'frozen_encoder':
                for p in wm.state_encoder.parameters():
                    p.requires_grad_(False)

            opt = Adam([p for p in wm.parameters() if p.requires_grad], lr = lr)
            anchor = None

            if cfg['mode'] == 'anchored':
                seq_len = cfg['seq_len']
                anchor = WorldModelAnchor(
                    anchor_weight = cfg['anchor_weight'],
                    encoded_weight = cfg['encoded_weight'],
                    latent_weight = cfg['latent_weight'],
                    batch_size = 16 if seq_len > 1 else 64,
                    max_anchors = 256,
                    mastered_frac = 0.5,
                    selection = cfg['selection'],
                    anchor_seq_len = seq_len,
                    anchor_every = cfg.get('anchor_every', 1),
                )
                cs, ca = sample_snippets(sA, aA, 256, max(seq_len, 4))
                anchor.update_anchors(wm, cs, ca, num = 128 if seq_len == 1 else 64, reset = True)

            # Stage 2: Region B expansion (80% Region B, 20% Region A replay)
            ema_sw = cfg.get('ema_self_weight', 0.0)
            st2 = train_maze_stage(
                wm, opt, (sB, aB), (sA, aA),
                steps = continual_steps, batch_size = batch_size, window = window,
                device = device, anchor = anchor, ema_self_weight = ema_sw, replay_frac = 0.2,
            )

            # snapshot Stage-2 Region-B probes, frozen decoder, and frozen Stage-2 USF task w_B (tests accretion during Stage 3!)
            with torch.no_grad(), temp_eval(wm):
                ref_eB, ref_zB = encode_wm_pair(wm, pB_s.to(device), pB_a.to(device), use_ema = True)
                _, tr_zB_s2 = encode_wm_pair(wm, sB.to(device), aB.to(device), use_ema = True)
            lin_dec_B_s2 = fit_linear_decoder(tr_zB_s2, sB)
            task_w_B_s2, _, _ = infer_task(wm, tr_zB_s2, sB, MAZE_TASKS['region_b_right'], ridge_lambda = 1e-2)

            if exists(anchor) and cfg.get('accretive', True):
                seq_len = cfg['seq_len']
                cs, ca = sample_snippets(sB, aB, 256, max(seq_len, 4))
                anchor.update_anchors(wm, cs, ca, num = 64 if seq_len == 1 else 48, reset = False)

            # Stage 3: Region C expansion (80% Region C, 20% Region A+B replay)
            sAB, aAB = cat((sA, sB), dim = 0), cat((aA, aB), dim = 0)
            st3 = train_maze_stage(
                wm, opt, (sC, aC), (sAB, aAB),
                steps = continual_steps, batch_size = batch_size, window = window,
                device = device, anchor = anchor, ema_self_weight = ema_sw, replay_frac = 0.2,
            )

            # evaluate drift, frozen downstream survival, USF TD quality, and new-region plasticity
            with torch.no_grad(), temp_eval(wm):
                cur_eA, cur_zA = encode_wm_pair(wm, pA_s.to(device), pA_a.to(device), use_ema = True)
                _, tr_zA_s3 = encode_wm_pair(wm, sA.to(device), aA.to(device), use_ema = True)
                cur_eB, cur_zB = encode_wm_pair(wm, pB_s.to(device), pB_a.to(device), use_ema = True)
                _, tr_zB = encode_wm_pair(wm, sB.to(device), aB.to(device), use_ema = True)
                _, cur_zC = encode_wm_pair(wm, pC_s.to(device), pC_a.to(device), use_ema = True)
                _, tr_zC = encode_wm_pair(wm, sC.to(device), aC.to(device), use_ema = True)
                cur_psiA = wm.usf.successor_features(cur_zA[:, :-1], pA_a.to(device), discount = 0.95, ema = True)

            drift_z = compute_drift_metrics(ref_zA, cur_zA)
            drift_e = compute_drift_metrics(ref_eA, cur_eA)
            drift_psiA = compute_drift_metrics(ref_psiA, cur_psiA)
            drift_zB = compute_drift_metrics(ref_zB, cur_zB)
            _, froz_B_r2 = eval_linear_decoder(lin_dec_B_s2, cur_zB, pB_s)

            # frozen Region-A & Stage-2 Region-B USF survival (ZERO task-vector re-inference!)
            froz_lin_rmse, froz_lin_r2 = eval_linear_decoder(lin_dec_A, cur_zA, pA_s)
            froz_mlp_rmse = eval_mlp_decoder(mlp_dec_A, cur_zA, pA_s, device)
            froz_usf_q = eval_usf_q_corr(wm, cur_zA, pA_a, pA_s, MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.95)
            froz_usf_q97 = eval_usf_q_corr(wm, cur_zA, pA_a, pA_s, MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.97)
            froz_goal_d = eval_cached_goal_cem(wm, env, (0.18, 0.22), goal_a_xy, cached_goal_a, device, seed = seed)
            froz_usf_1step = rollout_usf(wm, env, (0.18, 0.30), MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.95, mode = 'usf_1step', max_steps = 40, seed = seed, device = device).total_reward
            froz_usf_ret = rollout_usf(wm, env, (0.18, 0.30), MAZE_TASKS['region_a_left'], task_w_A, gamma = 0.95, mode = 'wm_usf', max_steps = 40, horizon = 6, pop_size = 128, generations = 3, seed = seed, device = device).total_reward

            frozB_usf_q = eval_usf_q_corr(wm, cur_zB, pB_a, pB_s, MAZE_TASKS['region_b_right'], task_w_B_s2, gamma = 0.95)
            frozB_usf_1step = rollout_usf(wm, env, (0.82, 0.72), MAZE_TASKS['region_b_right'], task_w_B_s2, gamma = 0.95, mode = 'usf_1step', max_steps = 40, seed = seed, device = device).total_reward

            # freshly re-inferred USF quality on BOTH old Region A and newly discovered Regions B & C (tests TD quality itself!)
            fresh_w_A, _, _ = infer_task(wm, tr_zA_s3, sA, MAZE_TASKS['region_a_left'], ridge_lambda = 1e-2)
            fresh_A_usf_q95 = eval_usf_q_corr(wm, cur_zA, pA_a, pA_s, MAZE_TASKS['region_a_left'], fresh_w_A, gamma = 0.95)
            fresh_A_usf_q97 = eval_usf_q_corr(wm, cur_zA, pA_a, pA_s, MAZE_TASKS['region_a_left'], fresh_w_A, gamma = 0.97)
            wA_cos = float(F.cosine_similarity(task_w_A.unsqueeze(0), fresh_w_A.unsqueeze(0)).item())

            dyn_A = eval_dynamics_error(wm, pA_s, pA_a, device)
            dyn_B = eval_dynamics_error(wm, pB_s, pB_a, device)
            dyn_C = eval_dynamics_error(wm, pC_s, pC_a, device)

            fresh_dec_B = fit_linear_decoder(tr_zB, sB)
            _, fresh_B_r2 = eval_linear_decoder(fresh_dec_B, cur_zB, pB_s)
            fresh_dec_C = fit_linear_decoder(tr_zC, sC)
            _, fresh_C_r2 = eval_linear_decoder(fresh_dec_C, cur_zC, pC_s)

            task_w_B, _, _ = infer_task(wm, tr_zB, sB, MAZE_TASKS['region_b_right'], ridge_lambda = 1e-2)
            new_B_usf_q = eval_usf_q_corr(wm, cur_zB, pB_a, pB_s, MAZE_TASKS['region_b_right'], task_w_B, gamma = 0.95)
            new_B_usf_q97 = eval_usf_q_corr(wm, cur_zB, pB_a, pB_s, MAZE_TASKS['region_b_right'], task_w_B, gamma = 0.97)
            new_B_usf_1step = rollout_usf(wm, env, (0.82, 0.72), MAZE_TASKS['region_b_right'], task_w_B, gamma = 0.95, mode = 'usf_1step', max_steps = 40, seed = seed, device = device).total_reward
            new_B_usf_ret = rollout_usf(wm, env, (0.82, 0.72), MAZE_TASKS['region_b_right'], task_w_B, gamma = 0.95, mode = 'wm_usf', max_steps = 40, horizon = 6, pop_size = 128, generations = 3, seed = seed, device = device).total_reward

            rec = dict(
                seed = seed,
                z_raw_drift = drift_z['raw_drift'],
                z_proc_drift = drift_z['procrustes_drift'],
                z_rot_frac = drift_z['rot_frac'],
                z_cos = drift_z['cos_sim'],
                e_raw_drift = drift_e['raw_drift'],
                e_proc_drift = drift_e['procrustes_drift'],
                e_cos = drift_e['cos_sim'],
                psiA_drift = drift_psiA['raw_drift'],
                wA_cos = wA_cos,
                zB_raw_drift = drift_zB['raw_drift'],
                froz_B_r2 = froz_B_r2,
                froz_lin_r2 = froz_lin_r2,
                froz_lin_rmse = froz_lin_rmse,
                froz_mlp_rmse = froz_mlp_rmse,
                froz_usf_q = froz_usf_q,
                froz_usf_q97 = froz_usf_q97,
                froz_usf_1step = froz_usf_1step,
                froz_usf_ret = froz_usf_ret,
                frozB_usf_q = frozB_usf_q,
                frozB_usf_1step = frozB_usf_1step,
                fresh_A_usf_q95 = fresh_A_usf_q95,
                fresh_A_usf_q97 = fresh_A_usf_q97,
                froz_goal_dist = froz_goal_d,
                s1_usf_ret = s1_usf_ret,
                s1_usf_1step = s1_usf_1step,
                s1_goal_dist = s1_goal_dist,
                dyn_A_z = dyn_A['z_rel_mse'],
                dyn_B_z = dyn_B['z_rel_mse'],
                dyn_C_z = dyn_C['z_rel_mse'],
                fresh_BC_r2 = 0.5 * (fresh_B_r2 + fresh_C_r2),
                new_B_usf_q = new_B_usf_q,
                new_B_usf_q97 = new_B_usf_q97,
                new_B_usf_1step = new_B_usf_1step,
                new_B_usf_ret = new_B_usf_ret,
                ms_per_step = 0.5 * (st2['ms_per_step'] + st3['ms_per_step']),
                num_anchors = anchor.num_anchors if exists(anchor) else 0,
                anchor_rank = anchor.anchor_rank if exists(anchor) else 0.0,
            )
            per_variant[vname].append(rec)

            print(
                f'  {vname:17s} | zA={rec["z_raw_drift"]:.3f}(rot={rec["z_rot_frac"]*100:4.1f}%) psiA={rec["psiA_drift"]:.3f} wA_cos={rec["wA_cos"]:+.3f} '
                f'| frozA: Q95={rec["froz_usf_q"]:+.3f} Q97={rec["froz_usf_q97"]:+.3f} 1st={rec["froz_usf_1step"]:+5.1f} pln={rec["froz_usf_ret"]:+5.1f} '
                f'| frozB: Q95={rec["frozB_usf_q"]:+.3f} 1st={rec["frozB_usf_1step"]:+5.1f} '
                f'| fresh: A_Q={rec["fresh_A_usf_q95"]:.3f} B_Q={rec["new_B_usf_q"]:.3f} B_1st={rec["new_B_usf_1step"]:+5.1f} '
                f'| {rec["ms_per_step"]:5.1f}ms',
                flush = True,
            )

    # aggregate summary across seeds
    summary = {}
    print('\n--- Benchmark 1 (Continual USF Maze) Summary (mean +/- std over seeds) ---')
    hdr = f'{"variant":17s} | {"zA_drift":>10s} | {"psiA_d":>10s} | {"wA_cos":>10s} | {"frozA_Q95":>11s} | {"frozA_1st":>11s} | {"frozB_Q95":>11s} | {"frozB_1st":>11s} | {"freshA_Q":>10s} | {"freshB_Q":>10s} | {"newB_1st":>11s} | {"frozA_R2":>10s} | {"ms/st":>5s}'
    print(hdr)
    print('-' * len(hdr))
    for vname, recs in per_variant.items():
        agg = {k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs]))) for k in recs[0] if k != 'seed'}
        summary[vname] = agg
        print(
            f'{vname:17s} | '
            f'{agg["z_raw_drift"][0]:.3f}+/-{agg["z_raw_drift"][1]:.2f} | '
            f'{agg["psiA_drift"][0]:.3f}+/-{agg["psiA_drift"][1]:.2f} | '
            f'{agg["wA_cos"][0]:+.3f}+/-{agg["wA_cos"][1]:.2f} | '
            f'{agg["froz_usf_q"][0]:+.3f}+/-{agg["froz_usf_q"][1]:.2f} | '
            f'{agg["froz_usf_1step"][0]:+5.1f}+/-{agg["froz_usf_1step"][1]:3.1f} | '
            f'{agg["frozB_usf_q"][0]:+.3f}+/-{agg["frozB_usf_q"][1]:.2f} | '
            f'{agg["frozB_usf_1step"][0]:+5.1f}+/-{agg["frozB_usf_1step"][1]:3.1f} | '
            f'{agg["fresh_A_usf_q95"][0]:.3f}+/-{agg["fresh_A_usf_q95"][1]:.2f} | '
            f'{agg["new_B_usf_q"][0]:.3f}+/-{agg["new_B_usf_q"][1]:.2f} | '
            f'{agg["new_B_usf_1step"][0]:+5.1f}+/-{agg["new_B_usf_1step"][1]:3.1f} | '
            f'{agg["froz_lin_r2"][0]:+.3f}+/-{agg["froz_lin_r2"][1]:.2f} | '
            f'{agg["ms_per_step"][0]:5.1f}',
            flush = True,
        )

    return dict(per_variant = per_variant, summary = summary)

# =============================================================================
# Benchmark 2: Stationary Offline USF Training (train_toy_crl_usf.py regime)
# =============================================================================

@torch.no_grad()
def eval_usf_bellman_residual(wm: Agent, z: Tensor, actions: Tensor, gamma: float = 0.95) -> float:
    """Relative 1-step Bellman TD residual of the USF head on held-out trajectories."""
    with temp_eval(wm):
        m = min(z.shape[1] - 2, actions.shape[1] - 1)
        a = actions.to(z.device)
        psi_t = wm.usf.successor_features(z[:, :m], a[:, :m], discount = gamma, ema = True)
        psi_next = wm.usf.successor_features(z[:, 1 : m + 1], a[:, 1 : m + 1], discount = gamma, ema = True)
        target = z[:, :m] + gamma * psi_next
        scale = z[:, :m].square().mean().sqrt().clamp_min(1e-4)
        # multiply by (1 - gamma) so scale matches z
        res = ((1.0 - gamma) * (psi_t - target)).square().mean().sqrt() / scale
    return float(res.item())

def run_usf_stationary_maze_benchmark(
    seeds: list[int],
    device: torch.device,
    *,
    dim: int = 64,
    hidden_dim: int = 128,
    depth: int = 2,
    lr: float = 2e-3,
    batch_size: int = 32,
    window: int = 24,
    warmup_steps: int = 160,
    post_steps: int = 180,
    anchor_weight: float = 2.0,
) -> dict:
    print('\n' + '=' * 84)
    print('BENCHMARK 2 (USF Stationary): Full-Arena Offline JEPA + SigReg + USF (4 Tasks)')
    print('=' * 84, flush = True)

    modes = ('unanchored', 'ema_self_1line', 'frozen_encoder', 'anchored', 'anchored_lazy4')
    per_mode = {m: [] for m in modes}
    eval_starts = [(0.18, 0.50), (0.82, 0.50), (0.20, 0.85), (0.80, 0.15)]

    for seed in seeds:
        seed_everything(seed)
        env = CirculationMaze(max_episode_steps = 80, seed = seed)
        tr_s, tr_a, _ = collect_exploratory_trajectories(env, num_episodes = 220, ep_len = 64, seed = seed * 100 + 1)
        te_s, te_a, _ = collect_exploratory_trajectories(env, num_episodes = 40, ep_len = 32, seed = seed * 100 + 99)

        base_wm = build_maze_agent(dim, hidden_dim, depth, horizon = 6, device = device)
        base_opt = Adam(base_wm.parameters(), lr = lr)
        train_maze_stage(base_wm, base_opt, (tr_s, tr_a), None, steps = warmup_steps, batch_size = batch_size, window = window, device = device)
        sync_agent_ema_(base_wm)

        with torch.no_grad(), temp_eval(base_wm):
            ref_e, ref_z = encode_wm_pair(base_wm, te_s.to(device), te_a.to(device), use_ema = True)
            _, tr_z0 = encode_wm_pair(base_wm, tr_s.to(device), tr_a.to(device), use_ema = True)

        w_mid = {name: infer_task(base_wm, tr_z0, tr_s, rfn, ridge_lambda = 1e-2)[0] for name, rfn in TEST_REWARD_TASKS.items()}
        base_q95 = float(np.mean([eval_usf_q_corr(base_wm, ref_z, te_a, te_s, rfn, w_mid[n], gamma = 0.95) for n, rfn in TEST_REWARD_TASKS.items()]))
        base_q97 = float(np.mean([eval_usf_q_corr(base_wm, ref_z, te_a, te_s, rfn, w_mid[n], gamma = 0.97) for n, rfn in TEST_REWARD_TASKS.items()]))
        print(f'\n[seed {seed}] Warmup done ({warmup_steps} steps) | mid USF Q95={base_q95:.3f} Q97={base_q97:.3f}', flush = True)

        base_sd = copy.deepcopy(base_wm.state_dict())

        for mode in modes:
            seed_everything(seed * 100 + 17)
            wm = build_maze_agent(dim, hidden_dim, depth, horizon = 6, device = device)
            wm.load_state_dict(copy.deepcopy(base_sd))

            if mode == 'frozen_encoder':
                for p in wm.state_encoder.parameters():
                    p.requires_grad_(False)

            opt = Adam([p for p in wm.parameters() if p.requires_grad], lr = lr)
            anchor = None
            ema_sw = anchor_weight if mode == 'ema_self_1line' else 0.0
            if mode in ('anchored', 'anchored_lazy4'):
                anchor = WorldModelAnchor(
                    anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0,
                    batch_size = 16, max_anchors = 256, mastered_frac = 0.5, selection = 'diverse',
                    anchor_seq_len = 8, anchor_every = 4 if mode == 'anchored_lazy4' else 1,
                )
                cs, ca = sample_snippets(tr_s, tr_a, 256, 8)
                anchor.update_anchors(wm, cs, ca, num = 80, reset = True)

            st = train_maze_stage(
                wm, opt, (tr_s, tr_a), None, steps = post_steps, batch_size = batch_size,
                window = window, device = device, anchor = anchor, ema_self_weight = ema_sw,
            )

            with torch.no_grad(), temp_eval(wm):
                cur_e, cur_z = encode_wm_pair(wm, te_s.to(device), te_a.to(device), use_ema = True)
                _, tr_z1 = encode_wm_pair(wm, tr_s.to(device), tr_a.to(device), use_ema = True)

            dz = compute_drift_metrics(ref_z, cur_z)
            de = compute_drift_metrics(ref_e, cur_e)
            td_res = eval_usf_bellman_residual(wm, cur_z, te_a, gamma = 0.95)
            dyn = eval_dynamics_error(wm, te_s, te_a, device)

            q85_f, q95_f, q97_f, q95_froz, w_cos_list = [], [], [], [], []
            ret_1step_fresh, ret_plan_fresh, ret_1step_froz = [], [], []
            for ti, (tname, rfn) in enumerate(TEST_REWARD_TASKS.items()):
                w_end, _, _ = infer_task(wm, tr_z1, tr_s, rfn, ridge_lambda = 1e-2)
                w_cos_list.append(float(F.cosine_similarity(w_mid[tname].unsqueeze(0), w_end.unsqueeze(0)).item()))
                q85_f.append(eval_usf_q_corr(wm, cur_z, te_a, te_s, rfn, w_end, gamma = 0.85))
                q95_f.append(eval_usf_q_corr(wm, cur_z, te_a, te_s, rfn, w_end, gamma = 0.95))
                q97_f.append(eval_usf_q_corr(wm, cur_z, te_a, te_s, rfn, w_end, gamma = 0.97))
                q95_froz.append(eval_usf_q_corr(wm, cur_z, te_a, te_s, rfn, w_mid[tname], gamma = 0.95))

                s_xy = eval_starts[ti % len(eval_starts)]
                ret_1step_fresh.append(rollout_usf(wm, env, s_xy, rfn, w_end, gamma = 0.95, mode = 'usf_1step', max_steps = 50, seed = seed + ti, device = device).total_reward)
                ret_plan_fresh.append(rollout_usf(wm, env, s_xy, rfn, w_end, gamma = 0.95, mode = 'wm_usf', max_steps = 50, horizon = 6, pop_size = 128, generations = 3, seed = seed + ti, device = device).total_reward)
                ret_1step_froz.append(rollout_usf(wm, env, s_xy, rfn, w_mid[tname], gamma = 0.95, mode = 'usf_1step', max_steps = 50, seed = seed + ti, device = device).total_reward)

            rec = dict(
                seed = seed,
                z_drift = dz['raw_drift'],
                z_rot_frac = dz['rot_frac'],
                e_drift = de['raw_drift'],
                w_cos = float(np.mean(w_cos_list)),
                td_res = td_res,
                dyn_z = dyn['z_rel_mse'],
                fresh_q85 = float(np.mean(q85_f)),
                fresh_q95 = float(np.mean(q95_f)),
                fresh_q97 = float(np.mean(q97_f)),
                froz_q95 = float(np.mean(q95_froz)),
                ret_1step_fresh = float(np.mean(ret_1step_fresh)),
                ret_plan_fresh = float(np.mean(ret_plan_fresh)),
                ret_1step_froz = float(np.mean(ret_1step_froz)),
                ms_per_step = st['ms_per_step'],
            )
            per_mode[mode].append(rec)
            print(
                f'  {mode:15s} | z_d={rec["z_drift"]:.3f}(rot={rec["z_rot_frac"]*100:4.1f}%) e_d={rec["e_drift"]:.3f} w_cos={rec["w_cos"]:+.3f} '
                f'| td_res={rec["td_res"]:.4f} dyn={rec["dyn_z"]:.3f} '
                f'| freshQ(85/95/97)={rec["fresh_q85"]:.3f}/{rec["fresh_q95"]:.3f}/{rec["fresh_q97"]:.3f} frozQ95={rec["froz_q95"]:+.3f} '
                f'| 1step={rec["ret_1step_fresh"]:+5.1f} (froz={rec["ret_1step_froz"]:+5.1f}) plan={rec["ret_plan_fresh"]:+5.1f}',
                flush = True,
            )

    summary = {}
    print('\n--- Benchmark 2 (Stationary USF) Summary (mean +/- std over seeds) ---')
    for mode in modes:
        recs = per_mode[mode]
        agg = {k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs]))) for k in recs[0] if k != 'seed'}
        summary[mode] = agg
        print(
            f'  {mode:15s} | z_d={agg["z_drift"][0]:.3f} w_cos={agg["w_cos"][0]:+.3f} td_res={agg["td_res"][0]:.4f} '
            f'| freshQ95={agg["fresh_q95"][0]:.3f}+/-{agg["fresh_q95"][1]:.2f} Q97={agg["fresh_q97"][0]:.3f}+/-{agg["fresh_q97"][1]:.2f} '
            f'| frozQ95={agg["froz_q95"][0]:+.3f} | 1step={agg["ret_1step_fresh"][0]:+5.1f} (froz={agg["ret_1step_froz"][0]:+5.1f}) '
            f'| plan={agg["ret_plan_fresh"][0]:+5.1f}+/-{agg["ret_plan_fresh"][1]:3.1f} | {agg["ms_per_step"][0]:5.1f}ms',
            flush = True,
        )

    return dict(per_mode = per_mode, summary = summary)

# =============================================================================
# Benchmark 3: Online LunarLanderContinuous-v3 FDM + SigReg + USF (train_lunar_usf.py)
# =============================================================================

def build_lunar_usf_agent(dim: int, hidden_dim: int, depth: int, horizon: int, gamma: float, device: torch.device) -> Agent:
    return Agent(
        state_encoder = MLP(8, *((hidden_dim,) * (depth - 1)), dim),
        action_encoder = MLP(2, hidden_dim, dim),
        model = Transformer(dim = dim, depth = depth, causal = True),
        dim_action = 2,
        continuous_actions = True,
        transition_action_space = 'raw',
        state_linear_rnn_depth = 1,
        action_linear_rnn_depth = 1,
        value_loss_weight = 0.0,
        reward_pred_loss_weight = 0.0,
        discount_pred_loss_weight = 0.0,
        discount_factor = gamma,
        reg_next_state_weight = 0.1,
        reg_loss_kwargs = dict(num_slices = 128),
        transition_horizon = horizon,
        transition_lookahead = 3,
        use_usf = True,
        usf_loss_weight = 1.0,
        usf_discount_factor = (0.9, 0.995),
        usf_frac_gradient = 0.1,
    ).to(device)

def run_usf_online_lunar_benchmark(
    seeds: list[int],
    device: torch.device,
    *,
    num_envs: int = 4,
    max_timesteps: int = 250,
    random_eps: int = 8,
    plan_eps: int = 6,
    random_train_steps: int = 24,
    plan_train_steps: int = 12,
    anchor_weight: float = 2.0,
    lr: float = 3e-3,
    gamma: float = 0.99,
) -> dict:
    print('\n' + '=' * 84)
    print('BENCHMARK 3 (USF Online): LunarLanderContinuous-v3 FDM + SigReg + USF')
    print('=' * 84, flush = True)

    modes = ('unanchored', 'frozen_encoder', 'anchored')
    per_mode = {m: [] for m in modes}

    def pack_lunar_eps(exp):
        out = []
        for i in range(exp.states.shape[0]):
            L = int(exp.episode_len[i].item())
            if L >= 10:
                out.append((exp.states[i, :L].cpu(), exp.actions[i, :L - 1].cpu(), exp.rewards[i, :L - 1].cpu(), exp.terminated[i, :L - 1].cpu()))
        return out

    def sample_lunar_batch(pool, batch_size, win):
        s_b, a_b, r_b, d_b, l_b = [], [], [], [], []
        idx = np.random.randint(0, len(pool), size = batch_size)
        for ei in idx:
            s, a, r, d = pool[int(ei)]
            L = s.shape[0]
            span = min(win, L)
            st = np.random.randint(0, max(L - span, 0) + 1)
            ss, aa, rr, dd = s[st : st + span], a[st : st + span - 1], r[st : st + span - 1], d[st : st + span - 1]
            if span < win:
                pad = win - span
                ss = F.pad(ss, (0, 0, 0, pad))
                aa = F.pad(aa, (0, 0, 0, pad))
                rr = F.pad(rr, (0, pad))
                dd = F.pad(dd, (0, pad))
            s_b.append(ss); a_b.append(aa); r_b.append(rr); d_b.append(dd); l_b.append(span)
        return stack(s_b), stack(a_b), stack(r_b), stack(d_b), torch.tensor(l_b, dtype = torch.long)

    def infer_lunar_task(wm, pool, dev, num_batches = 8):
        latents, acts, rets = [], [], []
        with torch.no_grad(), temp_eval(wm):
            for _ in range(num_batches):
                sb, ab, rb, db, lb = sample_lunar_batch(pool, 32, 48)
                sb, ab, rb, db, lb = sb.to(dev), ab.to(dev), rb.to(dev), db.to(dev), lb.to(dev)
                _, z = encode_wm_pair(wm, sb, ab, use_ema = True)
                m = ab.shape[1]
                valid = (torch.arange(m, device = dev)[None, :] < (lb[:, None] - 1))
                disc_ret = calc_returns(rb, db.bool(), 0.0, gamma, mask = valid) / 100.0
                if valid.any():
                    latents.append(z[:, :m][valid])
                    acts.append(ab[valid])
                    rets.append(disc_ret[valid])
        return wm.usf.infer_task(cat(latents), cat(rets), actions = cat(acts), discount = gamma, ridge_lambda = 1e-2)

    @torch.no_grad()
    def eval_lunar_q_corr(wm, probe_eps, task_w, dev):
        preds, trues = [], []
        with temp_eval(wm):
            for s, a, r, d in probe_eps:
                sb, ab = s.unsqueeze(0).to(dev), a.unsqueeze(0).to(dev)
                _, z = encode_wm_pair(wm, sb, ab, use_ema = True)
                m = ab.shape[1]
                q = wm.usf.q(z[:, :m], ab, task_w, discount = gamma, ema = True)[0].cpu()
                ret = calc_returns(r.unsqueeze(0), d.unsqueeze(0).bool(), 0.0, gamma)[0] / 100.0
                preds.append(q); trues.append(ret)
        return pearson_corr(cat(preds), cat(trues))

    for seed in seeds:
        seed_everything(seed)
        env_seeds = [seed * 1000 + i * 100 for i in range(num_envs)]
        goal = torch.zeros((1, 8), device = device)

        # held-out probe trajectories (fixed across all modes)
        probe_env = BatchedLunarEnv([80_000 + seed * 100 + i for i in range(12)], max_episode_steps = max_timesteps)
        tmp_wm = build_lunar_usf_agent(64, 128, 2, 8, gamma, device)
        probe_exp = tmp_wm.interact_with_environment(env = probe_env, max_steps = max_timesteps, action_fn = lambda env: env.action_space.sample())
        probe_env.close()
        probe_eps = pack_lunar_eps(probe_exp)
        p_win = min(16, min(e[0].shape[0] for e in probe_eps))
        p_s, p_a, _, _, _ = sample_lunar_batch(probe_eps, 48, p_win)

        # shared 8-episode random warmup (identical starting checkpoint & replay pool)
        warm_env = BatchedLunarEnv(env_seeds, max_episode_steps = max_timesteps)
        base_wm = build_lunar_usf_agent(64, 128, 2, 8, gamma, device)
        base_opt = Adam(base_wm.parameters(), lr = lr)
        base_pool = []
        for _ in range(random_eps):
            exp = base_wm.interact_with_environment(env = warm_env, max_steps = max_timesteps, action_fn = lambda env: env.action_space.sample())
            base_pool.extend(pack_lunar_eps(exp))
            base_wm.train()
            for step in range(1, random_train_steps + 1):
                sb, ab, rb, db, lb = sample_lunar_batch(base_pool, 32, 64)
                loss, _ = base_wm(sb.to(device), ab.to(device), lens = lb.to(device), dones = db.to(device), behavior_clone = False)
                (loss / 2.0).backward()
                if divisible_by(step, 2) or step == random_train_steps:
                    torch.nn.utils.clip_grad_norm_(base_wm.parameters(), 1.0)
                    base_opt.step(); base_opt.zero_grad(); base_wm.update()
        warm_env.close()
        sync_agent_ema_(base_wm)

        with torch.no_grad(), temp_eval(base_wm):
            ref_e, ref_z = encode_wm_pair(base_wm, p_s.to(device), p_a.to(device), use_ema = True)
        w0 = infer_lunar_task(base_wm, base_pool, device)
        q0 = eval_lunar_q_corr(base_wm, probe_eps, w0, device)
        print(f'\n[seed {seed}] Lunar warmup done ({len(base_pool)} eps) | post-warmup USF Q-corr={q0:.3f}', flush = True)
        base_sd = copy.deepcopy(base_wm.state_dict())

        for mode in modes:
            seed_everything(seed * 100 + 29)
            wm = build_lunar_usf_agent(64, 128, 2, 8, gamma, device)
            wm.load_state_dict(copy.deepcopy(base_sd))
            pool = list(base_pool)

            if mode == 'frozen_encoder':
                for p in wm.state_encoder.parameters():
                    p.requires_grad_(False)

            opt = Adam([p for p in wm.parameters() if p.requires_grad], lr = lr)
            anchor = None
            if mode == 'anchored':
                anchor = WorldModelAnchor(
                    anchor_weight = anchor_weight, encoded_weight = 1.0, latent_weight = 1.0,
                    batch_size = 16, max_anchors = 256, mastered_frac = 0.5, selection = 'diverse',
                    anchor_seq_len = 8, anchor_every = 2,
                )
                cs, ca, _, _, _ = sample_lunar_batch(pool, 192, 8)
                anchor.update_anchors(wm, cs, ca, num = 64, reset = True)

            env = BatchedLunarEnv(env_seeds, max_episode_steps = max_timesteps)
            task_state = dict(w = w0.clone())
            fitness_fn = make_lunar_usf_fitness(task_state, gamma = gamma, usf_weight = 0.5)

            ep_rewards, w_step_cos, q_live_curve, q_froz_curve, z_drift_curve = [], [], [], [], []
            prev_w = w0.clone()

            for ep in range(1, plan_eps + 1):
                wm.eval()
                exp = wm.interact_with_environment(
                    env = env, max_steps = max_timesteps, goal_state = goal, fitness_fn = fitness_fn,
                    horizon = 8, pop_size = 192, generations = 4, elite_frac = 0.1, commit_k_steps = 4, discount_factor = gamma,
                )
                ep_rewards.append(float(exp.cumulative_rewards.mean().item()))
                pool.extend(pack_lunar_eps(exp))
                if len(pool) > 200:
                    pool = pool[-200:]

                wm.train()
                for step in range(1, plan_train_steps + 1):
                    sb, ab, rb, db, lb = sample_lunar_batch(pool, 32, 64)
                    wm_loss, _ = wm(sb.to(device), ab.to(device), lens = lb.to(device), dones = db.to(device), behavior_clone = False)
                    anc_loss = anchor.loss(wm, step = step) if exists(anchor) else wm.zero
                    ((wm_loss + anc_loss) / 2.0).backward()
                    if divisible_by(step, 2) or step == plan_train_steps:
                        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                        opt.step(); opt.zero_grad(); wm.update()

                if exists(anchor) and divisible_by(ep, 3):
                    cs, ca, _, _, _ = sample_lunar_batch(pool[-60:], 160, 8)
                    anchor.update_anchors(wm, cs, ca, num = 32, reset = False)

                new_w = infer_lunar_task(wm, pool[-60:], device, num_batches = 6)
                w_step_cos.append(float(F.cosine_similarity(prev_w.unsqueeze(0), new_w.unsqueeze(0)).item()))
                prev_w = new_w
                task_state['w'] = new_w

                q_live_curve.append(eval_lunar_q_corr(wm, probe_eps, new_w, device))
                q_froz_curve.append(eval_lunar_q_corr(wm, probe_eps, w0, device))
                with torch.no_grad(), temp_eval(wm):
                    _, cz = encode_wm_pair(wm, p_s.to(device), p_a.to(device), use_ema = True)
                z_drift_curve.append(compute_drift_metrics(ref_z, cz)['raw_drift'])

            env.close()
            with torch.no_grad(), temp_eval(wm):
                ce, cz = encode_wm_pair(wm, p_s.to(device), p_a.to(device), use_ema = True)
            dz = compute_drift_metrics(ref_z, cz)
            de = compute_drift_metrics(ref_e, ce)
            w_end_cos = float(F.cosine_similarity(w0.unsqueeze(0), prev_w.unsqueeze(0)).item())

            rec = dict(
                seed = seed,
                mean_ret = float(np.mean(ep_rewards)),
                last3_ret = float(np.mean(ep_rewards[-3:])),
                best_ret = float(np.max(ep_rewards)),
                live_q = q_live_curve[-1],
                froz_w0_q = q_froz_curve[-1],
                w_step_cos = float(np.mean(w_step_cos)),
                w_end_cos = w_end_cos,
                z_drift = dz['raw_drift'],
                e_drift = de['raw_drift'],
                ep_rewards = ep_rewards,
                z_drift_curve = z_drift_curve,
            )
            per_mode[mode].append(rec)
            print(
                f'  {mode:15s} | ret_mean={rec["mean_ret"]:+6.1f} last3={rec["last3_ret"]:+6.1f} best={rec["best_ret"]:+6.1f} '
                f'| liveQ={rec["live_q"]:.3f} froz_w0_Q={rec["froz_w0_q"]:+.3f} '
                f'| w_cos(step/end)={rec["w_step_cos"]:+.3f}/{rec["w_end_cos"]:+.3f} | z_d={rec["z_drift"]:.3f} e_d={rec["e_drift"]:.3f}',
                flush = True,
            )

    summary = {}
    print('\n--- Benchmark 3 (Online Lunar USF) Summary (mean +/- std over seeds) ---')
    for mode in modes:
        recs = per_mode[mode]
        agg = {
            k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs])))
            for k in ('mean_ret', 'last3_ret', 'best_ret', 'live_q', 'froz_w0_q', 'w_step_cos', 'w_end_cos', 'z_drift', 'e_drift')
        }
        summary[mode] = agg
        print(
            f'  {mode:15s} | mean={agg["mean_ret"][0]:+6.1f}+/-{agg["mean_ret"][1]:4.1f} '
            f'last3={agg["last3_ret"][0]:+6.1f}+/-{agg["last3_ret"][1]:4.1f} '
            f'best={agg["best_ret"][0]:+6.1f}+/-{agg["best_ret"][1]:4.1f} '
            f'| liveQ={agg["live_q"][0]:.3f} frozQ={agg["froz_w0_q"][0]:+.3f} '
            f'| w_cos={agg["w_end_cos"][0]:+.3f} | z_d={agg["z_drift"][0]:.3f}',
            flush = True,
        )

    return dict(per_mode = per_mode, summary = summary)

# =============================================================================
# Benchmark 4: Online Continual x-jepa WM + Concurrent Detached PPO Actor
#              (mirrors x-ppo/train_population_jepa_misl.py & train_lunar.py)
# =============================================================================

def build_ppo_wm_agent(state_dim: int, action_dim: int, dim: int, hidden_dim: int, device: torch.device) -> Agent:
    """
    Native x-jepa Agent whose ReflexiveActor and Value head consume the WM's own
    representation (state_encoder -> to_state_latent) with detached gradients during PPO,
    so every continual WM update directly tests representation stability under PPO.
    """
    wm = Agent(
        state_encoder = nn.Sequential(MLP(state_dim, hidden_dim, dim), nn.RMSNorm(dim)),
        action_encoder = MLP(action_dim, hidden_dim, dim),
        model = Transformer(dim = dim, depth = 2, causal = True),
        dim_action = action_dim,
        continuous_actions = True,
        transition_action_space = 'raw',
        state_linear_rnn_depth = 1,
        action_linear_rnn_depth = 1,
        value_loss_weight = 0.0,
        reward_pred_loss_weight = 0.5,
        discount_pred_loss_weight = 0.5,
        discount_factor = 0.99,
        reg_next_state_weight = 0.15,
        reg_loss_kwargs = dict(num_slices = 128),
        transition_horizon = 8,
        transition_lookahead = 3,
        add_reflexive_actor = True,
        actor_residual_state_encoder = True,
    ).to(device)

    # route actor & value directly through the shared WM state_encoder (zero separate copy)
    wm.actor_state_encoders.pop('reflexive')
    wm.value_state_encoder = None
    return wm

@torch.no_grad()
def eval_ppo_actor(wm: Agent, eval_env: BatchedEnv, max_steps: int) -> float:
    exp = wm.interact_with_environment(
        env = eval_env,
        max_steps = max_steps,
        actor_module = 'reflexive',
        actor_temperature = 0.0,
    )
    return float(exp.cumulative_rewards.mean().item())

def run_online_ppo_wm_benchmark(
    seeds: list[int],
    device: torch.device,
    *,
    num_envs: int = 8,
    max_timesteps: int = 200,
    warmup_rounds: int = 4,
    total_rounds: int = 24,
    wm_warmup_steps: int = 70,
    wm_steps_per_round: int = 16,
    ppo_epochs: int = 6,
    anchor_weight: float = 0.8,
    wm_lr: float = 2e-3,
    ppo_lr: float = 1e-3,
) -> dict:
    print('\n' + '=' * 84)
    print('BENCHMARK 2: Online Continual x-jepa WM + Concurrent Detached PPO Actor (CartPole)')
    print('=' * 84, flush = True)

    modes = ('unanchored', 'anchored')
    results = {m: [] for m in modes}

    for seed in seeds:
        # fixed held-out probe trajectories collected with a random policy for drift measurement
        probe_env = BatchedEnv([90_000 + seed * 100 + i for i in range(16)], max_episode_steps = max_timesteps)
        tmp_wm = build_ppo_wm_agent(4, 1, 32, 128, device)
        probe_exp = tmp_wm.interact_with_environment(
            env = probe_env, max_steps = max_timesteps, action_fn = lambda env: env.action_space.sample(),
        )
        probe_env.close()
        p_s, p_a = sample_snippets(probe_exp.states, probe_exp.actions, 64, 4)

        # shared warmup so both modes start round 1 with the exact same WM + replay buffer
        seed_everything(seed)
        train_env_init = BatchedEnv([seed * 1000 + i for i in range(num_envs)], max_episode_steps = max_timesteps)
        base_wm = build_ppo_wm_agent(4, 1, 32, 128, device)
        wm_opt_init = Adam(base_wm.parameters(), lr = wm_lr)

        warm_s_list, warm_a_list, warm_r_list, warm_d_list, warm_len_list = [], [], [], [], []
        for _ in range(warmup_rounds):
            exp = base_wm.interact_with_environment(
                env = train_env_init, max_steps = max_timesteps, action_fn = lambda env: env.action_space.sample(),
            )
            warm_s_list.append(exp.states)
            warm_a_list.append(exp.actions)
            warm_r_list.append(exp.rewards)
            warm_d_list.append(exp.terminated)
            warm_len_list.append(exp.episode_len)
        train_env_init.close()

        def pack_episodes(ep_list):
            # store as list of variable-length (s, a, r, d) tuples on CPU
            out = []
            for s, a, r, d, lens in ep_list:
                for i in range(s.shape[0]):
                    L = int(lens[i].item())
                    if L >= 6:
                        out.append((s[i, :L], a[i, :L - 1], r[i, :L - 1], d[i, :L - 1]))
            return out

        def sample_ep_windows(pool, batch_size, win):
            s_b, a_b, r_b, d_b, l_b = [], [], [], [], []
            idx = np.random.randint(0, len(pool), size = batch_size)
            for ei in idx:
                s, a, r, d = pool[int(ei)]
                L = s.shape[0]
                span = min(win, L)
                st = np.random.randint(0, max(L - span, 0) + 1)
                ss = s[st : st + span]
                aa = a[st : st + span - 1]
                rr = r[st : st + span - 1]
                dd = d[st : st + span - 1]
                if span < win:
                    pad = win - span
                    ss = F.pad(ss, (0, 0, 0, pad))
                    aa = F.pad(aa, (0, 0, 0, pad))
                    rr = F.pad(rr, (0, pad))
                    dd = F.pad(dd, (0, pad))
                s_b.append(ss); a_b.append(aa); r_b.append(rr); d_b.append(dd); l_b.append(span)
            return stack(s_b), stack(a_b), stack(r_b), stack(d_b), torch.tensor(l_b, dtype = torch.long)

        base_pool = pack_episodes(list(zip(warm_s_list, warm_a_list, warm_r_list, warm_d_list, warm_len_list)))
        base_wm.train()
        for _ in range(wm_warmup_steps):
            sb, ab, rb, db, lb = sample_ep_windows(base_pool, 32, 24)
            loss, _ = base_wm(sb.to(device), ab.to(device), lens = lb.to(device), rewards = rb.to(device), dones = db.to(device), behavior_clone = False)
            wm_opt_init.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(base_wm.parameters(), 1.0)
            wm_opt_init.step(); base_wm.update()
        sync_agent_ema_(base_wm)

        with torch.no_grad(), temp_eval(base_wm):
            ref_e, ref_z = encode_wm_pair(base_wm, p_s.to(device), p_a.to(device), use_ema = True)

        base_sd = copy.deepcopy(base_wm.state_dict())

        for mode in modes:
            seed_everything(seed * 100 + 3)
            wm = build_ppo_wm_agent(4, 1, 32, 128, device)
            wm.load_state_dict(copy.deepcopy(base_sd))
            pool = list(base_pool)

            # separate optimizers: WM trains representation+dynamics, PPO trains actor+value on detached WM features
            raw_rl_params = wm.get_actor_parameters('reflexive') + wm.get_value_parameters()
            seen_rl, rl_params = set(), []
            for p in raw_rl_params:
                if id(p) not in seen_rl and p.requires_grad:
                    seen_rl.add(id(p))
                    rl_params.append(p)
            wm_params = [p for p in wm.parameters() if id(p) not in seen_rl and p.requires_grad]
            wm_opt = Adam(wm_params, lr = wm_lr)
            rl_opt = Adam(rl_params, lr = ppo_lr)

            anchor = None
            if mode == 'anchored':
                anchor = WorldModelAnchor(
                    anchor_weight = anchor_weight,
                    encoded_weight = 1.0,
                    latent_weight = 1.0,
                    batch_size = 24,
                    max_anchors = 256,
                    mastered_frac = 0.5,
                    selection = 'diverse',
                    anchor_every = 1,
                )
                cs, ca, _, _, _ = sample_ep_windows(pool, 192, 6)
                anchor.update_anchors(wm, cs, ca, num = 64, reset = True)

            train_env = BatchedEnv([seed * 1000 + 50 + i for i in range(num_envs)], max_episode_steps = max_timesteps)
            eval_env = BatchedEnv([seed * 1000 + 500 + i for i in range(8)], max_episode_steps = max_timesteps)

            curve_before, curve_after, shock_drops = [], [], []
            z_drifts, e_drifts = [], []
            best_ret = -float('inf')

            for rnd in range(1, total_rounds + 1):
                # 1. collect on-policy rollout from current actor
                exp = wm.interact_with_environment(
                    env = train_env,
                    max_steps = max_timesteps,
                    actor_module = 'reflexive',
                    actor_temperature = 1.0,
                )
                for i in range(exp.states.shape[0]):
                    L = int(exp.episode_len[i].item())
                    if L >= 6:
                        pool.append((exp.states[i, :L], exp.actions[i, :L - 1], exp.rewards[i, :L - 1], exp.terminated[i, :L - 1]))
                if len(pool) > 300:
                    pool = pool[-300:]

                # 2. PPO update on detached WM representations
                wm.train()
                for _ in range(ppo_epochs):
                    loss_rl = ppo_loss(
                        wm, exp,
                        actor_module = 'reflexive',
                        detach_base_state_encoder = True,
                    )
                    rl_opt.zero_grad()
                    loss_rl.backward()
                    torch.nn.utils.clip_grad_norm_(rl_params, 0.5)
                    rl_opt.step()
                    wm.value_network.update()

                # measure policy performance BEFORE continual WM update
                ret_before = eval_ppo_actor(wm, eval_env, max_timesteps)
                curve_before.append(ret_before)

                # 3. continual WM update on growing replay buffer (potentially rotating the latent space!)
                wm.train()
                for step in range(wm_steps_per_round):
                    sb, ab, rb, db, lb = sample_ep_windows(pool, 32, 24)
                    wm_loss, _ = wm(
                        sb.to(device), ab.to(device),
                        lens = lb.to(device), rewards = rb.to(device), dones = db.to(device),
                        behavior_clone = False,
                    )
                    anc_loss = anchor.loss(wm, step = step) if exists(anchor) else wm.zero
                    wm_opt.zero_grad()
                    (wm_loss + anc_loss).backward()
                    torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                    wm_opt.step()
                    wm.update()

                if exists(anchor) and divisible_by(rnd, 6):
                    cs, ca, _, _, _ = sample_ep_windows(pool[-96:], 160, 6)
                    anchor.update_anchors(wm, cs, ca, num = 32, reset = False)

                # measure policy performance IMMEDIATELY AFTER WM update (direct shock test!)
                ret_after = eval_ppo_actor(wm, eval_env, max_timesteps)
                curve_after.append(ret_after)
                shock_drops.append(ret_after - ret_before)
                best_ret = max(best_ret, ret_after)

                with torch.no_grad(), temp_eval(wm):
                    ce, cz = encode_wm_pair(wm, p_s.to(device), p_a.to(device), use_ema = True)
                z_drifts.append(compute_drift_metrics(ref_z, cz)['raw_drift'])
                e_drifts.append(compute_drift_metrics(ref_e, ce)['raw_drift'])

            train_env.close()
            eval_env.close()

            final_avg = float(np.mean(curve_after[-5:]))
            mean_shock = float(np.mean(shock_drops))
            worst_shock = float(np.min(shock_drops))
            rec = dict(
                seed = seed,
                final_ret = final_avg,
                best_ret = best_ret,
                auc_ret = float(np.mean(curve_after)),
                mean_shock = mean_shock,
                worst_shock = worst_shock,
                final_z_drift = z_drifts[-1],
                final_e_drift = e_drifts[-1],
                curve_after = curve_after,
                z_drifts = z_drifts,
            )
            results[mode].append(rec)
            print(
                f'  [seed {seed}] {mode:11s} | final5={final_avg:6.1f} best={best_ret:6.1f} auc={rec["auc_ret"]:6.1f} '
                f'| wm_shock={mean_shock:+5.1f} (worst={worst_shock:+6.1f}) '
                f'| z_drift={rec["final_z_drift"]:.3f} e_drift={rec["final_e_drift"]:.3f}',
                flush = True,
            )

    summary = {}
    print('\n--- Benchmark 2 Summary (mean +/- std over seeds) ---')
    for mode in modes:
        recs = results[mode]
        agg = {
            k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs])))
            for k in ('final_ret', 'best_ret', 'auc_ret', 'mean_shock', 'worst_shock', 'final_z_drift', 'final_e_drift')
        }
        summary[mode] = agg
        print(
            f'  {mode:11s} | final5={agg["final_ret"][0]:6.1f}+/-{agg["final_ret"][1]:4.1f} '
            f'| best={agg["best_ret"][0]:6.1f}+/-{agg["best_ret"][1]:4.1f} '
            f'| auc={agg["auc_ret"][0]:6.1f}+/-{agg["auc_ret"][1]:4.1f} '
            f'| wm_shock={agg["mean_shock"][0]:+5.1f}+/-{agg["mean_shock"][1]:3.1f} '
            f'| z_drift={agg["final_z_drift"][0]:.3f} e_drift={agg["final_e_drift"][0]:.3f}',
            flush = True,
        )

    return dict(results = results, summary = summary)

# =============================================================================
# Benchmark 3: Pure Online World-Model CEM Planning (train_cartpole.py control)
# =============================================================================

def run_cartpole_cem_benchmark(
    seeds: list[int],
    device: torch.device,
    *,
    num_episodes: int = 20,
    random_action_eps: int = 10,
    num_envs: int = 6,
    max_timesteps: int = 200,
    anchor_weight: float = 0.3,
) -> dict:
    print('\n' + '=' * 84)
    print('BENCHMARK 3: Pure Online WM CEM Planning Control (train_cartpole.py setup)')
    print('=' * 84, flush = True)

    modes = ('unanchored', 'anchored')
    results = {m: [] for m in modes}

    def make_fitness(gamma = 0.99, bootstrap_value_weight = 0.1):
        def fitness_fn(pred_next_encoded_states, encoded_goal, pred_rewards, pred_discounts, pred_values, discount_factor = None):
            dist_cost = F.smooth_l1_loss(pred_next_encoded_states, encoded_goal.expand_as(pred_next_encoded_states), reduction = 'none')
            ret = rollout_return(pred_rewards = pred_rewards, pred_discounts = pred_discounts, pred_values = pred_values, discount_factor = default(discount_factor, gamma))
            return -dist_cost.sum(dim = (-2, -1)) + bootstrap_value_weight * ret
        return fitness_fn

    for seed in seeds:
        # collect fixed probe snippets for measuring drift
        probe_env = BatchedEnv([70_000 + seed * 100 + i for i in range(8)], max_episode_steps = max_timesteps)
        p_s_list, p_a_list = [], []
        obs, _ = probe_env.reset()
        p_s_list.append(torch.from_numpy(obs.copy()))
        for _ in range(12):
            act = probe_env.action_space.sample()
            p_a_list.append(torch.from_numpy(act.copy()))
            obs, _, _, _, _ = probe_env.step(act)
            p_s_list.append(torch.from_numpy(obs.copy()))
        probe_env.close()
        probe_s = stack(p_s_list, dim = 1)[:, :4]
        probe_a = stack(p_a_list, dim = 1)[:, :3]

        for mode in modes:
            seed_everything(seed)
            env = BatchedEnv([(i // 1) * 1000 + seed for i in range(num_envs)], max_episode_steps = max_timesteps)
            wm = Agent(
                state_encoder = MLP(4, 128, 32),
                action_encoder = MLP(1, 128, 32),
                model = Transformer(dim = 32, depth = 2, causal = True),
                dim_action = 1,
                continuous_actions = True,
                transition_action_space = 'raw',
                state_linear_rnn_depth = 1,
                action_linear_rnn_depth = 1,
                value_loss_weight = 1.0,
                discount_factor = 0.99,
                reg_next_state_weight = 0.1,
                reg_loss_kwargs = dict(num_slices = 128),
                transition_horizon = 8,
                transition_lookahead = 3,
                add_reflexive_actor = True,
            ).to(device)
            opt = Adam(wm.parameters(), lr = 3e-3)

            anchor = WorldModelAnchor(
                anchor_weight = anchor_weight,
                encoded_weight = 1.0,
                latent_weight = 1.0,
                batch_size = 16,
                max_anchors = 192,
                mastered_frac = 0.5,
                selection = 'diverse',
                anchor_every = 1,
            ) if mode == 'anchored' else None

            buffer = None
            tmp_dir = tempfile.mkdtemp(prefix = f'xjepa-anchor-cem-{mode}-s{seed}-')
            buf_folder = os.path.join(tmp_dir, 'mem')
            ep_means, plan_means = [], []
            ref_e = ref_z = None
            train_ms = []

            for ep in range(1, num_episodes + 1):
                is_rand = ep <= random_action_eps
                wm.eval()
                exp = wm.interact_with_environment(
                    env = env,
                    max_steps = max_timesteps,
                    goal_state = None if is_rand else torch.zeros((1, 4), device = device),
                    fitness_fn = None if is_rand else make_fitness(),
                    action_fn = (lambda env: env.action_space.sample()) if is_rand else None,
                    horizon = 8, pop_size = 256, generations = 6, elite_frac = 0.1, commit_k_steps = 1,
                )
                r_mean = float(exp.cumulative_rewards.mean().item())
                ep_means.append(r_mean)
                if not is_rand:
                    plan_means.append(r_mean)

                buffer = store_experience_in_replay_buffer(
                    exp, max_episodes = 200, max_timesteps = max_timesteps + 1,
                    folder = buf_folder, buffer = buffer, overwrite = (ep == 1),
                )

                # train WM epoch (identical to train_cartpole.py)
                dl = buffer.dataloader(
                    batch_size = 32, shuffle = True, n_steps = 64, return_indices = True,
                    sequence_fields = ('states', 'actions', 'returns', 'rewards', 'dones'),
                    fieldname_map = dict(seq_states = 'states', seq_actions = 'actions', seq_returns = 'returns', seq_rewards = 'rewards', seq_dones = 'dones'),
                )
                dl_iter = iter(dl)
                wm.train()
                t0 = time.perf_counter()
                total_batches = 18
                for step in range(total_batches):
                    try:
                        batch = next(dl_iter)
                    except StopIteration:
                        dl_iter = iter(dl)
                        batch = next(dl_iter)
                    batch = tree_map_tensor_to_device(batch, device)
                    lens = batch.get('n_step_lens', batch['episode_len'])
                    if '_indices' in batch and 'episode_len' in batch:
                        lens = torch.minimum(lens, (batch['episode_len'] - batch['_indices'][:, 1]).clamp(min = 0))

                    wm_loss, _ = wm(
                        batch['states'], batch['actions'],
                        lens = lens, returns = batch['returns'], rewards = batch['rewards'], dones = batch['dones'],
                        n_step = 8, behavior_clone = True,
                    )
                    anc_loss = anchor.loss(wm, step = step) if exists(anchor) else wm.zero
                    ((wm_loss + anc_loss) / 2.0).backward()

                    if divisible_by(step + 1, 2) or (step + 1) == total_batches:
                        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                        opt.step(); opt.zero_grad(); wm.update()

                if device.type == 'mps':
                    torch.mps.synchronize()
                train_ms.append((time.perf_counter() - t0) / total_batches * 1000.0)

                # right after random warmup finishes: snapshot probes & plant initial anchors
                if ep == random_action_eps:
                    with torch.no_grad(), temp_eval(wm):
                        ref_e, ref_z = encode_wm_pair(wm, probe_s.to(device), probe_a.to(device), use_ema = True)
                    if exists(anchor):
                        cand_dl = buffer.dataloader(
                            batch_size = min(128, buffer.num_episodes), shuffle = True, n_steps = 4, return_indices = True,
                            sequence_fields = ('states', 'actions'),
                            fieldname_map = dict(seq_states = 'states', seq_actions = 'actions'),
                        )
                        cb = next(iter(cand_dl))
                        clens = cb.get('n_step_lens', cb['episode_len'])
                        if '_indices' in cb and 'episode_len' in cb:
                            clens = torch.minimum(clens, (cb['episode_len'] - cb['_indices'][:, 1]).clamp(min = 0))
                        valid = clens >= 4
                        if valid.any():
                            anchor.update_anchors(wm, cb['states'][valid], cb['actions'][valid, :3], num = 48, reset = True, sync_ema = True)
                elif exists(anchor) and ep > random_action_eps and divisible_by(ep - random_action_eps, 4):
                    cand_dl = buffer.dataloader(
                        batch_size = min(128, buffer.num_episodes), shuffle = True, n_steps = 4, return_indices = True,
                        sequence_fields = ('states', 'actions'),
                        fieldname_map = dict(seq_states = 'states', seq_actions = 'actions'),
                    )
                    cb = next(iter(cand_dl))
                    clens = cb.get('n_step_lens', cb['episode_len'])
                    if '_indices' in cb and 'episode_len' in cb:
                        clens = torch.minimum(clens, (cb['episode_len'] - cb['_indices'][:, 1]).clamp(min = 0))
                    valid = clens >= 4
                    if valid.any():
                        anchor.update_anchors(wm, cb['states'][valid], cb['actions'][valid, :3], num = 24, reset = False)

            with torch.no_grad(), temp_eval(wm):
                cur_e, cur_z = encode_wm_pair(wm, probe_s.to(device), probe_a.to(device), use_ema = True)
            z_d = compute_drift_metrics(ref_z, cur_z)['raw_drift']
            e_d = compute_drift_metrics(ref_e, cur_e)['raw_drift']

            # also evaluate the distilled ReflexiveActor standalone
            actor_exp = wm.interact_with_environment(env = env, max_steps = max_timesteps, actor_module = 'reflexive', actor_temperature = 0.0)
            actor_ret = float(actor_exp.cumulative_rewards.mean().item())
            env.close()
            shutil.rmtree(tmp_dir, ignore_errors = True)

            rec = dict(
                seed = seed,
                plan_mean = float(np.mean(plan_means)),
                plan_last3 = float(np.mean(plan_means[-3:])),
                plan_max = float(np.max(plan_means)),
                actor_ret = actor_ret,
                z_drift = z_d,
                e_drift = e_d,
                ms_per_step = float(np.mean(train_ms)),
                plan_curve = plan_means,
            )
            results[mode].append(rec)
            print(
                f'  [seed {seed}] {mode:11s} | plan_mean={rec["plan_mean"]:6.1f} last3={rec["plan_last3"]:6.1f} max={rec["plan_max"]:6.1f} '
                f'| actor={actor_ret:5.1f} | z_drift={z_d:.3f} e_drift={e_d:.3f} | {rec["ms_per_step"]:5.1f}ms',
                flush = True,
            )

    summary = {}
    print('\n--- Benchmark 3 Summary (mean +/- std over seeds) ---')
    for mode in modes:
        recs = results[mode]
        agg = {
            k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs])))
            for k in ('plan_mean', 'plan_last3', 'plan_max', 'actor_ret', 'z_drift', 'e_drift', 'ms_per_step')
        }
        summary[mode] = agg
        print(
            f'  {mode:11s} | plan_mean={agg["plan_mean"][0]:6.1f}+/-{agg["plan_mean"][1]:4.1f} '
            f'| last3={agg["plan_last3"][0]:6.1f}+/-{agg["plan_last3"][1]:4.1f} '
            f'| actor={agg["actor_ret"][0]:5.1f}+/-{agg["actor_ret"][1]:4.1f} '
            f'| z_drift={agg["z_drift"][0]:.3f} e_drift={agg["e_drift"][0]:.3f} | {agg["ms_per_step"][0]:5.1f}ms',
            flush = True,
        )

    return dict(results = results, summary = summary)

# =============================================================================
# Pure-PIL Diagnostic Summary Figure
# =============================================================================

PALETTE = dict(
    bg = (255, 255, 255),
    panel = (248, 250, 252),
    grid = (226, 232, 240),
    ink = (15, 23, 42),
    muted = (100, 116, 139),
    unanchored = (220, 58, 58),
    ema_self_1line = (168, 85, 247),
    frozen_encoder = (234, 140, 25),
    anchored = (26, 115, 232),
    anchored_lazy4 = (2, 132, 199),
    anc_static = (100, 116, 139),
    anc_encoded_only = (139, 92, 246),
    anc_latent_only = (16, 163, 127),
    anc_single_step = (236, 72, 153),
    anc_random = (14, 165, 233),
)

def draw_bar_panel(title: str, labels: list[str], means: list[float], stds: list[float], colors: list[tuple], *, y_max: float | None = None, y_min: float = 0.0, fmt: str = '{:.2f}', size = (430, 270)) -> Image.Image:
    w, h = size
    img = Image.new('RGB', (w, h), PALETTE['bg'])
    d = ImageDraw.Draw(img)
    d.rectangle([1, 1, w - 2, h - 2], outline = PALETTE['grid'], width = 1)
    d.text((12, 8), title, fill = PALETTE['ink'])

    ml, mr, mt, mb = 44, 14, 34, 52
    pw, ph = w - ml - mr, h - mt - mb
    d.rectangle([ml, mt, ml + pw, mt + ph], fill = PALETTE['panel'], outline = PALETTE['grid'])

    hi = default(y_max, max([m + s for m, s in zip(means, stds)] + [1e-3]) * 1.18)
    lo = min(y_min, min(means) * 1.1 if min(means) < 0 else y_min)
    span = max(hi - lo, 1e-6)

    def to_y(v):
        return int(mt + ph - ((v - lo) / span) * ph)

    for k in range(5):
        val = lo + span * k / 4.0
        yy = to_y(val)
        d.line([(ml, yy), (ml + pw, yy)], fill = PALETTE['grid'], width = 1)
        d.text((4, yy - 5), f'{val:.2g}', fill = PALETTE['muted'])

    y0 = to_y(max(lo, min(hi, 0.0)))
    n = len(labels)
    slot = pw / max(n, 1)
    bw = max(12, int(slot * 0.56))

    for i, (lbl, m, s, col) in enumerate(zip(labels, means, stds, colors)):
        cx = int(ml + (i + 0.5) * slot)
        ym = to_y(max(lo, min(hi, m)))
        top, bot = min(ym, y0), max(ym, y0)
        d.rectangle([cx - bw // 2, top, cx + bw // 2, bot], fill = col)
        if s > 0:
            y_hi, y_lo = to_y(min(hi, m + s)), to_y(max(lo, m - s))
            d.line([(cx, y_hi), (cx, y_lo)], fill = PALETTE['ink'], width = 2)
            d.line([(cx - 4, y_hi), (cx + 4, y_hi)], fill = PALETTE['ink'], width = 1)
            d.line([(cx - 4, y_lo), (cx + 4, y_lo)], fill = PALETTE['ink'], width = 1)
        d.text((cx - 16, max(mt + 2, top - 13)), fmt.format(m), fill = PALETTE['ink'])
        short = lbl.replace('anc_', '').replace('frozen_encoder', 'frozen').replace('unanchored', 'unanc')
        d.text((cx - min(24, len(short) * 3), mt + ph + 8 + (i % 2) * 14), short[:10], fill = PALETTE['ink'])

    return img

def draw_curve_panel(title: str, series: dict[str, list[list[float]]], xlabel: str, *, y_min: float | None = None, y_max: float | None = None, size = (430, 270)) -> Image.Image:
    w, h = size
    img = Image.new('RGB', (w, h), PALETTE['bg'])
    d = ImageDraw.Draw(img)
    d.rectangle([1, 1, w - 2, h - 2], outline = PALETTE['grid'], width = 1)
    d.text((12, 8), title, fill = PALETTE['ink'])

    ml, mr, mt, mb = 46, 14, 34, 38
    pw, ph = w - ml - mr, h - mt - mb
    d.rectangle([ml, mt, ml + pw, mt + ph], fill = PALETTE['panel'], outline = PALETTE['grid'])

    all_vals = [v for runs in series.values() for run in runs for v in run]
    lo = default(y_min, min(all_vals) * 0.95 if all_vals else 0.0)
    hi = default(y_max, max(all_vals) * 1.08 if all_vals else 1.0)
    span = max(hi - lo, 1e-6)

    for k in range(5):
        val = lo + span * k / 4.0
        yy = int(mt + ph - (val - lo) / span * ph)
        d.line([(ml, yy), (ml + pw, yy)], fill = PALETTE['grid'], width = 1)
        d.text((4, yy - 5), f'{val:.0f}' if span > 10 else f'{val:.2f}', fill = PALETTE['muted'])

    lx = ml + 8
    for name, runs in series.items():
        col = PALETTE.get(name, PALETTE['ink'])
        arr = np.asarray(runs, dtype = np.float64)
        mean, std = arr.mean(axis = 0), arr.std(axis = 0)
        T = len(mean)
        pts = [(int(ml + t / max(T - 1, 1) * pw), int(mt + ph - (mean[t] - lo) / span * ph)) for t in range(T)]
        # faint individual seed traces
        for run in arr:
            rpts = [(int(ml + t / max(T - 1, 1) * pw), int(mt + ph - (run[t] - lo) / span * ph)) for t in range(T)]
            faint = tuple(int(0.65 * 248 + 0.35 * c) for c in col)
            if len(rpts) >= 2:
                d.line(rpts, fill = faint, width = 1)
        if len(pts) >= 2:
            d.line(pts, fill = col, width = 3)
        d.rectangle([lx, mt + 6, lx + 10, mt + 14], fill = col)
        d.text((lx + 14, mt + 4), name, fill = PALETTE['ink'])
        lx += 14 + len(name) * 7 + 16

    d.text((ml + pw // 2 - len(xlabel) * 3, h - 18), xlabel, fill = PALETTE['muted'])
    return img

def save_summary_figure(out: dict, path: str):
    panels = []

    if 'usf_continual_maze' in out:
        s = out['usf_continual_maze']['summary']
        order = [k for k in ('unanchored', 'ema_self_1line', 'frozen_encoder', 'anchored', 'anchored_lazy4', 'anc_static', 'anc_encoded_only', 'anc_latent_only', 'anc_single_step', 'anc_random') if k in s]
        cols = [PALETTE.get(k, PALETTE['ink']) for k in order]
        panels.append(draw_bar_panel(
            '1A. Continual USF: Held-out Z & Psi Drift (Z lower=better)',
            order, [s[k]['z_raw_drift'][0] for k in order], [s[k]['z_raw_drift'][1] for k in order], cols, fmt = '{:.2f}',
        ))
        panels.append(draw_bar_panel(
            '1B. Continual USF: Frozen Task-A Q-Corr (gamma=0.95)',
            order, [s[k]['froz_usf_q'][0] for k in order], [s[k]['froz_usf_q'][1] for k in order], cols, y_min = -0.3, y_max = 1.05, fmt = '{:+.2f}',
        ))
        panels.append(draw_bar_panel(
            '1C. Continual USF: Frozen Task-A 1-Step USF Return',
            order, [s[k]['froz_usf_1step'][0] for k in order], [s[k]['froz_usf_1step'][1] for k in order], cols, fmt = '{:+.1f}',
        ))
        panels.append(draw_bar_panel(
            '1D. Accretion Test: Frozen Stage-2 Task-B Q-Corr (after S3)',
            order, [s[k]['frozB_usf_q'][0] for k in order], [s[k]['frozB_usf_q'][1] for k in order], cols, y_min = -0.3, y_max = 1.05, fmt = '{:+.2f}',
        ))

    if 'usf_stationary_maze' in out:
        s = out['usf_stationary_maze']['summary']
        order = [k for k in ('unanchored', 'ema_self_1line', 'frozen_encoder', 'anchored', 'anchored_lazy4') if k in s]
        cols = [PALETTE.get(k, PALETTE['ink']) for k in order]
        panels.append(draw_bar_panel(
            '2A. Stationary USF: Fresh Q-Corr (gamma=0.97, 4 tasks)',
            order, [s[k]['fresh_q97'][0] for k in order], [s[k]['fresh_q97'][1] for k in order], cols, y_min = 0.0, y_max = 1.05, fmt = '{:.3f}',
        ))
        panels.append(draw_bar_panel(
            '2B. Stationary USF: Frozen Mid-w 1-Step Return (4 tasks)',
            order, [s[k]['ret_1step_froz'][0] for k in order], [s[k]['ret_1step_froz'][1] for k in order], cols, fmt = '{:+.1f}',
        ))

    if 'usf_online_lunar' in out:
        r = out['usf_online_lunar']['per_mode']
        panels.append(draw_curve_panel(
            '3A. Online LunarLander USF: Planning Episode Return',
            {m: [x['ep_rewards'] for x in r[m]] for m in ('unanchored', 'frozen_encoder', 'anchored') if m in r},
            'Planning Episode',
        ))
        panels.append(draw_curve_panel(
            '3B. Online LunarLander USF: Held-out Z Drift',
            {m: [x['z_drift_curve'] for x in r[m]] for m in ('unanchored', 'frozen_encoder', 'anchored') if m in r},
            'Planning Episode', y_min = 0.0,
        ))

    if 'online_ppo_wm' in out:
        r = out['online_ppo_wm']['results']
        panels.append(draw_curve_panel(
            '4A. Online WM + PPO: Eval Return (post-WM update)',
            {m: [x['curve_after'] for x in r[m]] for m in ('unanchored', 'anchored')},
            'Training Round', y_min = 0.0, y_max = 210.0,
        ))
        panels.append(draw_curve_panel(
            '4B. Online WM + PPO: Held-out Z Coordinate Drift',
            {m: [x['z_drifts'] for x in r[m]] for m in ('unanchored', 'anchored')},
            'Training Round', y_min = 0.0,
        ))

    if 'cartpole_cem' in out:
        r = out['cartpole_cem']['results']
        panels.append(draw_curve_panel(
            '5A. Pure WM CEM Planning: Episode Return',
            {m: [x['plan_curve'] for x in r[m]] for m in ('unanchored', 'anchored')},
            'Planning Episode', y_min = 0.0, y_max = 210.0,
        ))
        s = out['cartpole_cem']['summary']
        panels.append(draw_bar_panel(
            '5B. Pure WM CEM: Z Drift & Distilled Actor Return',
            ['unanc_drift', 'anc_drift', 'unanc_act/100', 'anc_act/100'],
            [s['unanchored']['z_drift'][0], s['anchored']['z_drift'][0], s['unanchored']['actor_ret'][0] / 100.0, s['anchored']['actor_ret'][0] / 100.0],
            [s['unanchored']['z_drift'][1], s['anchored']['z_drift'][1], s['unanchored']['actor_ret'][1] / 100.0, s['anchored']['actor_ret'][1] / 100.0],
            [PALETTE['unanchored'], PALETTE['anchored'], PALETTE['unanchored'], PALETTE['anchored']],
            fmt = '{:.2f}',
        ))

    if not panels:
        return

    cols_n = 2
    rows_n = math.ceil(len(panels) / cols_n)
    pw, ph = panels[0].size
    pad, header = 14, 30
    canvas = Image.new('RGB', (cols_n * pw + (cols_n + 1) * pad, rows_n * ph + (rows_n + 1) * pad + header), PALETTE['bg'])
    ImageDraw.Draw(canvas).text((pad, 8), 'x-jepa Accretive World-Model Anchoring Evaluation (USF Focus)', fill = PALETTE['ink'])
    for i, p in enumerate(panels):
        row, col = divmod(i, cols_n)
        canvas.paste(p, (pad + col * (pw + pad), header + pad + row * (ph + pad)))
    canvas.save(path)
    print(f'\nsaved summary figure -> {path}', flush = True)

# main

def main(
    benchmark: str = 'usf', # 'usf' | 'all' | 'usf_continual_maze' | 'usf_stationary_maze' | 'usf_online_lunar' | 'online_ppo_wm' | 'cartpole_cem'
    seeds = '0,1,2',
    lunar_seeds = None,
    ppo_seeds = None,
    anchor_weight: float = 2.0,
    lunar_anchor_weight: float = 2.0,
    ppo_anchor_weight: float = 2.0,
    cem_anchor_weight: float = 1.0,
    run_ablations: bool = True,
    figure_path: str = './anchored-wm-results.png',
    json_path: str = './anchored-wm-results.json',
    cpu: bool = False,
):
    t0 = time.time()
    device = Accelerator(cpu = cpu).device
    seed_list = parse_seeds(seeds)
    lunar_seed_list = parse_seeds(lunar_seeds) if exists(lunar_seeds) else seed_list
    ppo_seed_list = parse_seeds(ppo_seeds) if exists(ppo_seeds) else seed_list
    print(f'[x-jepa anchored WM] device={device} | benchmark={benchmark} | seeds={seed_list}', flush = True)

    out = {}
    if benchmark in ('usf', 'all', 'usf_continual_maze', 'continual_maze'):
        out['usf_continual_maze'] = run_continual_maze_benchmark(
            seed_list, device, anchor_weight = anchor_weight, run_ablations = run_ablations,
        )

    if benchmark in ('usf', 'all', 'usf_stationary_maze'):
        out['usf_stationary_maze'] = run_usf_stationary_maze_benchmark(
            seed_list, device, anchor_weight = anchor_weight,
        )

    if benchmark in ('usf', 'all', 'usf_online_lunar'):
        out['usf_online_lunar'] = run_usf_online_lunar_benchmark(
            lunar_seed_list, device, anchor_weight = lunar_anchor_weight,
        )

    if benchmark in ('all', 'online_ppo_wm'):
        out['online_ppo_wm'] = run_online_ppo_wm_benchmark(
            ppo_seed_list, device, anchor_weight = ppo_anchor_weight,
        )

    if benchmark in ('all', 'cartpole_cem'):
        out['cartpole_cem'] = run_cartpole_cem_benchmark(
            seed_list, device, anchor_weight = cem_anchor_weight,
        )

    if exists(figure_path):
        save_summary_figure(out, figure_path)

    if exists(json_path):
        with open(json_path, 'w') as f:
            json.dump(out, f, indent = 2)
        print(f'saved raw metrics -> {json_path}', flush = True)

    print(f'\nall done in {time.time() - t0:.1f}s!', flush = True)

if __name__ == '__main__':
    fire.Fire(main)
