# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "einops>=0.8.0",
#     "einx>=0.3.0",
#     "fire",
#     "pillow",
#     "torch>=2.4",
# ]
# ///
#
# toy validation of hyperspherical CRL subgoal planning + Universal Successor Features (USF)
# on a 2D Circulation Maze (central pillar + one-way top/bottom currents).
# one reward-free x-jepa Agent + hyperspherical CRL critic runs four zero-shot validations:
#   1. CRL C-SLERP planning   2. USF multi-task control   3. USF gamma flip   4. USF -> CRL synergy

from __future__ import annotations

import math
import os
import time
from typing import NamedTuple

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import fire
import numpy as np
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from accelerate import Accelerator
import einx
from einops import rearrange
from x_mlps_pytorch import MLP

from x_jepa import Agent, FIFOBuffer, SubgoalProposal, l2norm
from x_jepa.x_jepa import Transformer, calc_returns
from x_jepa.utils import exists, default, divisible_by

# data structures

class GridCache(NamedTuple):
    embeds: torch.Tensor
    valid_xy: np.ndarray
    valid_embeds: torch.Tensor

class TraceStep(NamedTuple):
    step: int
    pos: np.ndarray
    state_emb: np.ndarray
    waypoints_xy: np.ndarray
    waypoints_emb: np.ndarray
    scores: np.ndarray
    selected_index: int
    imagined_xy: np.ndarray

class RolloutResult(NamedTuple):
    traj: np.ndarray
    reached: bool = False
    reach_step: int = 0
    final_dist: float = 0.
    total_reward: float = 0.
    trace: tuple[TraceStep, ...] = ()

# helpers

def pearson_corr(a, b):
    a, b = a.reshape(-1), b.reshape(-1)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-8))

def gaussian_bump(xy, center, sigma):
    return (-0.5 * ((xy[..., 0] - center[0]) ** 2 + (xy[..., 1] - center[1]) ** 2) / (sigma ** 2)).exp()

def centered_rewards(reward_fn, states, ref):
    rewards = reward_fn(states[..., :2]).to(ref)
    return rewards - rewards.mean()

def step_label(entry: TraceStep):
    k, sel = len(entry.waypoints_xy) - 1, entry.selected_index
    name = 'GOAL' if sel == k else f'w{sel + 1}'
    return f't={entry.step:2d} | K={k} {name} ({entry.scores[sel]:+.2f})'

def recent_context(state_hist, action_hist, device, max_ctx = 8):
    k = min(len(state_hist), max_ctx)
    states = torch.stack(state_hist[-k:]).unsqueeze(0)
    actions = torch.stack(action_hist[-(k - 1):]).unsqueeze(0) if k > 1 else torch.empty((1, 0, 2), device = device)
    return states, actions

# environment

class CirculationMaze:
    wall_x, wall_y, corridor_x = (0.42, 0.58), (0.24, 0.76), (0.30, 0.70)
    friction, accel, max_speed, corridor_drift = 0.50, 0.032, 0.055, 0.072
    margin, substeps = 0.02, 4

    def __init__(self, max_episode_steps = 80, seed = 0):
        self.max_episode_steps = max_episode_steps
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4, dtype = np.float32)
        self.steps = 0

    def in_wall(self, x, y, pad = 0.):
        return (self.wall_x[0] - pad <= x <= self.wall_x[1] + pad) and (self.wall_y[0] - pad <= y <= self.wall_y[1] + pad)

    def drift_x(self, x, y):
        if not (self.corridor_x[0] <= x <= self.corridor_x[1]):
            return 0.
        if y > self.wall_y[1]:
            return self.corridor_drift
        if y < self.wall_y[0]:
            return -self.corridor_drift
        return 0.

    def sample_valid_pos(self):
        while True:
            x, y = self.rng.uniform(self.margin, 1. - self.margin, size = 2)
            if not self.in_wall(float(x), float(y), pad = self.margin):
                return float(x), float(y)

    def make_state(self, x, y, vx = 0., vy = 0.):
        return np.array([x, y, vx / self.max_speed, vy / self.max_speed], dtype = np.float32)

    def reset(self, seed = None, start = None):
        if exists(seed):
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        sx, sy = start if exists(start) else self.sample_valid_pos()
        self.state = self.make_state(sx, sy)
        return self.state.copy()

    def step(self, action):
        act = np.clip(np.asarray(action, dtype = np.float32).reshape(2), -1., 1.)
        x, y = float(self.state[0]), float(self.state[1])
        vx = float(self.state[2]) * self.max_speed * self.friction + float(act[0]) * self.accel
        vy = float(self.state[3]) * self.max_speed * self.friction + float(act[1]) * self.accel

        speed = math.hypot(vx, vy)
        if speed > self.max_speed:
            vx *= self.max_speed / speed
            vy *= self.max_speed / speed

        (wx0, wx1), (wy0, wy1), m = self.wall_x, self.wall_y, self.margin
        for _ in range(self.substeps):
            nx = x + (vx + self.drift_x(x, y)) / self.substeps
            ny = y + vy / self.substeps
            if not (m <= nx <= 1. - m):
                nx, vx = float(np.clip(nx, m, 1. - m)), 0.
            if not (m <= ny <= 1. - m):
                ny, vy = float(np.clip(ny, m, 1. - m)), 0.
            if wx0 <= nx <= wx1 and wy0 <= ny <= wy1:
                dx0, dx1, dy0, dy1 = nx - wx0, wx1 - nx, ny - wy0, wy1 - ny
                if min(dx0, dx1) < min(dy0, dy1):
                    nx, vx = (wx0 - 1e-4, min(vx, 0.)) if dx0 < dx1 else (wx1 + 1e-4, max(vx, 0.))
                else:
                    ny, vy = (wy0 - 1e-4, min(vy, 0.)) if dy0 < dy1 else (wy1 + 1e-4, max(vy, 0.))
            x, y = nx, ny

        self.state = self.make_state(x, y, vx, vy)
        self.steps += 1
        return self.state.copy()

# exploratory data & unseen rewards

def collect_exploratory_trajectories(env, num_episodes = 320, ep_len = 64, seed = 0):
    rng = np.random.default_rng(seed)
    states = np.zeros((num_episodes, ep_len + 1, 4), dtype = np.float32)
    actions = np.zeros((num_episodes, ep_len, 2), dtype = np.float32)
    top_x, bot_x, cells = 0, 0, set()

    for ep in range(num_episodes):
        obs = env.reset(seed = int(rng.integers(0, 10_000_000)))
        states[ep, 0] = obs
        hold, act, prev_x = 0, np.zeros(2, dtype = np.float32), obs[0]

        for t in range(ep_len):
            if hold <= 0:
                hold = int(rng.integers(4, 12))
                angle = float(rng.uniform(0., 2. * math.pi))
                mag = float(rng.uniform(0.75, 1.) if rng.random() < 0.7 else rng.uniform(0., 0.7))
                act = np.array([mag * math.cos(angle), mag * math.sin(angle)], dtype = np.float32)

            step_act = np.clip(act + rng.normal(0., 0.12, size = 2).astype(np.float32), -1., 1.)
            obs = env.step(step_act)
            actions[ep, t], states[ep, t + 1] = step_act, obs
            hold -= 1

            cells.add((min(int(obs[0] * 20), 19), min(int(obs[1] * 20), 19)))
            top_x += int(prev_x < 0.5 <= obs[0] and obs[1] > env.wall_y[1])
            bot_x += int(prev_x > 0.5 >= obs[0] and obs[1] < env.wall_y[0])
            prev_x = obs[0]

    return torch.from_numpy(states), torch.from_numpy(actions), dict(coverage = len(cells) / 400., top_crossings = top_x, bot_crossings = bot_x)

TEST_REWARD_TASKS = {
    'top_right_beacon':    lambda xy: 2.0 * gaussian_bump(xy, (0.82, 0.85), 0.16),
    'bot_left_beacon':     lambda xy: 2.0 * gaussian_bump(xy, (0.18, 0.15), 0.16),
    'right_bot_avoid_top': lambda xy: 2.5 * gaussian_bump(xy, (0.82, 0.22), 0.16) - 2.0 * gaussian_bump(xy, (0.82, 0.82), 0.16),
    'left_center_beacon':  lambda xy: 2.0 * gaussian_bump(xy, (0.18, 0.50), 0.16) - 1.0 * gaussian_bump(xy, (0.82, 0.50), 0.20),
}

def horizon_tradeoff_reward(xy):
    return 2.5 * gaussian_bump(xy, (0.18, 0.20), 0.16) + 10.0 * gaussian_bump(xy, (0.82, 0.62), 0.18)

# world model & usf helpers

def make_usf_fitness(task_w, gamma):
    # exact H-step rollout + infinite-horizon USF bootstrap without double-counting
    def fitness_fn(state_latents, pred_state_latents, actions, usf, discount_factor = None):
        disc = float(default(discount_factor, gamma))
        horizon, w = actions.shape[2], task_w.to(state_latents)

        if horizon == 1:
            return usf.q(state_latents, actions[:, :, 0], w, discount = disc, ema = True)

        q_term = (disc ** (horizon - 1)) * usf.q(pred_state_latents[:, :, -2], actions[:, :, -1], w, discount = disc, ema = True)
        if horizon == 2:
            return q_term

        inter = pred_state_latents[:, :, :-2]
        powers = disc ** torch.arange(1, horizon - 1, device = inter.device, dtype = inter.dtype)
        return (einx.dot('b p t d, d -> b p t', inter, w) * powers).sum(dim = -1) + q_term

    return fitness_fn

@torch.no_grad()
def encode_pos(wm, env, xy, device):
    return l2norm(wm.encode_states_noncontextual(torch.from_numpy(env.make_state(*xy)).unsqueeze(0).to(device)))[0]

@torch.no_grad()
def contextual_latent(wm, states, actions):
    tokens = wm.state_linear_rnn(wm.encode_states(wm.state_encoder, states)[0])
    if actions.shape[1] > 0:
        padded = F.pad(actions, (0, 0, 0, states.shape[1] - actions.shape[1]))
        action_tokens = wm.action_linear_rnn(wm.encode_actions(padded))
        tokens = rearrange([tokens, action_tokens], 'sa b n d -> b (n sa) d')
        return wm.to_state_latent(wm.get_world_model().model(tokens)[:, -2])
    return wm.to_state_latent(wm.get_world_model().model(tokens)[:, -1])

@torch.no_grad()
def encode_latents(wm, all_states, all_actions, device, batch_size = 64):
    wm.eval()
    return torch.cat([
        wm(all_states[i:i + batch_size].to(device), all_actions[i:i + batch_size].to(device), behavior_clone = False, return_outputs = True)[2]['state_latents_full']
        for i in range(0, len(all_states), batch_size)
    ])

@torch.no_grad()
def infer_task(wm, latents, all_states, reward_fn, ridge_lambda = 1e-2):
    rewards = centered_rewards(reward_fn, all_states, latents)
    task_w = wm.usf.infer_task(latents, rewards, ridge_lambda = ridge_lambda)
    pred = einx.dot('b n d, d -> b n', latents, task_w)
    r2 = float(1. - (rewards - pred).pow(2).mean() / rewards.var().clamp_min(1e-8))
    return task_w, r2, pearson_corr(pred, rewards)

@torch.no_grad()
def eval_usf_q_corr(wm, latents, all_actions, all_states, reward_fn, task_w, gamma):
    rewards = centered_rewards(reward_fn, all_states, latents)
    seq_len = all_actions.shape[1]
    returns = calc_returns(rewards[:, :seq_len], torch.zeros((len(rewards), seq_len), dtype = torch.bool, device = latents.device), rewards[:, seq_len], gamma)
    t_eval = min(20, seq_len)
    q_pred = wm.usf.q(latents[:, :t_eval], all_actions[:, :t_eval].to(latents.device), task_w, discount = gamma, ema = True)
    return pearson_corr(q_pred, returns[:, :t_eval])

@torch.no_grad()
def build_grid_cache(wm, env, device, res = 40):
    xx, yy = np.meshgrid(np.linspace(0., 1., res), np.linspace(1., 0., res))
    states = np.zeros((res * res, 4), dtype = np.float32)
    states[:, 0], states[:, 1] = xx.ravel(), yy.ravel()
    embeds = l2norm(wm.encode_states_noncontextual(torch.from_numpy(states).to(device), ema = True))
    m = env.margin
    valid = np.array([m <= x <= 1. - m and m <= y <= 1. - m and not env.in_wall(x, y, pad = 0.005) for x, y in states[:, :2]])
    return GridCache(embeds, states[valid, :2], embeds[valid])

@torch.no_grad()
def decode_xy(embeds, grid: GridCache, device):
    sims = einx.dot('k d, g d -> k g', l2norm(embeds.to(device)), grid.valid_embeds)
    return grid.valid_xy[sims.argmax(dim = -1).cpu().numpy()]

# closed-loop rollouts

def run_episode(env, start_xy, select_actions, max_steps, *, stop_fn = None, device = None):
    obs = env.reset(start = start_xy)
    traj = [obs[:2].copy()]
    state_hist, action_hist, queue = [torch.from_numpy(obs).to(device)], [], []

    for step in range(max_steps):
        if exists(stop_fn) and stop_fn(obs):
            return np.stack(traj), step, True
        if not queue:
            s_ctx, a_ctx = recent_context(state_hist, action_hist, device)
            queue = list(select_actions(step, obs, s_ctx, a_ctx))
        act = queue.pop(0)
        obs = env.step(act.cpu().numpy())
        action_hist.append(act)
        state_hist.append(torch.from_numpy(obs).to(device))
        traj.append(obs[:2].copy())

    return np.stack(traj), max_steps, exists(stop_fn) and stop_fn(obs)

@torch.no_grad()
def rollout_crl(
    wm, critic, env, start_xy, goal_xy, grid: GridCache,
    *, method = 'crl', max_steps = 95, goal_radius = 0.10, horizon = 6,
    pop_size = 192, generations = 4, commit_k_steps = 2,
    max_num_waypoints = 4, threshold = 0.25, reward_fn = None,
    record_trace = False, seed = 0, device = None
):
    wm.eval()
    torch.manual_seed(seed)
    device = default(device, wm.device)
    proposal = SubgoalProposal(method = method, max_num_waypoints = max_num_waypoints, waypoint_temperature = 0., entropy_weight = 0., threshold = threshold)
    planner = wm.crl_planner(critic, proposal)
    goal_tensor = torch.from_numpy(env.make_state(*goal_xy)).unsqueeze(0).to(device)
    trace = []

    def select_actions(step, obs, s_ctx, a_ctx):
        curr = torch.from_numpy(obs).unsqueeze(0).to(device)
        plan = planner.propose_subgoals(curr, goal_tensor)
        planned, pred_z = planner.plan_to_subgoal(s_ctx, a_ctx, plan.subgoal, horizon = horizon, pop_size = pop_size, generations = generations, return_pred_state_latents = True)

        if record_trace:
            curr_emb = planner.encode(curr)[0]
            z0 = contextual_latent(wm, s_ctx, a_ctx).unsqueeze(1)
            pred_emb = wm.get_world_model().to_next_encoded_state_pred((torch.cat((z0, pred_z[:, :-1]), dim = 1), planned))[0]
            trace.append(TraceStep(
                step, obs[:2].copy(), curr_emb.cpu().numpy(),
                decode_xy(plan.subgoals, grid, device), plan.subgoals.cpu().numpy(),
                critic.score(curr_emb, plan.subgoals).cpu().numpy(),
                default(plan.selected_index, 0), decode_xy(pred_emb, grid, device)
            ))

        return planned[0, :min(commit_k_steps, horizon)]

    stop_fn = (lambda obs: math.hypot(obs[0] - goal_xy[0], obs[1] - goal_xy[1]) <= goal_radius) if goal_radius > 0. else None
    traj, reach_step, reached = run_episode(env, start_xy, select_actions, max_steps, stop_fn = stop_fn, device = device)
    final_dist = math.hypot(float(traj[-1, 0]) - goal_xy[0], float(traj[-1, 1]) - goal_xy[1])
    total_reward = float(reward_fn(torch.from_numpy(traj[1:])).sum()) if exists(reward_fn) else 0.
    return RolloutResult(traj, reached, reach_step, final_dist, total_reward, tuple(trace))

@torch.no_grad()
def rollout_usf(
    wm, env, start_xy, reward_fn, task_w,
    *, gamma = 0.95, mode = 'wm_usf', max_steps = 60, horizon = 6,
    pop_size = 192, generations = 4, commit_k_steps = 2, seed = 0, device = None
):
    wm.eval()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = default(device, wm.device)
    fitness_fn = make_usf_fitness(task_w, gamma)

    cand_actions = None
    if mode == 'usf_1step':
        g1d = torch.linspace(-1., 1., 15, device = device)
        gx, gy = torch.meshgrid(g1d, g1d, indexing = 'ij')
        cand_actions = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim = -1).unsqueeze(0)

    def select_actions(step, obs, s_ctx, a_ctx):
        if mode == 'random':
            return [torch.from_numpy(rng.uniform(-1., 1., size = 2).astype(np.float32)).to(device)]
        if mode == 'usf_1step':
            scores = wm.usf.score_actions(contextual_latent(wm, s_ctx, a_ctx), cand_actions, task_w, discount = gamma, ema = True)
            return [cand_actions[0, int(scores[0].argmax())]]
        planned = wm.plan(s_ctx, a_ctx, fitness_fn = fitness_fn, horizon = horizon, pop_size = pop_size, generations = generations, discount_factor = gamma)
        return planned[0, :min(commit_k_steps, horizon)]

    traj, _, _ = run_episode(env, start_xy, select_actions, max_steps, device = device)
    return RolloutResult(traj = traj, total_reward = float(reward_fn(torch.from_numpy(traj[1:])).sum()))

# pure-PIL visualizations

PALETTE = dict(
    white = (255, 255, 255), ink = (15, 23, 42), border = (115, 125, 140),
    direct = (220, 50, 50), uniform = (235, 145, 30), crl = (30, 100, 230), purple = (147, 51, 234),
    wp = (56, 189, 248), goal = (34, 197, 94), sel = (250, 204, 21), sel_edge = (180, 83, 9),
    cem = (236, 72, 153), traj = (25, 55, 135), low_gamma = (235, 110, 20)
)

def tint(base, color, weight):
    return base * (1. - weight) + np.array(color, dtype = np.float32) * weight

def stack_grid(panels, cols, pad = 12, title = None):
    w, h = panels[0].size
    rows = math.ceil(len(panels) / cols)
    header = 26 if exists(title) else 0
    canvas = Image.new('RGB', (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad + header), PALETTE['white'])
    if exists(title):
        ImageDraw.Draw(canvas).text((pad, 7), title, fill = PALETTE['ink'])
    for idx, panel in enumerate(panels):
        row, col = divmod(idx, cols)
        canvas.paste(panel, (pad + col * (w + pad), header + pad + row * (h + pad)))
    return canvas

def frame_panel(draw, size, title = None):
    draw.rectangle([(0, 0), (size - 1, size - 1)], outline = PALETTE['border'], width = 2)
    if exists(title):
        draw.rectangle([(4, 4), (size - 4, 20)], fill = PALETTE['white'])
        draw.text((7, 6), title, fill = PALETTE['ink'])

def draw_line(draw, to_px, pts, color, width = 3, dashed = False):
    px = [to_px(x, y) for x, y in pts]
    if len(px) < 2:
        return
    if not dashed:
        draw.line(px, fill = color, width = width)
        return
    for (x0, y0), (x1, y1) in zip(px[:-1], px[1:]):
        n = max(int(math.hypot(x1 - x0, y1 - y0) // 10), 1)
        for i in range(n):
            t0, t1 = i / n, min((i + 0.6) / n, 1.)
            draw.line([(int(x0 + (x1 - x0) * t0), int(y0 + (y1 - y0) * t0)), (int(x0 + (x1 - x0) * t1), int(y0 + (y1 - y0) * t1))], fill = color, width = width)

def draw_dot(draw, to_px, xy, color, radius = 6, outline = (20, 20, 20)):
    px, py = to_px(xy[0], xy[1])
    draw.ellipse([(px - radius, py - radius), (px + radius, py + radius)], fill = color, outline = outline, width = 2)

def draw_waypoints(draw, to_px, waypoints, selected = None, label = False, radius = 5):
    for i, pt in enumerate(waypoints):
        is_goal = i == len(waypoints) - 1
        if exists(selected) and i == selected:
            draw_dot(draw, to_px, pt, PALETTE['sel'], radius = radius + 4, outline = PALETTE['sel_edge'])
        draw_dot(draw, to_px, pt, PALETTE['goal'] if is_goal else PALETTE['wp'], radius = 6 if is_goal else radius)
        if label:
            px, py = to_px(*pt)
            draw.text((px + 7, py - 6), 'G' if is_goal else f'w{i + 1}', fill = PALETTE['ink'])

def region_color(x, y, env):
    if env.corridor_x[0] <= x <= env.corridor_x[1]:
        if y > env.wall_y[1]:
            return (14, 165, 233)
        if y < env.wall_y[0]:
            return (217, 70, 239)
    return (96, 165, 250) if x < 0.5 else (167, 139, 250)

def render_arena(env, size = 300, reward_fn = None, field = None, title = None):
    bg = np.array([245., 248., 251.], dtype = np.float32)
    if exists(field):
        rgb = tint(bg, (56, 189, 200), 0.55 * np.clip((field + 0.4) / 1.2, 0., 1.)[..., None])
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((size, size), resample = Image.BILINEAR)
    elif exists(reward_fn):
        yy, xx = torch.meshgrid(torch.linspace(1., 0., size), torch.linspace(0., 1., size), indexing = 'ij')
        vals = reward_fn(torch.stack((xx, yy), dim = -1)).numpy()
        norm = np.clip(vals / max(float(np.abs(vals).max()), 1e-6), -1., 1.)
        rgb = tint(tint(bg, (46, 196, 110), 0.55 * np.clip(norm, 0., 1.)[..., None]), (225, 70, 70), 0.60 * np.clip(-norm, 0., 1.)[..., None])
        img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    else:
        img = Image.new('RGB', (size, size), tuple(int(c) for c in bg))

    draw = ImageDraw.Draw(img)
    to_px = lambda x, y: (int(round(float(x) * (size - 1))), int(round((1. - float(y)) * (size - 1))))
    for ax in (0.36, 0.50, 0.64):
        for y_pos, dx in ((0.88, 0.04), (0.12, -0.04)):
            p0, p1 = to_px(ax - dx, y_pos), to_px(ax + dx, y_pos)
            sgn = 1 if dx > 0 else -1
            draw.line([p0, p1], fill = (65, 115, 190), width = 2)
            draw.polygon([p1, (p1[0] - 5 * sgn, p1[1] - 3), (p1[0] - 5 * sgn, p1[1] + 3)], fill = (65, 115, 190))

    draw.rectangle([to_px(env.wall_x[0], env.wall_y[1]), to_px(env.wall_x[1], env.wall_y[0])], fill = (55, 65, 81), outline = (25, 35, 50), width = 2)
    frame_panel(draw, size, title = title)
    return img, draw, to_px

def draw_bl_br_panel(env, bl_br, size, title, show_wps = False):
    img, draw, to_px = render_arena(env, size, title = title)
    for key, width in (('direct', 3), ('uniform', 3), ('crl', 4)):
        draw_line(draw, to_px, bl_br[key].traj, PALETTE[key], width = width)
    if show_wps and bl_br['crl'].trace:
        for wp in bl_br['crl'].trace[0].waypoints_xy[:-1]:
            draw_dot(draw, to_px, wp, PALETTE['wp'], radius = 5)
    draw_dot(draw, to_px, (0.18, 0.14), PALETTE['white'])
    draw_dot(draw, to_px, (0.82, 0.14), PALETTE['goal'], radius = 7)
    return img

def draw_pca_ring(env, grid_xy, pca, entry: TraceStep, uniform_wps = None, traj_embs = None, size = 280, title = 'Hypersphere PCA'):
    mean, basis, scale, grid_2d = pca
    img = Image.new('RGB', (size, size), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    to_px = lambda u, v: (int(round((float(u) * 0.44 + 0.5) * (size - 1))), int(round((0.5 - float(v) * 0.44) * (size - 1))))
    proj = lambda arr: ((np.atleast_2d(arr) - mean) @ basis) / scale

    draw.ellipse([to_px(-0.95, 0.95), to_px(0.95, -0.95)], outline = (226, 232, 240), width = 1)
    for (x, y), (u, v) in zip(grid_xy, grid_2d):
        px, py = to_px(u, v)
        draw.ellipse([(px - 2, py - 2), (px + 2, py + 2)], fill = region_color(x, y, env))
    if exists(traj_embs) and len(traj_embs) >= 2:
        draw_line(draw, to_px, proj(traj_embs), PALETTE['traj'], width = 2)

    s_2d, wps_2d = proj(entry.state_emb)[0], proj(entry.waypoints_emb)
    draw_line(draw, to_px, [s_2d, wps_2d[-1]], PALETTE['direct'], width = 2, dashed = True)
    if exists(uniform_wps):
        draw_line(draw, to_px, np.vstack([s_2d[None], proj(uniform_wps)]), PALETTE['uniform'], width = 2, dashed = True)
    draw_line(draw, to_px, np.vstack([s_2d[None], wps_2d]), PALETTE['crl'], width = 3)
    draw_waypoints(draw, to_px, wps_2d, selected = entry.selected_index, radius = 4)
    draw_dot(draw, to_px, s_2d, PALETTE['white'], radius = 5)
    frame_panel(draw, size, title = title)
    return img

@torch.no_grad()
def draw_cslerp_frame(critic, env, traj, entry: TraceStep, grid: GridCache, size = 280, title = None):
    res = math.isqrt(len(grid.embeds))
    field = critic.score(torch.from_numpy(entry.state_emb).to(grid.embeds), grid.embeds).cpu().numpy().reshape(res, res)
    img, draw, to_px = render_arena(env, size, field = field, title = title)
    draw_line(draw, to_px, traj[:entry.step + 1], PALETTE['traj'], width = 3)
    draw_line(draw, to_px, np.vstack([entry.pos[None], entry.waypoints_xy]), (14, 116, 144), width = 2, dashed = True)
    draw_line(draw, to_px, np.vstack([entry.pos[None], entry.imagined_xy]), PALETTE['cem'], width = 3)
    draw_waypoints(draw, to_px, entry.waypoints_xy, selected = entry.selected_index, label = True)
    draw_dot(draw, to_px, entry.pos, PALETTE['white'])
    return img

def save_validation_figure(env, crl_res, gamma_res, syn_res, path = './crl-usf-validation.png'):
    size = 320
    p1 = draw_bl_br_panel(env, crl_res['BL->BR (upstream)'], size, '1. CRL BL->BR: Red=Dir Org=Unif Blu=CRL', show_wps = True)

    p2, d2, tp2 = render_arena(env, size, title = '2. CRL Asymmetry: Blu=L->R Purp=R->L')
    draw_line(d2, tp2, crl_res['L->R (wall)']['direct'].traj, (220, 120, 120), width = 2)
    draw_line(d2, tp2, crl_res['L->R (wall)']['crl'].traj, PALETTE['crl'], width = 4)
    draw_line(d2, tp2, crl_res['R->L (wall)']['crl'].traj, PALETTE['purple'], width = 4)
    draw_dot(d2, tp2, (0.18, 0.50), PALETTE['crl'])
    draw_dot(d2, tp2, (0.82, 0.50), PALETTE['purple'])

    p3, d3, tp3 = render_arena(env, size, reward_fn = horizon_tradeoff_reward, title = '3. USF Gamma Flip: Org=0.45 Blu=0.97')
    draw_line(d3, tp3, gamma_res['low'].traj, PALETTE['low_gamma'], width = 4)
    draw_line(d3, tp3, gamma_res['high'].traj, PALETTE['crl'], width = 4)
    draw_dot(d3, tp3, (0.18, 0.40), PALETTE['white'])
    draw_dot(d3, tp3, gamma_res['low'].traj[-1], PALETTE['low_gamma'])
    draw_dot(d3, tp3, gamma_res['high'].traj[-1], PALETTE['crl'])

    p4, d4, tp4 = render_arena(env, size, reward_fn = TEST_REWARD_TASKS['right_bot_avoid_top'], title = '4. USF->CRL: Red=Dir Org=USF Blu=USF+CRL')
    for key, col, width in (('usf_direct', PALETTE['direct'], 3), ('usf_only', PALETTE['uniform'], 3), ('usf_crl', PALETTE['crl'], 4)):
        draw_line(d4, tp4, syn_res[key].traj, col, width = width)
    draw_dot(d4, tp4, (0.18, 0.16), PALETTE['white'])
    draw_dot(d4, tp4, syn_res['inferred_goal'], PALETTE['sel'], radius = 7, outline = PALETTE['sel_edge'])

    stack_grid([p1, p2, p3, p4], cols = 2, pad = 14, title = 'x-jepa Validation: Hyperspherical CRL Planning + Universal Successor Features (USF)').save(path)

@torch.no_grad()
def save_cslerp_visuals(wm, critic, env, bl_br, grid: GridCache, png_path, gif_path, device = None, fps = 8):
    trace, traj = bl_br['crl'].trace, bl_br['crl'].traj
    if not trace:
        return

    device = default(device, wm.device)
    embeds_np = grid.valid_embeds.cpu().numpy()
    mean = embeds_np.mean(axis = 0, keepdims = True)
    basis = np.linalg.svd(embeds_np - mean, full_matrices = False)[2][:2].T
    proj = (embeds_np - mean) @ basis
    scale = max(float(np.abs(proj).max()), 1e-6) * 1.15
    pca = (mean, basis, scale, proj / scale)

    traj_embs = np.stack([entry.state_emb for entry in trace])
    uniform_wps = SubgoalProposal(method = 'uniform', num_waypoints = 3).propose(
        encode_pos(wm, env, (0.18, 0.14), device),
        encode_pos(wm, env, (0.82, 0.14), device)
    ).subgoals.cpu().numpy()

    size = 280
    if exists(png_path):
        snaps = [draw_cslerp_frame(critic, env, traj, trace[i], grid, size = size, title = step_label(trace[i])) for i in np.linspace(0, len(trace) - 1, 4, dtype = int).tolist()]
        pca_panel = draw_pca_ring(env, grid.valid_xy, pca, trace[0], uniform_wps = uniform_wps, traj_embs = traj_embs, size = size, title = 'Hypersphere PCA: Blu=CSLERP Red=Dir')
        outcome = draw_bl_br_panel(env, bl_br, size, 'Outcome: Red=Dir Org=Unif Blu=CRL')
        stack_grid([*snaps, pca_panel, outcome], cols = 3, title = 'C-SLERP Planning (BL->BR) | Teal=reachability Cyan=wps Gold=subgoal Magenta=CEM').save(png_path)

    if exists(gif_path):
        frames = [
            stack_grid([
                draw_cslerp_frame(critic, env, traj, entry, grid, size = size, title = '2D Arena: Waypoints + CEM'),
                draw_pca_ring(env, grid.valid_xy, pca, entry, uniform_wps = uniform_wps if i == 0 else None, traj_embs = traj_embs[:i + 1], size = size, title = 'Hypersphere S^(d-1) PCA')
            ], cols = 2, title = f'C-SLERP Live | {step_label(entry)}')
            for i, entry in enumerate(trace)
        ]
        frames.extend([frames[-1]] * 10)
        frames[0].save(gif_path, save_all = True, append_images = frames[1:], duration = int(1000 / fps), loop = 0)

# training & validations

def train_model(wm, crl, optimizer, all_states, all_actions, crl_buffer, device, *, train_epochs, polish_epochs, batch_size, seed):
    num_episodes, ep_len = all_actions.shape[:2]
    dim = wm.get_world_model().model.dim
    train_window, wm_steps = 32, 16
    crl_gen = torch.Generator().manual_seed(seed)
    total_epochs = train_epochs + polish_epochs

    for epoch in range(1, total_epochs + 1):
        is_polish = epoch > train_epochs
        wm.train()

        if epoch == train_epochs + 1:
            for p in wm.state_encoder.parameters():
                p.requires_grad_(False)
            for ema_enc, enc in zip(wm.ema_state_encoder, wm.state_encoder):
                ema_enc.ema_model.load_state_dict(enc.state_dict())

        wm_loss = sigreg_loss = usf_loss = crl_loss = 0.
        for _ in range(wm_steps):
            idx = torch.randint(0, num_episodes, (batch_size,))
            w0 = int(torch.randint(0, max(ep_len - train_window, 0) + 1, (1,))) if ep_len > train_window else 0
            loss, bd = wm(all_states[idx, w0:w0 + train_window + 1].to(device), all_actions[idx, w0:w0 + train_window].to(device), behavior_clone = False)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.)
            optimizer.step()
            wm.update()
            wm_loss += loss.item()
            sigreg_loss += bd.reg_next_state.item()
            usf_loss += bd.usf.item()

        if not is_polish:
            crl_loss = crl.learn(crl_buffer, steps = 40, batch_size = 256, discount = 0.92, num_negatives = 4, generator = crl_gen, grad_clip = 1.)

        if divisible_by(epoch, 5) or epoch in (1, total_epochs):
            with torch.no_grad():
                rot_asym = float((crl.critic.rotation - torch.eye(dim, device = device)).norm())
            tag = 'polish' if is_polish else 'joint '
            print(f'epoch {epoch:2d}/{total_epochs} [{tag}] | wm: {wm_loss / wm_steps:.4f} (sigreg: {sigreg_loss / wm_steps:.4f}, usf: {usf_loss / wm_steps:.4f}) | crl: {crl_loss:.4f} (||R-I||: {rot_asym:.2f})', flush = True)

    for p in wm.state_encoder.parameters():
        p.requires_grad_(True)

def validate_crl(wm, critic, env, grid, plan_kwargs, seed):
    print('\n=== 1. CRL Hyperspherical Subgoal Planning (Zero-Shot) ===', flush = True)
    nav_tasks = {
        'L->R (wall)':       ((0.18, 0.50), (0.82, 0.50)),
        'R->L (wall)':       ((0.82, 0.50), (0.18, 0.50)),
        'BL->BR (upstream)': ((0.18, 0.14), (0.82, 0.14)),
        'TR->TL (upstream)': ((0.82, 0.86), (0.18, 0.86)),
    }

    with torch.no_grad():
        emb_bl, emb_br = encode_pos(wm, env, (0.18, 0.14), plan_kwargs['device']), encode_pos(wm, env, (0.82, 0.14), plan_kwargs['device'])
        rot = critic.rotation
        a_up = [float(emb_bl @ (torch.linalg.matrix_power(rot, k + 1) @ emb_br)) for k in range(5)]
        a_dn = [float(emb_br @ (torch.linalg.matrix_power(rot, k + 1) @ emb_bl)) for k in range(5)]
        print(f'  hop align K=0..4 | BL->BR: {[round(v, 2) for v in a_up]} (K*={int(np.argmax(a_up))}) | BR->BL: {[round(v, 2) for v in a_dn]} (K*={int(np.argmax(a_dn))})', flush = True)

    results = {}
    for name, (start_xy, goal_xy) in nav_tasks.items():
        results[name] = {}
        cols = []
        for method in ('direct', 'uniform', 'crl'):
            res = rollout_crl(wm, critic, env, start_xy, goal_xy, grid, method = method, record_trace = (name == 'BL->BR (upstream)' and method == 'crl'), seed = seed, **plan_kwargs)
            results[name][method] = res
            status = f'OK@{res.reach_step}' if res.reached else f'FAIL({res.final_dist:.2f})'
            cols.append(f'{method:7s}: {status:10s}')
        print(f"  {name:18s} | {' | '.join(cols)}", flush = True)
    return results

def validate_usf_multitask(wm, env, latents, all_states, all_actions, plan_kwargs, seed):
    print('\n=== 2. USF Zero-Shot Multi-Task Control (infer_task) ===', flush = True)
    flat = rearrange(latents, 'b n d -> (b n) d')
    print(f'  latent z stats: |mean|={flat.mean(0).abs().mean():.3f}, std={flat.std(0).mean():.3f}', flush = True)

    eval_starts = [(0.18, 0.50), (0.82, 0.50), (0.20, 0.85), (0.80, 0.15)]
    for name, reward_fn in TEST_REWARD_TASKS.items():
        task_w, r2, _ = infer_task(wm, latents, all_states, reward_fn, ridge_lambda = 1e-2)
        _, _, corr_zs = infer_task(wm, latents, all_states, reward_fn, ridge_lambda = None)
        q_corr = eval_usf_q_corr(wm, latents, all_actions, all_states, reward_fn, task_w, gamma = 0.95)
        returns = {
            mode: float(np.mean([rollout_usf(wm, env, start_xy, reward_fn, task_w, gamma = 0.95, mode = mode, max_steps = 55, seed = seed + i, **plan_kwargs).total_reward for i, start_xy in enumerate(eval_starts)]))
            for mode in ('random', 'usf_1step', 'wm_usf')
        }
        print(f"  {name:20s} | R2: {r2:.3f} zs-corr: {corr_zs:.3f} Q-corr: {q_corr:.3f} | rand: {returns['random']:6.2f} 1step: {returns['usf_1step']:6.2f} wm+usf: {returns['wm_usf']:6.2f}", flush = True)

def validate_usf_gamma_flip(wm, env, latents, all_states, plan_kwargs, seed):
    print('\n=== 3. USF Test-Time Discount Flip (Same w, gamma=0.45 vs 0.97) ===', flush = True)
    task_w, r2, _ = infer_task(wm, latents, all_states, horizon_tradeoff_reward, ridge_lambda = 1e-2)
    gamma_kwargs = {**plan_kwargs, 'pop_size': max(plan_kwargs['pop_size'], 256)}
    results = {}
    for label, gamma in (('low', 0.45), ('high', 0.97)):
        res = rollout_usf(wm, env, (0.18, 0.40), horizon_tradeoff_reward, task_w, gamma = gamma, mode = 'wm_usf', max_steps = 80, seed = seed, **gamma_kwargs)
        results[label] = res
        fx, fy = res.traj[-1]
        zone = 'RIGHT (far +10)' if fx > 0.58 else ('BOT-LEFT (near +2.5)' if fy < 0.35 else 'OTHER')
        print(f'  gamma={gamma:.2f} | final ({fx:.2f}, {fy:.2f}) [{zone:20s}] | total_r: {res.total_reward:6.1f} (R2={r2:.3f})', flush = True)
    return results

def validate_usf_crl_synergy(wm, critic, env, latents, all_states, grid, plan_kwargs, seed):
    print('\n=== 4. Hierarchical USF -> CRL Synergy (Zero-Shot Reward -> g* -> C-SLERP) ===', flush = True)
    reward_fn = TEST_REWARD_TASKS['right_bot_avoid_top']
    task_w, r2, _ = infer_task(wm, latents, all_states, reward_fn, ridge_lambda = 1e-2)
    pred_r = einx.dot('b n d, d -> b n', latents, task_w)
    ep_idx, step_idx = divmod(int(pred_r.reshape(-1).argmax()), pred_r.shape[1])
    inferred_goal = tuple(all_states[ep_idx, step_idx, :2].tolist())
    print(f'  inferred g* (R2={r2:.3f}): ({inferred_goal[0]:.2f}, {inferred_goal[1]:.2f}) [true peak: (0.82, 0.22)]', flush = True)

    start_xy, max_steps = (0.18, 0.16), 110
    results = dict(
        inferred_goal = inferred_goal,
        usf_only = rollout_usf(wm, env, start_xy, reward_fn, task_w, gamma = 0.95, mode = 'wm_usf', max_steps = max_steps, seed = seed, **plan_kwargs),
        usf_direct = rollout_crl(wm, critic, env, start_xy, inferred_goal, grid, method = 'direct', max_steps = max_steps, goal_radius = 0., reward_fn = reward_fn, seed = seed, **plan_kwargs),
        usf_crl = rollout_crl(wm, critic, env, start_xy, inferred_goal, grid, method = 'crl', max_steps = max_steps, goal_radius = 0., reward_fn = reward_fn, seed = seed, **plan_kwargs)
    )
    for label in ('usf_only', 'usf_direct', 'usf_crl'):
        res = results[label]
        fx, fy = res.traj[-1]
        print(f'  {label:12s} | final ({fx:.2f}, {fy:.2f}) | total_r: {res.total_reward:+7.2f}', flush = True)
    return results

# main

def main(
    dim = 64, hidden_dim = 128, depth = 2,
    num_episodes = 320, train_epochs = 28, polish_epochs = 8, batch_size = 32, lr = 2e-3,
    cem_horizon = 6, cem_pop_size = 192, cem_generations = 4,
    figure_path = './crl-usf-validation.png',
    cslerp_figure_path = './cslerp-planning-process.png',
    cslerp_gif_path = './cslerp-planning-live.gif',
    ckpt_path = None, seed = 0, cpu = False
):
    t0 = time.time()
    device = Accelerator(cpu = cpu).device
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f'device: {device} | seed: {seed}', flush = True)

    env = CirculationMaze(max_episode_steps = 80, seed = seed)
    all_states, all_actions, explore = collect_exploratory_trajectories(env, num_episodes = num_episodes, ep_len = 64, seed = seed)
    print(f"collected {num_episodes} episodes | coverage: {explore['coverage'] * 100:.1f}% | crossings top/bot: {explore['top_crossings']}/{explore['bot_crossings']}", flush = True)

    crl_buffer = FIFOBuffer(capacity = num_episodes * 65 + 100)
    for ep in range(num_episodes):
        crl_buffer.push(all_states[ep])

    wm = Agent(
        state_encoder = nn.Sequential(MLP(4, hidden_dim, hidden_dim, dim), nn.RMSNorm(dim)),
        action_encoder = MLP(2, hidden_dim, dim),
        model = Transformer(dim = dim, depth = depth, causal = True),
        dim_action = 2, continuous_actions = True, transition_action_space = 'raw',
        state_linear_rnn_depth = 1, action_linear_rnn_depth = 1,
        value_loss_weight = 0., reward_pred_loss_weight = 0., discount_pred_loss_weight = 0.,
        discount_factor = 0.95, reg_next_state_weight = 0.2, reg_loss_kwargs = dict(num_slices = 128),
        transition_horizon = cem_horizon, transition_lookahead = 3,
        use_usf = True, usf_loss_weight = 1.0, usf_hidden_dim = dim * 3,
        usf_discount_factor = (0.40, 0.98), usf_frac_gradient = 0.1, usf_reg_weight = 0.5
    ).to(device)

    crl = wm.crl_learner(train_encoder = True, learn_rotation = True, init_scale = 10., lr = lr)
    optimizer = Adam(wm.parameters(), lr = lr)

    if exists(ckpt_path) and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location = device, weights_only = False)
        wm.load_state_dict(ckpt['wm'])
        crl.critic.load_state_dict(ckpt['critic'])
        print(f'loaded checkpoint -> {ckpt_path}', flush = True)
    else:
        train_model(wm, crl, optimizer, all_states, all_actions, crl_buffer, device, train_epochs = train_epochs, polish_epochs = polish_epochs, batch_size = batch_size, seed = seed)
        if exists(ckpt_path):
            torch.save(dict(wm = wm.state_dict(), critic = crl.critic.state_dict()), ckpt_path)

    wm.eval()
    crl.critic.eval()
    grid = build_grid_cache(wm, env, device)
    latents = encode_latents(wm, all_states, all_actions, device)
    plan_kwargs = dict(horizon = cem_horizon, pop_size = cem_pop_size, generations = cem_generations, commit_k_steps = 2, device = device)

    crl_results = validate_crl(wm, crl.critic, env, grid, plan_kwargs, seed)
    validate_usf_multitask(wm, env, latents, all_states, all_actions, plan_kwargs, seed)
    gamma_results = validate_usf_gamma_flip(wm, env, latents, all_states, plan_kwargs, seed)
    synergy_results = validate_usf_crl_synergy(wm, crl.critic, env, latents, all_states, grid, plan_kwargs, seed)

    if exists(figure_path):
        save_validation_figure(env, crl_results, gamma_results, synergy_results, path = figure_path)
        print(f'\nsaved -> {figure_path}', flush = True)

    if exists(cslerp_figure_path) or exists(cslerp_gif_path):
        save_cslerp_visuals(wm, crl.critic, env, crl_results['BL->BR (upstream)'], grid, cslerp_figure_path, cslerp_gif_path, device = device)
        print(f'saved -> {cslerp_figure_path}, {cslerp_gif_path}', flush = True)

    print(f'\ndone in {time.time() - t0:.1f}s!', flush = True)

if __name__ == '__main__':
    fire.Fire(main)
