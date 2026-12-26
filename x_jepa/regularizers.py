import math
from collections import namedtuple
from functools import partial, wraps

import torch
from torch import cat, nn, stack
import torch.nn.functional as F
from torch.nn import Module

from einops import rearrange, repeat, reduce, einsum
from torch_einops_utils import device_dtype, pack_with_inverse
from torch_einops_utils.shape import shape, size, is_shape

from x_jepa.distributed import is_distributed, broadcast, all_reduce
from x_jepa.utils import exists, default, accepts_kwarg, filter_kwargs_for_fn

# helpers

def identity(t):
    return t

def l2norm(t, dim = -1):
    return F.normalize(t, dim = dim)

# decorators

def cast_compute_dtype(fn):
    @wraps(fn)
    def inner(x, *args, **kwargs):
        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x = x.to(compute_dtype)
        return fn(x, *args, **kwargs)
    return inner

# for action latents bounded between -1 and 1

@cast_compute_dtype
def uniform_wasserstein_loss(x):
    x = rearrange(x, 'b ... d -> (b ...) d')
    batch, dim = shape(x, 'b d')

    x_sorted, _ = x.sort(dim = 0)
    quantiles = (torch.arange(batch, **device_dtype(x)) + 0.5) / batch
    target = repeat(quantiles * 2. - 1., 'b -> b d', d = dim)
    return F.mse_loss(x_sorted, target)

# Randall Balestriero et al.  https://arxiv.org/abs/2511.08544
# Lukas Kuhn et al.           https://arxiv.org/abs/2608.27395
# Andy Zeyi Liu et al.        https://arxiv.org/abs/2612.06223

@cast_compute_dtype
def sigreg_loss(
    x,
    num_slices = 1024,
    domain = (0., 3.),
    num_knots = 17,
    flatten = True,
    distributed = True
):
    distributed = distributed and is_distributed()

    if flatten:
        x = rearrange(x, '... d -> (...) d')

    batch, dim = shape(x, '... [n d]')

    if not distributed and batch == 0:
        return x.sum() * 0.

    rand_projs = l2norm(torch.randn((dim, num_slices), **device_dtype(x)), dim = 0)

    if distributed:
        rand_projs = broadcast(rand_projs)

    t = torch.linspace(*domain, num_knots, **device_dtype(x))
    phi = (-0.5 * t.square()).exp()

    proj = einsum(x, rand_projs, '... n d, d m -> ... n m')
    x_t = rearrange(proj, '... -> ... 1') * t

    ecf = stack((
        reduce(x_t.cos(), '... n m k -> ... m k', 'sum'),
        reduce(x_t.sin(), '... n m k -> ... m k', 'sum')
    ))
    count = x.new_tensor(batch)

    if distributed:
        ecf = all_reduce(ecf)
        count = all_reduce(count)

    ecf_cos, ecf_sin = ecf / count.clamp_min(1.)
    err = (ecf_cos - phi).square() + ecf_sin.square()

    sym_scale = 2. if domain[0] == 0. else 1.
    return torch.trapezoid(err * phi, t, dim = -1).mean() * count * sym_scale

# sig reg module

class SigReg(Module):
    def __init__(
        self,
        *,
        num_slices = 1024,
        domain = (0., 3.),
        num_knots = 17,
        flatten = True,
        distributed = True
    ):
        super().__init__()
        self.num_slices = num_slices
        self.domain = domain
        self.num_knots = num_knots
        self.flatten = flatten
        self.distributed = distributed

    def forward(self, x, flatten = None, distributed = None):
        return sigreg_loss(
            x,
            num_slices = self.num_slices,
            domain = self.domain,
            num_knots = self.num_knots,
            flatten = default(flatten, self.flatten),
            distributed = default(distributed, self.distributed)
        )

# Haiyu Wu et al.  https://arxiv.org/abs/2606.02572
# drop-in alternative to sigreg - matches the sorted 1d projections to the
# gaussian quantiles (sliced wasserstein-2 to a standard normal) instead of
# the empirical characteristic function, plus explicit center and scale terms

@cast_compute_dtype
def visreg_loss(
    x,
    num_slices = 1024,
    lambda_center = 1.,
    lambda_scale = 1.,
    lambda_shape = 1.,
    eps = 1e-6,
    flatten = True
):
    if flatten:
        x = rearrange(x, '... d -> (...) d')

    batch, dim = shape(x, '... [n d]')

    if batch == 0:
        return x.sum() * 0.

    # center - penalize non-zero feature mean

    mu = reduce(x, '... n d -> ... 1 d', 'mean')
    center_loss = mu.square().mean()

    # scale - penalize per-feature std away from one

    x_centered = x - mu
    std = x_centered.norm(dim = -2, keepdim = True).div(math.sqrt(batch)) + eps
    scale_loss = (std - 1.).square().mean()

    # shape - sliced wasserstein-2 to the standard normal

    x_norm = x_centered / std.detach()

    rand_projs = l2norm(torch.randn((num_slices, dim), **device_dtype(x)))
    projected = einsum(x_norm, rand_projs, '... n d, m d -> ... n m')
    projected_sorted, _ = projected.sort(dim = -2)

    quantiles = torch.linspace(1, batch, batch, **device_dtype(x)) / (batch + 1)
    target = rearrange(torch.erfinv(2. * quantiles - 1.).mul(math.sqrt(2.)), 'n -> n 1')

    shape_loss = (projected_sorted - target).square().mean()

    return (
        center_loss * lambda_center +
        scale_loss * lambda_scale +
        shape_loss * lambda_shape
    )

# visreg module

class VISReg(Module):
    def __init__(
        self,
        *,
        num_slices = 1024,
        lambda_center = 1.,
        lambda_scale = 1.,
        lambda_shape = 1.,
        eps = 1e-6,
        flatten = True
    ):
        super().__init__()
        self.num_slices = num_slices
        self.lambda_center = lambda_center
        self.lambda_scale = lambda_scale
        self.lambda_shape = lambda_shape
        self.eps = eps
        self.flatten = flatten

    def forward(self, x, flatten = None):
        return visreg_loss(
            x,
            num_slices = self.num_slices,
            lambda_center = self.lambda_center,
            lambda_scale = self.lambda_scale,
            lambda_shape = self.lambda_shape,
            eps = self.eps,
            flatten = default(flatten, self.flatten)
        )

# Ying Wang et al. https://arxiv.org/abs/2603.12231

@cast_compute_dtype
def temporal_straightening_loss(
    latents,
    eps = 1e-6
):
    if size(latents, '... [n] d') <= 2:
        return latents.new_zeros(())

    velocities = torch.diff(latents, dim = -2)

    past_vel, future_vel = velocities[..., :-1, :], velocities[..., 1:, :]
    active = (past_vel.norm(dim = -1) > eps) & (future_vel.norm(dim = -1) > eps)

    if not active.any():
        return latents.new_zeros(())

    cos_sim = F.cosine_similarity(past_vel, future_vel, dim = -1, eps = eps)
    return (1. - cos_sim[active]).mean()

class TemporalStraightening(Module):
    def __init__(
        self,
        eps = 1e-6
    ):
        super().__init__()
        self.eps = eps

    def forward(
        self,
        latents
    ):
        return temporal_straightening_loss(latents, eps = self.eps)

# jepa-anything https://arxiv.org/abs/2609.20800

@cast_compute_dtype
def coordinate_std_floor_loss(samples, min_std = 0.1, eps = 1e-6):
    samples = rearrange(samples, '... d -> (...) d')
    std = (samples.var(dim = 0, unbiased = False) + eps).sqrt()
    return F.relu(min_std - std).mean()

def factor_activity_loss(factors, min_std = 0.1, eps = 1e-6):
    return coordinate_std_floor_loss(rearrange(factors, '... k r -> (...) (k r)'), min_std = min_std, eps = eps)

def encoder_variance_loss(states, min_std = 0.1, eps = 1e-6):
    return coordinate_std_floor_loss(states, min_std = min_std, eps = eps)

# orthogonal subspaces module

class OrthogonalSubspaces(Module):
    """
    Orthogonal Subspaces Projection from JEPA-Anything (arXiv:2609.20800).
    Decomposes latent state of dimension d into K orthogonal subspaces of dimension r (d = K * r).
    """
    def __init__(
        self,
        dim,
        num_subspaces,
        use_pinv = True
    ):
        super().__init__()
        assert dim % num_subspaces == 0, f'dim {dim} must be divisible by num_subspaces {num_subspaces}'

        self.dim = dim
        self.num_subspaces = num_subspaces
        self.use_pinv = use_pinv

        self.basis = nn.Parameter(rearrange(torch.eye(dim), '(k r) d -> k r d', k = num_subspaces))

        self._cached_synthesis = None

    def train(self, mode = True):
        super().train(mode)
        self._cached_synthesis = None
        return self

    @property
    def synthesis_basis(self):
        # transpose synthesis is exact while the basis is orthonormal, the pseudoinverse stays exact as it drifts

        if not self.use_pinv:
            return self.basis

        # only cache outside of autograd (a cached graph cannot be backpropagated through twice), and keyed on the basis version, so an update to the basis (say test time adaptation in eval mode) is not served a stale pseudoinverse

        can_cache = not self.training and not torch.is_grad_enabled()

        if can_cache and exists(self._cached_synthesis):
            basis_version, synthesis = self._cached_synthesis

            if basis_version == self.basis._version:
                return synthesis

        flat_basis = rearrange(self.basis, 'k r d -> (k r) d')
        synthesis = rearrange(torch.linalg.pinv(flat_basis).T, '(k r) d -> k r d', k = self.num_subspaces)

        if can_cache:
            self._cached_synthesis = (self.basis._version, synthesis)

        return synthesis

    def project(self, state):
        return einsum(state, self.basis, '... d, k r d -> ... k r')

    def compose(self, factors):
        return einsum(factors, self.synthesis_basis, '... k r, k r d -> ... d')

    def reconstruct(self, state):
        return self.compose(self.project(state))

    def residual_factors(self, state, residual):
        residual = rearrange(residual, '... (k r) -> ... k r', k = self.num_subspaces)
        return self.project(state) + residual

    def add_residual(self, state, residual):
        return self.compose(self.residual_factors(state, residual))

    def orthogonal_loss(self):
        flat_basis = rearrange(self.basis, 'k r d -> (k r) d')
        eye = torch.eye(self.dim, **device_dtype(self.basis))
        return (flat_basis @ flat_basis.T - eye).square().sum()

    def forward(self, state):
        return self.project(state)

# richemond et al. https://arxiv.org/abs/2010.10241

class WeightStandardizedLinear(Module):
    def __init__(self, dim, dim_out, bias = True, eps = 1e-4):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(dim_out, dim) * dim ** -0.5)
        self.bias = nn.Parameter(torch.zeros(dim_out)) if bias else None

    def forward(self, x):
        w, bias, eps = self.weight, self.bias, self.eps

        mean = w.mean(dim = -1, keepdim = True)
        var = w.var(dim = -1, keepdim = True, unbiased = False)
        w = (w - mean) / var.clamp_min(eps).sqrt()

        return F.linear(x, w, bias)

# levjepa - https://arxiv.org/abs/2608.27395, https://arxiv.org/abs/2612.06223

LeVJEPALosses = namedtuple('LeVJEPALosses', ['invariance_loss', 'sigreg_loss'])

class LeVJEPA(Module):
    def __init__(
        self,
        encoder = None,
        *,
        dim = None,
        augment_src = None,
        augment_tgt = None,
        num_target_aug_views = 1,
        projection_dim = 256,
        projection_hidden = 2048,
        drop_ratio = 0.95,
        use_batch_norm = True,
        norm_fn = None,
        use_weight_standardization = False,
        weight_standardization_eps = 1e-4,
        invariance_loss_weight = 1.,
        sigreg_loss_weight = 0.06,
        reg = None,
        reg_loss_kwargs = None,
        extract_embed = None
    ):
        super().__init__()
        assert num_target_aug_views >= 1

        dim = default(dim, getattr(encoder, 'dim', None))
        assert exists(dim), 'dim must be provided or exposed as encoder.dim'

        self.encoder = encoder
        self.augment_src = default(augment_src, identity)
        self.augment_tgt = default(augment_tgt, identity)
        self.extract_embed = default(extract_embed, identity)

        norm_fn = default(norm_fn, nn.BatchNorm1d if use_batch_norm else nn.RMSNorm)
        linear = partial(WeightStandardizedLinear, eps = weight_standardization_eps) if use_weight_standardization else nn.Linear

        self.projector = nn.Sequential(
            linear(dim, projection_hidden),
            norm_fn(projection_hidden),
            nn.GELU(),
            nn.Linear(projection_hidden, projection_dim)
        )

        self.num_target_aug_views = num_target_aug_views
        self.drop_ratio = drop_ratio

        self.invariance_loss_weight = invariance_loss_weight
        self.sigreg_loss_weight = sigreg_loss_weight
        self.reg = default(reg, SigReg(**reg_loss_kwargs) if exists(reg_loss_kwargs) else None)

    def encode(self, encoder, x, drop_ratio = None):
        kwargs = filter_kwargs_for_fn(encoder, drop_ratio = drop_ratio) if exists(drop_ratio) else dict()
        return self.extract_embed(encoder(x, **kwargs))

    def forward(
        self,
        x,
        encoder = None,
        mask = None,
        reg = None,
        return_embedding = False,
        return_loss_breakdown = False
    ):
        encoder = default(encoder, self.encoder)
        assert exists(encoder), 'encoder must be passed at init or forward'

        if return_embedding:
            return self.encode(encoder, x)

        batch = size(x, '[b] ...')

        src_view = self.augment_src(x)
        tgt_views = cat([self.augment_tgt(x) for _ in range(self.num_target_aug_views)], dim = 0)

        src_embed = self.encode(encoder, src_view, drop_ratio = self.drop_ratio)
        tgt_embed = self.encode(encoder, tgt_views, drop_ratio = self.drop_ratio)

        embeds = cat((
            rearrange(src_embed, 'b ... d -> b ... 1 d'),
            rearrange(tgt_embed, '(v b) ... d -> b ... v d', b = batch)
        ), dim = -2)

        if exists(mask):
            if shape(embeds, '[...] v d') == mask:
                embeds = embeds[mask]
            elif is_shape(embeds, 'b v d', b = size(mask, '[b] ...')):
                embeds = embeds[rearrange(mask, 'b ... -> b (...)').any(dim = -1)]

        embeds = rearrange(embeds, '... v d -> (...) v d')
        zero = embeds.sum() * 0.

        if embeds.numel() == 0:
            return (zero, LeVJEPALosses(zero, zero)) if return_loss_breakdown else zero

        flat_embeds, unpack_views = pack_with_inverse(embeds, '* d')
        projections = unpack_views(self.projector(flat_embeds))
        proj_src, proj_tgts = projections[:, :1], projections[:, 1:]

        # invariance loss

        invariance_loss = F.mse_loss(proj_tgts, proj_src.expand_as(proj_tgts))

        # sigreg loss

        sigreg = zero
        if self.sigreg_loss_weight > 0.:
            reg = default(self.reg, reg, sigreg_loss)
            proj_views = rearrange(projections, 'n v d -> v n d')

            if accepts_kwarg(reg, 'flatten'):
                sigreg = reg(proj_views, flatten = False)
            else:
                sigreg = stack([reg(v) for v in proj_views]).mean()

        # total loss

        invariance_loss = invariance_loss * self.invariance_loss_weight
        sigreg = sigreg * self.sigreg_loss_weight
        total_loss = invariance_loss + sigreg

        if not return_loss_breakdown:
            return total_loss

        return total_loss, LeVJEPALosses(invariance_loss, sigreg)
