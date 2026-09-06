"""Noise processes for ALIGNN-CSP.

Up to three processes run on the same timestep index ``t``.  They share that
``t`` and nothing else: each draws its own independent noise, so the forward
kernel factorises,

    q(X_t | X_0) = q_L(x_t | x_0) q_F(F_t | F_0) q_Theta(Theta_t | Theta_0),

which is a statement about the *corruption* only.  The reverse model is joint:
one denoiser evaluation sees all three current states and emits all three
predictions.

**Lattice** — a lattice matrix ``L`` (rows are lattice vectors, so
``cart = frac @ L``) is only defined up to a global rotation: under
``x -> x R`` the matrix becomes ``L R``, leaving the metric tensor
``G = L L^T`` untouched.  We therefore diffuse the rotation-invariant
symmetric part ``S = G^{1/2}``, for which ``L = S`` is a valid canonical
representative of the same crystal.  ``S`` is symmetric positive-definite, so
we work with its matrix logarithm: that is an unconstrained point in R^6, and
``expm`` maps *any* R^6 vector back to a non-degenerate cell.  Noise can never
produce an invalid lattice.  A ``N^{-1/3}`` factor removes the trivial
dependence on cell size.  Standard DDPM (cosine schedule) runs on the
standardised 6-vector.

**Fractional coordinates** — these live on the torus [0,1)^3, so we use a
score-based wrapped-normal process: ``f_t = w(f_0 + sigma_t * z)``
with a geometric sigma schedule.  The network predicts the *sigma-scaled*
score, which tends to ``-z`` as sigma -> 0 and to ``0`` as the distribution
approaches uniform, and so is well conditioned at both ends.

**Redundant bond-angle field** -- optional, and off unless the denoiser runs
with ``angle_mode="independent"``.  A persistent set of triplets carries a
bond angle each, normalised to *turns* ``phi = theta / 2pi`` so that it has
unit period exactly like a fractional-coordinate component.  It is then
corrupted by the *same* wrapped-normal VE process as the coordinates --
``phi_t = w(phi_0 + sigma^Theta_t z)``, target the sigma-scaled wrapped-normal
score -- with its own sigma ladder (defaulting to the coordinate one, since
both variables have unit period) and, crucially, its own independent noise
draw.  ``Theta_0 = g(F_0, L_0)`` holds at clean data and nowhere else: after
corruption ``Theta_t`` and ``g(F_t, L_t)`` disagree, and that intermediate
inconsistency is the point.  Only ``(F_0, L_0)`` defines the generated
crystal; the angular latent is discarded at readout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# Index of the 6 independent entries of a symmetric 3x3 matrix.
_SYM_I = (0, 1, 2, 0, 0, 1)
_SYM_J = (0, 1, 2, 1, 2, 2)
_OFFDIAG_SCALE = math.sqrt(2.0)


def sym_to_vec6(m: torch.Tensor) -> torch.Tensor:
    """Flatten symmetric (..., 3, 3) to (..., 6), preserving Frobenius norm."""
    diag = torch.stack([m[..., i, i] for i in range(3)], dim=-1)
    off = (
        torch.stack([m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]], dim=-1)
        * _OFFDIAG_SCALE
    )
    return torch.cat([diag, off], dim=-1)


def vec6_to_sym(v: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`sym_to_vec6`."""
    out = torch.zeros(*v.shape[:-1], 3, 3, dtype=v.dtype, device=v.device)
    for k in range(3):
        out[..., k, k] = v[..., k]
    off = v[..., 3:] / _OFFDIAG_SCALE
    out[..., 0, 1] = out[..., 1, 0] = off[..., 0]
    out[..., 0, 2] = out[..., 2, 0] = off[..., 1]
    out[..., 1, 2] = out[..., 2, 1] = off[..., 2]
    return out


def _sym_funm(m: torch.Tensor, fn) -> torch.Tensor:
    """Apply a scalar function to the eigenvalues of a symmetric matrix."""
    # Symmetrise first: guards against drift from upstream float error.
    m = 0.5 * (m + m.transpose(-1, -2))
    if not torch.isfinite(m).all():
        raise FloatingPointError(
            "non-finite symmetric matrix reached _sym_funm; the lattice "
            "state has diverged"
        )
    md = m.double()
    try:
        evals, evecs = torch.linalg.eigh(md)
    except torch._C._LinAlgError:
        # cuSOLVER's batched Jacobi solver occasionally fails to converge on
        # near-degenerate 3x3 blocks. These matrices are tiny, so falling back
        # to the CPU LAPACK path costs almost nothing and always succeeds.
        evals, evecs = torch.linalg.eigh(md.cpu())
        evals, evecs = evals.to(md.device), evecs.to(md.device)
    out = evecs @ torch.diag_embed(fn(evals)) @ evecs.transpose(-1, -2)
    if not torch.isfinite(out).all():
        # The same solver, failing the other way: cuSOLVER can return a
        # non-convergent decomposition *without* raising, and a lattice this
        # is asked about is very often exactly the degenerate case it
        # struggles with -- a cubic cell has one eigenvalue of multiplicity
        # three, and cubic is 45 percent of this benchmark's split.  A finite
        # symmetric input cannot produce a non-finite result under an exact
        # decomposition, so this is the solver talking, not the data, and the
        # CPU path settles it.  Costs nothing when it does not fire.
        evals, evecs = torch.linalg.eigh(md.cpu())
        out = (
            evecs @ torch.diag_embed(fn(evals)) @ evecs.transpose(-1, -2)
        ).to(md.device)
    return out.to(m.dtype)


def lattice_to_vec6(
    lattice: torch.Tensor, natoms: torch.Tensor
) -> torch.Tensor:
    """Map lattice matrices (B, 3, 3) to log-space 6-vectors (B, 6)."""
    scale = natoms.to(lattice.dtype).clamp_min(1.0) ** (1.0 / 3.0)
    lat = lattice / scale.view(-1, 1, 1)
    gram = lat @ lat.transpose(-1, -2)
    # S = G^{1/2}; log S = 0.5 * log G, done in one eigendecomposition.
    log_s = _sym_funm(gram, lambda e: 0.5 * torch.log(e.clamp_min(1e-8)))
    return sym_to_vec6(log_s)


def vec6_to_lattice(vec: torch.Tensor, natoms: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`lattice_to_vec6`; always yields a valid cell."""
    log_s = vec6_to_sym(vec)
    s = _sym_funm(log_s, torch.exp)
    scale = natoms.to(vec.dtype).clamp_min(1.0) ** (1.0 / 3.0)
    return s * scale.view(-1, 1, 1)


def wrap_frac(f: torch.Tensor) -> torch.Tensor:
    """Wrap fractional coordinates into [0, 1)."""
    return f - torch.floor(f)


def wrap_diff(d: torch.Tensor) -> torch.Tensor:
    """Wrap a fractional difference into [-0.5, 0.5)."""
    return d - torch.round(d)


def wrapped_normal_score(
    delta: torch.Tensor, sigma: torch.Tensor, n_images: int = 5
) -> torch.Tensor:
    """Sigma-scaled score of the wrapped normal, ``sigma * d/d(delta) log p``.

    ``delta`` is the (already wrapped) displacement, ``sigma`` broadcasts
    against it.  Computed as a softmax-weighted mean over periodic images, so
    it stays stable for sigma spanning several orders of magnitude.
    """
    d = wrap_diff(delta)
    images = torch.arange(
        -n_images, n_images + 1, device=d.device, dtype=d.dtype
    )
    # (..., 2n+1) displacement to each periodic image
    u = d.unsqueeze(-1) + images
    logits = -0.5 * (u / sigma.unsqueeze(-1)) ** 2
    weights = torch.softmax(logits, dim=-1)
    # score = -E[u] / sigma^2, so sigma * score = -E[u] / sigma
    return -(weights * u).sum(dim=-1) / sigma


def _geometric_ladder(
    sigma_min: float, sigma_max: float, num_steps: int
) -> torch.Tensor:
    """Geometric sigma ladder, length ``num_steps + 1``; index 0 unused."""
    sigmas = torch.exp(
        torch.linspace(
            math.log(sigma_min),
            math.log(sigma_max),
            num_steps,
            dtype=torch.float64,
        )
    ).float()
    return torch.cat([torch.zeros(1), sigmas])


@dataclass
class DiffusionSchedule:
    """DDPM (lattice) and wrapped-normal VE (coordinates, angles) schedules.

    The three channels index the same ``t``.  ``angle_sigma_min`` /
    ``angle_sigma_max`` default to the coordinate values, which is the right
    default rather than a lazy one: the angular state is stored in turns, so
    like each fractional-coordinate component it has unit period, and a
    dimensionless ladder transfers exactly.  They are separate fields anyway
    so the angular schedule can be tuned or ablated without touching the
    architecture.
    """

    num_steps: int = 1000
    sigma_min: float = 0.005
    sigma_max: float = 0.5
    cosine_s: float = 0.008
    angle_sigma_min: Optional[float] = None
    angle_sigma_max: Optional[float] = None

    def __post_init__(self):
        t = torch.arange(self.num_steps + 1, dtype=torch.float64)
        # Cosine alpha-bar schedule (Nichol & Dhariwal).
        f = (
            torch.cos(
                ((t / self.num_steps) + self.cosine_s)
                / (1.0 + self.cosine_s)
                * math.pi
                * 0.5
            )
            ** 2
        )
        alpha_bar = (f / f[0]).clamp(1e-6, 1.0)
        betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(0.0, 0.999)

        self.alpha_bar = alpha_bar.float()  # (T+1,), index 0 == t=0
        self.betas = betas.float()  # (T,), index i == step i+1
        self.alphas = 1.0 - self.betas

        # Geometric sigma ladder for the torus process; index 0 is unused.
        self.sigmas = _geometric_ladder(
            self.sigma_min, self.sigma_max, self.num_steps
        )  # (T+1,)
        # The angular channel's own ladder. ``None`` means "the coordinate
        # one", recorded explicitly so a checkpoint reconstructs the schedule
        # it was trained with rather than inheriting a later default.
        if self.angle_sigma_min is None:
            self.angle_sigma_min = self.sigma_min
        if self.angle_sigma_max is None:
            self.angle_sigma_max = self.sigma_max
        self.angle_sigmas = _geometric_ladder(
            self.angle_sigma_min, self.angle_sigma_max, self.num_steps
        )  # (T+1,)

    def to(self, device):
        for name in (
            "alpha_bar",
            "betas",
            "alphas",
            "sigmas",
            "angle_sigmas",
        ):
            setattr(self, name, getattr(self, name).to(device))
        return self

    # ── forward (noising) ────────────────────────────────────────────────
    def noise_lattice(
        self, x0: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x_t, eps)`` for the lattice 6-vector."""
        ab = self.alpha_bar[t].view(-1, 1)
        eps = torch.randn_like(x0)
        x_t = ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps
        return x_t, eps

    def noise_frac(
        self, f0: torch.Tensor, t_node: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(f_t, target)`` where target is the sigma-scaled score."""
        sigma = self.sigmas[t_node].view(-1, 1)
        z = torch.randn_like(f0)
        f_t = wrap_frac(f0 + sigma * z)
        target = wrapped_normal_score(f_t - f0, sigma)
        return f_t, target

    def noise_angle(
        self, theta0_turns: torch.Tensor, t_triplet: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Corrupt the redundant bond-angle field; ``(P,) -> (P,), (P,)``.

        ``theta0_turns`` is the clean angular state in turns, one entry per
        *persistent* triplet, and ``t_triplet`` is that triplet's crystal's
        timestep.  The draw here is independent of the ones inside
        :meth:`noise_lattice` and :meth:`noise_frac`: that independence is
        the whole content of "the bond-angle field is its own channel".

        The target is the sigma-scaled wrapped-normal score, exactly as for
        the fractional coordinates -- the unit-period representation is what
        lets the same estimator serve both.
        """
        sigma = self.angle_sigmas[t_triplet]
        z = torch.randn_like(theta0_turns)
        theta_t = wrap_frac(theta0_turns + sigma * z)
        target = wrapped_normal_score(theta_t - theta0_turns, sigma)
        return theta_t, target
