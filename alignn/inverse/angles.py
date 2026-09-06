"""Angular geometry, the redundant bond-angle field, and smooth topology.

Three pieces of machinery live here, deliberately independent so that the
ablations in :mod:`alignn.inverse.ablations` can switch one on without the
others.

**The redundant bond-angle field (the current model).**  A crystal's geometry
is represented redundantly at three levels: the cell ``L``, the periodic
atomic positions ``F``, and the local three-body geometry ``Theta``.  All
three are derived from the same clean crystal, so all three are corrupted
*independently* in the forward process and their statistical dependence
survives that corruption.  The reverse model is asked to exploit it.  At clean
data ``Theta_0 = g(F_0, L_0)``; after independent corruption there is no
requirement that ``Theta_t = g(F_t, L_t)``, and the intermediate inconsistency
is intentional.  Only ``(F_0, L_0)`` defines the generated crystal --
``Theta_0`` is discarded at readout, never projected onto and never projected
from.

The stochastic process is the wrapped-normal score process already used for
fractional coordinates, following Torsional Diffusion (Jing et al., NeurIPS
2022) for score matching on an angular torus and FoldingDiff (Wu et al., Nat.
Commun. 15, 1059, 2024, doi:10.1038/s41467-024-45051-2) for diffusing internal
angles directly.  The state is stored in **turns**, ``phi = theta / 2 pi``, so
it has unit period exactly like a fractional coordinate and the same estimator
serves both; clean physical bond angles then occupy ``phi_0 in [0, 1/2]``, and
noisy ``phi_t`` is under no obligation to stay there.  See
:meth:`alignn.inverse.diffusion.DiffusionSchedule.noise_angle`.

What makes a *persistent* angular state possible in a crystal -- the thing an
earlier version of this module said was impossible -- is decoupling the state
set from the geometry.  The angular variables are indexed by a broad,
persistent triplet set (the full line graph of the dense ordered pair graph,
:func:`alignn.inverse.denoiser.dense_triplet_index`), built once from atom
counts alone and carried unchanged through an entire trajectory.  Nothing
about it depends on a distance, so no angular variable is created or destroyed
as the coordinates denoise.

**Continuously-weighted topology.**  During reverse diffusion a hard
neighbour-rank criterion for "does this triplet exist" is unjustified: at
large ``t`` the coordinates are close to uniform, so neighbour ranks swap
constantly and the line graph jumps discontinuously.  Instead every pair
carries a smooth relevance

    s_ij = u(r_ij ; r_c),

where ``u`` is the polynomial cutoff envelope introduced by DimeNet
(Gasteiger, Gross & Gunnemann, ICLR 2020, arXiv:2003.03123), whose value and
first two derivatives vanish at ``r_c``.  That envelope is already implemented
in this repository as
:class:`alignn.models.alignn_atomwise_pure_smooth.CutoffPolynomial`, so it is
reused rather than re-derived.  A triplet inherits the product of its two
constituent relevances,

    s_ijk = s_ji * s_jk,

which is the ReaxFF treatment of valence angles (van Duin et al.,
J. Phys. Chem. A 105, 9396, 2001, doi:10.1021/jp004368u): bond orders vary
continuously with distance and an angular term switches off smoothly as either
of its bonds dissociates.

With a persistent angular field the relevance keeps its formula and changes
its *meaning*.  It no longer decides whether an angular variable exists; it
gates how strongly that variable participates in the ALIGNN messages.  A
triplet with ``s_ijk == 0`` is still present in ``Theta_t`` and still carries
its own score target; its message contribution is simply zero.  (For the
legacy derived-angle arm below, where the sparse triplet set *is* geometric,
the old reading still holds: because ``s`` is exactly zero at and beyond
``r_c``, dropping those triplets removes only terms already contributing
nothing.)

**Legacy: the derived angular objective.**  The earlier implementation on this
branch -- preserved because it is a scientifically useful intermediate arm,
and because preliminary reconstruction results suggest even this weaker
angular inductive bias helps -- has no persistent state.  It computes the
angular denoising *target* on whatever triplet set the current geometry
implies,

    delta_ijk = wrap(theta_ijk(f_t, L_t) - theta_ijk(f_0, L_0)),

with both angles evaluated on the *same* periodic-image identity
``(i, j, k, n_ji, n_jk)`` so the difference measures the corruption of one
triplet rather than a change of neighbour, and trains it with FoldingDiff's
wrapped smooth-L1 objective.  That is angular *supervision derived from the
joint (F, L) process*, not an angular diffusion channel, and the two must not
be conflated: :func:`derived_angular_target` and :func:`derived_angle_loss`
are its target and loss, reached by ``angle_mode="derived_aux"``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from alignn.models.alignn_atomwise_pure_smooth import CutoffPolynomial
from alignn.torch_graph_builder import torch_bond_cosines

__all__ = [
    "CutoffPolynomial",
    "bond_angle",
    "wrap_angle",
    "pair_relevance",
    "triplet_relevance",
    "edge_vectors",
    "clean_angle_state",
    "angle_score_loss",
    "circular_turn_distance",
    "derived_angular_target",
    "derived_angle_loss",
    # Pre-rename aliases, kept so old configs and scripts keep importing.
    "angular_denoising_target",
    "angle_denoising_loss",
    "TWO_PI",
]

TWO_PI = 2.0 * math.pi

# acos is not differentiable at +-1; the clamp keeps the gradient finite for
# collinear triplets, which are common in a crystal (i -> j -> i back-tracking
# triplets are cos = -1 exactly).
_COS_EPS = 1.0e-7


def bond_angle(r_ij: torch.Tensor, r_jk: torch.Tensor) -> torch.Tensor:
    """Bond angle at the shared atom ``j`` of a triplet, in radians.

    Uses ALIGNN's own cosine convention (:func:`torch_bond_cosines`), so the
    angle is the interior angle at ``j`` and lies in ``[0, pi]``.
    """
    cos = torch_bond_cosines(r_ij, r_jk)
    return torch.acos(cos.clamp(-1.0 + _COS_EPS, 1.0 - _COS_EPS))


def wrap_angle(x: torch.Tensor) -> torch.Tensor:
    """Wrap an angular difference in radians into ``[-pi, pi)``.

    Used by the legacy derived-angle objective, whose forward process and loss
    are both defined modulo ``2 pi``.  Bond angles themselves live in
    ``[0, pi]``, so a difference of two of them is already inside
    ``[-pi, pi]`` and this is a no-op up to the boundary case; it is applied
    anyway so that the objective is the wrapped one by construction rather
    than by an argument about ranges.

    The redundant angular *field* does not go through here: it is stored in
    turns and wrapped by :func:`alignn.inverse.diffusion.wrap_frac`.
    """
    return torch.remainder(x + math.pi, TWO_PI) - math.pi


def clean_angle_state(
    r: torch.Tensor, lg_src: torch.Tensor, lg_dst: torch.Tensor
) -> torch.Tensor:
    """Clean redundant angular field ``Theta_0 = g(F_0, L_0)``, in turns.

    ``r`` holds the Cartesian pair vectors of the *clean* structure, indexed
    by the persistent triplet index ``(lg_src, lg_dst)`` from
    :func:`alignn.inverse.denoiser.dense_triplet_index`.  Result is in
    ``[0, 1)`` -- physical bond angles occupy ``[0, 1/2]``, the upper half
    being reachable only by noise.

    This converts geometry to state and nothing else.  The forward corruption
    belongs to :meth:`alignn.inverse.diffusion.DiffusionSchedule.noise_angle`,
    and is deliberately not done here: a caller that wanted a clean state and
    got a noised one would be very hard to debug.
    """
    theta = bond_angle(r[lg_src], r[lg_dst])
    return torch.remainder(theta / TWO_PI, 1.0)


def circular_turn_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance on the unit-period circle, in turns, in ``[0, 0.5]``.

    A diagnostic quantity: it measures how far apart the independently
    corrupted angular field and the geometry-derived angle have drifted.  It
    is never trained against -- a consistency penalty is exactly what the
    primary model must not have.
    """
    d = a - b
    return (d - torch.round(d)).abs()


def pair_relevance(
    dist: torch.Tensor, envelope: CutoffPolynomial
) -> torch.Tensor:
    """Smooth per-pair relevance ``s_ij = u(r_ij; r_c)`` in ``[0, 1]``.

    ``u`` is the DimeNet envelope: ``u(0) = 1`` and ``u`` together with its
    first two derivatives vanishes at ``r_c``.
    """
    return envelope(dist)


def triplet_relevance(
    s_edge: torch.Tensor, lg_src: torch.Tensor, lg_dst: torch.Tensor
) -> torch.Tensor:
    """ReaxFF-style product gate ``s_ijk = s_ji * s_jk`` for each triplet."""
    return s_edge[lg_src] * s_edge[lg_dst]


def edge_vectors(
    frac: torch.Tensor,
    lattice: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_graph_id: torch.Tensor,
    image: torch.Tensor,
) -> torch.Tensor:
    """Cartesian edge vectors for a *given* set of periodic images.

    ``image`` is the integer cell offset ``n`` that the minimum-image search
    settled on at the noised geometry, so that ``delta_f = f[dst] - f[src] +
    n``.  Re-using the same ``n`` on a different (clean) structure is what
    makes the legacy angular target a corruption of one fixed triplet identity
    rather than a comparison between two different neighbours.
    """
    df = frac[dst] - frac[src] + image
    return torch.einsum("ei,eij->ej", df, lattice[edge_graph_id])


def angle_score_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    weighting: str = "relevance",
) -> torch.Tensor:
    """Score-matching loss for the redundant angular field.

    ``target`` is the sigma-scaled wrapped-normal score from
    :meth:`~alignn.inverse.diffusion.DiffusionSchedule.noise_angle`, so this
    is the plain squared error the coordinate channel uses -- no wrapping is
    applied to the residual, because a *score* is an ordinary real number even
    though its argument is periodic.

    ``weighting`` is a scientific choice, not a numerical one, and is
    therefore explicit rather than implied by the topology:

    ``"uniform"``
        every persistent triplet's score is supervised equally, including
        triplets whose messages are gated to zero.  The angular channel is
        then a genuinely global denoising problem.
    ``"relevance"``
        supervision is weighted by ``s_ijk``, matching the message gate.

    Message relevance and supervision relevance are separate design choices,
    and neither is allowed to change which angular variables *exist*.
    """
    if pred.numel() == 0:
        return pred.new_zeros(())
    err2 = (pred - target) ** 2
    if weighting == "uniform" or weight is None:
        return err2.mean()
    if weighting != "relevance":
        raise ValueError(
            f"angle loss weighting must be 'uniform' or 'relevance', "
            f"got {weighting!r}"
        )
    return (weight * err2).sum() / weight.sum().clamp_min(1e-8)


# ── legacy: the derived (non-persistent) angular objective ───────────────
def derived_angular_target(
    angle_t: torch.Tensor,
    frac0: torch.Tensor,
    lattice0: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_graph_id: torch.Tensor,
    image: torch.Tensor,
    lg_src: torch.Tensor,
    lg_dst: torch.Tensor,
) -> torch.Tensor:
    """Legacy target: angular displacement the (F, L) process applied.

    Returns ``wrap(theta_t - theta_0)`` in radians, the angular analogue of
    the noise ``eps`` that FoldingDiff's network predicts, evaluated on the
    triplet set the *current* geometry implies.  This is the
    ``angle_mode="derived_aux"`` arm; it has no persistent angular state and
    no forward kernel of its own.  The independent field uses
    :func:`clean_angle_state` plus ``noise_angle`` instead.
    """
    r0 = edge_vectors(frac0, lattice0, src, dst, edge_graph_id, image)
    theta0 = bond_angle(r0[lg_src], r0[lg_dst])
    return wrap_angle(angle_t - theta0)


def derived_angle_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    beta: float = 0.1 * math.pi,
) -> torch.Tensor:
    """Legacy loss: relevance-weighted wrapped smooth-L1 on the angle.

    The functional form -- smooth L1 of the *wrapped* residual, with
    ``beta = 0.1 pi`` -- is FoldingDiff's angular objective.  The weighting by
    ``s_ijk`` is what makes the loss continuous when a triplet enters or
    leaves the sparse line graph: a triplet at the cutoff has zero weight, so
    it contributes nothing on either side of the boundary.
    """
    if pred.numel() == 0:
        return pred.new_zeros(())
    d = wrap_angle(pred - target)
    per_triplet = torch.nn.functional.smooth_l1_loss(
        d, torch.zeros_like(d), beta=beta, reduction="none"
    )
    if weight is None:
        return per_triplet.mean()
    return (weight * per_triplet).sum() / weight.sum().clamp_min(1e-8)


#: Pre-rename names.  The functions were renamed to say out loud that they
#: are the derived-angle arm, not the angular diffusion channel; the old
#: names still resolve so nothing that imported them breaks.
angular_denoising_target = derived_angular_target
angle_denoising_loss = derived_angle_loss
