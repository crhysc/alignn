"""ALIGNN denoising network for crystal structure diffusion.

The network is a *scalar-in, scalar-out* model, which is what makes it simple
and stable to train:

* Fractional coordinates are expressed in the lattice basis, so they carry no
  rotational covariance — the only symmetry the coordinate head must respect
  is invariance to a global shift of all coordinates.  Feeding the network
  only pairwise differences ``Δf_ij`` (through Fourier features, which are
  additionally invariant to the choice of periodic image) buys that for free.
* The lattice is diffused in its rotation-invariant symmetric log
  representation, so the lattice head predicts 6 plain scalars.

Everything the network sees — RBFs of minimum-image distances, Fourier
features of fractional differences, bond-angle cosines — is invariant under
the full symmetry group, so no equivariant machinery is required.

The distinguishing ingredient relative to CSPNet / CDVAE / FlowMM denoisers is
the ALIGNN line graph: bond *angles* are propagated alongside bond lengths,
which is the three-body information that pins down coordination geometry.

Two optional extensions turn that three-body information from a *feature* into
a *generative channel*.  Both default to off, so the original model is
recovered exactly by the default configuration.

``angle_mode``
    ``"off"``
        The original model.  Angles are an ordinary input feature.

    ``"derived_aux"``
        Legacy arm.  Adds a per-triplet head predicting the angular
        displacement the ``(F, L)`` forward process introduced, trained with
        FoldingDiff's wrapped smooth-L1 objective.  There is no angular state
        variable: the target is read off whatever triplet set the current
        geometry implies.  Reached by the deprecated ``angle_diffusion=True``
        as well, so an old checkpoint resolves here and never to the model
        below.

    ``"independent"``
        Bond angles become a third diffusion state, coequal with the lattice
        and the coordinates.  The denoiser takes ``theta_state`` -- an
        independently corrupted, unit-period angular field indexed by a
        *persistent* triplet set (:func:`dense_triplet_index`) that does not
        change as the coordinates denoise -- and returns a score for it
        alongside the coordinate and lattice predictions, from one shared
        forward pass.  The angular state enters as ``z``, so it reaches the
        coordinate and lattice heads through ALIGNN's own
        ``angles -> bonds -> atoms`` path, and the pair geometry reaches the
        angular head through the same hierarchy in reverse.  Nothing here
        recomputes the state from ``(F_t, L_t)``: the supplied ``theta_state``
        is consumed exactly as given, and disagreement with the current
        geometry is expected rather than corrected.

    In both angular modes ``angle_feedback=False`` severs the forward path by
    which angular features reach the bond representation, which is the control
    that distinguishes architectural coupling from shared-trunk supervision.

    With ``alignn_layers=0`` there is no line graph and therefore no triplet
    representation to read, so the head is given the closest thing the pair
    trunk can offer: the triplet feature is assembled additively from its two
    constituent bonds and the angle (or angular state) itself,

        z_ijk = angle_embedding(cos theta_ijk) + y_ij + y_jk ,

    taken *after* the pair convolutions so the angular gradient reaches the
    whole trunk.  The sum is the same combination rule the ALIGNN convolution
    already uses for its own messages, it is symmetric under swapping the two
    bonds (as a bond angle is), and it introduces no parameters -- so this arm
    has exactly the same parameter count as the line-graph one.  The angular
    channel is then coupled to coordinates only through the shared trunk's
    gradient, never through a forward path; that absence *is* the ablation.

``topology="radius"``
    Replaces the hard k-nearest-neighbour rule that decides which bonds may
    form triplets with a radius candidate set plus a DimeNet cutoff envelope
    and a ReaxFF-style product gate, so the line graph changes continuously as
    the coordinates denoise instead of jumping when two neighbours swap rank.

    Under ``angle_mode="independent"`` the envelope keeps its formula and
    changes its job: the persistent triplet set is never filtered by it, so
    relevance gates *message strength* and no longer decides which angular
    variables exist.

See :mod:`alignn.inverse.angles` for the literature these follow, for the
distinction between the two angular modes, and for the one place where the
legacy arm deviates from FoldingDiff.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from alignn.models.alignn_atomwise_pure import scatter_mean, scatter_sum
from alignn.models.alignn_atomwise_pure_smooth import (
    CutoffPolynomial,
    FourierAngular,
)
from alignn.models.utils import MLPLayer, RBFExpansion
from alignn.torch_graph_builder import _line_graph_edges, torch_bond_cosines

from alignn.inverse.angles import (
    TWO_PI,
    bond_angle,
    triplet_relevance,
)
from alignn.inverse.diffusion import wrap_diff
from alignn.inverse.layers import (
    WeightedALIGNNConv,
    WeightedEdgeGatedGraphConv,
)

#: Line-graph topologies.  ``knn`` is the original hard neighbour-rank rule;
#: ``radius`` is the smooth construction of section 4 of the design brief.
TOPOLOGIES = ("knn", "radius")

#: Angular input bases.  ``cosine_rbf`` is ALIGNN's own; ``fourier`` is the
#: learnable Fourier basis on theta already shipped in this repository, and is
#: reserved for the A6 basis ablation.  These encode the *geometry-derived*
#: angle, and are not used for the independently diffused state.
ANGLE_BASES = ("cosine_rbf", "fourier")

#: Bases for the independently diffused angular *state*.  It is a point on a
#: circle that noise can carry anywhere, so its encoding has to be periodic in
#: the state itself -- the geometric encoders above go through ``acos(cos
#: theta)`` and fold the circle in half, which would make two genuinely
#: different noisy states indistinguishable.
ANGLE_STATE_BASES = ("fourier",)

#: What the angular channel is, if anything.
#:
#: ``off``          angles are an ordinary input feature (the original model)
#: ``derived_aux``  legacy: an angular objective read off the (F, L) process
#: ``independent``  bond angles are their own diffusion state
ANGLE_MODES = ("off", "derived_aux", "independent")


def resolve_angle_mode(
    angle_mode: Optional[str] = None,
    angle_diffusion: Optional[bool] = None,
) -> str:
    """Settle ``angle_mode`` from the new field and the deprecated one.

    ``angle_mode`` wins when given.  Otherwise the pre-``angle_mode``
    ``angle_diffusion`` flag decides, and it can only ever select the legacy
    derived arm -- a checkpoint trained with ``angle_diffusion=True`` contains
    no independently diffused angular state, and silently reading it as if it
    did would be the single most misleading thing this module could do.
    """
    if angle_mode is not None:
        if angle_mode not in ANGLE_MODES:
            raise ValueError(
                f"angle_mode must be one of {ANGLE_MODES}, got {angle_mode!r}"
            )
        return angle_mode
    if angle_diffusion is None:
        return "off"
    return "derived_aux" if bool(angle_diffusion) else "off"


def sinusoidal_embedding(x: torch.Tensor, dim: int, max_period: float = 1e4):
    """Standard transformer-style sinusoidal embedding of a scalar."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=x.device)
        / half
    )
    args = x.float().view(-1, 1) * freqs.view(1, -1)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def dense_pair_index(
    natoms: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All ordered intra-crystal pairs, self-pairs included.

    Self-pairs ``i -> i`` are kept deliberately: resolved against a non-zero
    periodic image they encode how close an atom sits to its own translated
    copies, which is the only pair information a one-atom cell has at all.

    Returns ``(src, dst, edge_graph_id)`` with node indices already offset
    into the flattened batch.
    """
    device = natoms.device
    srcs, dsts, gids = [], [], []
    offset = 0
    for b, n in enumerate(natoms.tolist()):
        idx = torch.arange(n, device=device)
        s = idx.repeat_interleave(n)
        d = idx.repeat(n)
        srcs.append(s + offset)
        dsts.append(d + offset)
        gids.append(
            torch.full((s.numel(),), b, device=device, dtype=torch.long)
        )
        offset += n
    return torch.cat(srcs), torch.cat(dsts), torch.cat(gids)


def dense_triplet_index(
    pair_index: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The persistent triplet set: the full line graph of the dense pairs.

    This is the index of the redundant bond-angle field.  It is a function of
    the atom counts alone -- no distance, no cutoff, no neighbour rank enters
    it -- which is exactly the property the angular channel needs: the number
    and identity of angular state variables must not change as the
    coordinates denoise, or there is no persistent variable to diffuse.  Build
    it once per batch or per sampling trajectory and carry it through.

    Returns ``(lg_src, lg_dst, triplet_graph_id)``, where ``lg_src`` and
    ``lg_dst`` index the *parent edge* list (so a triplet's identity is the
    ordered pair of bonds it joins) and ``triplet_graph_id`` says which
    crystal each triplet belongs to.

    Cost is the honest one: with a dense ``N^2`` pair graph this is ``O(N^3)``
    triplets per crystal.  For the cell sizes used here that is affordable and
    is meant to be benchmarked rather than pruned away -- reintroducing a
    geometry-dependent membership rule to save memory would quietly undo the
    persistence this function exists to provide.
    """
    src, dst, edge_graph_id = pair_index
    lg_src, lg_dst = _line_graph_edges(src, dst, num_nodes, allowed=None)
    triplet_graph_id = edge_graph_id[lg_src]
    if not torch.equal(triplet_graph_id, edge_graph_id[lg_dst]):
        raise RuntimeError(
            "line-graph edge crossed a crystal boundary: the pair index is "
            "not block-diagonal by crystal"
        )
    return lg_src, lg_dst, triplet_graph_id


def _knn_mask(
    dist: torch.Tensor, dst: torch.Tensor, num_nodes: int, k: int
) -> torch.Tensor:
    """Boolean mask keeping the ``k`` shortest edges incident on each dst."""
    if k <= 0:
        return torch.ones_like(dist, dtype=torch.bool)
    # Sort edges by (dst, distance) so each dst's edges are contiguous and
    # ordered; the within-group rank then gives the neighbour ranking.
    order = torch.argsort(dist, stable=True)
    order = order[torch.argsort(dst[order], stable=True)]
    sorted_dst = dst[order]
    counts = torch.bincount(sorted_dst, minlength=num_nodes)
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(dist.numel(), device=dist.device) - starts[sorted_dst]
    mask = torch.zeros_like(dist, dtype=torch.bool)
    mask[order] = rank < k
    return mask


# 27 candidate periodic images for minimum-image resolution. Index 13 is the
# (0, 0, 0) offset, given the [-1, 0, 1] cartesian-product ordering.
_ZERO_OFFSET = 13


def _image_offsets(device, dtype):
    r = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=dtype)
    return torch.cartesian_prod(r, r, r)  # (27, 3)


def minimum_image_geometry(
    frac: torch.Tensor,
    lattice: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_graph_id: torch.Tensor,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Return wrapped Δf, min-image Δf, Cartesian vec, dist, image.

    Module-level because training needs the *clean* pair vectors before it can
    call the denoiser at all -- the clean angular field is built from them --
    and a second copy of minimum-image resolution living in the training
    script is exactly the kind of duplication that drifts.

    ``image`` is the integer cell offset ``n`` this resolution settled on,
    i.e. the one for which ``Δf = f[dst] - f[src] + n``.  The legacy angular
    target needs it: re-applying the same ``n`` to the clean structure is what
    makes that target the corruption of one fixed triplet identity instead of
    a comparison between two different neighbours.
    """
    raw = frac[dst] - frac[src]
    df = wrap_diff(raw)
    offsets = _image_offsets(frac.device, frac.dtype)  # (27, 3)
    cand = df.unsqueeze(1) + offsets.unsqueeze(0)  # (E, 27, 3)
    lat_e = lattice[edge_graph_id]  # (E, 3, 3)
    cart = torch.einsum("eoi,eij->eoj", cand, lat_e)  # (E, 27, 3)
    d_all = cart.norm(dim=-1)  # (E, 27)
    # A self-pair must not resolve to the zero image (distance 0); force it
    # onto the nearest *translated* copy instead.
    self_edge = src == dst
    if bool(self_edge.any()):
        d_all = d_all.clone()
        d_all[self_edge, _ZERO_OFFSET] = float("inf")
    best = d_all.argmin(dim=1)  # (E,)
    idx = best.view(-1, 1, 1).expand(-1, 1, 3)
    r = cart.gather(1, idx).squeeze(1)  # (E, 3)
    # The fractional difference for the *same* image, which is what the
    # coordinate score head combines.
    df_min = cand.gather(1, idx).squeeze(1)  # (E, 3)
    # cand = (raw - round(raw)) + offset, so the total integer shift is:
    image = offsets[best] - torch.round(raw)  # (E, 3)
    return df, df_min, r, d_all.gather(1, best.view(-1, 1)).squeeze(1), image


class TurnHarmonics(nn.Module):
    """Periodic encoding of an angular state stored in turns.

    ``[sin(2 pi k phi), cos(2 pi k phi)]`` for ``k = 1..order``.  Periodic in
    ``phi`` with unit period by construction, so a state that noise has
    carried past 1 (or below 0) encodes to the same feature as its wrapped
    representative, and two distinct points of the circle never collide the
    way they would under an encoder that folds through ``acos``.

    Parameter-free, like the Fourier features on Δf that the pair channel
    already uses.
    """

    def __init__(self, order: int = 8):
        super().__init__()
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}")
        self.order = int(order)

    @property
    def out_features(self) -> int:
        return 2 * self.order

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        k = torch.arange(
            1, self.order + 1, device=phi.device, dtype=phi.dtype
        )
        ang = TWO_PI * phi.view(-1, 1) * k.view(1, -1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def _angle_state_basis_layers(
    kind, harmonics, embedding_features, hidden
):
    """Layers expanding the diffused angular state to a hidden feature."""
    if kind != "fourier":
        raise ValueError(
            f"angle_state_basis must be one of {ANGLE_STATE_BASES}, "
            f"got {kind!r}"
        )
    basis = TurnHarmonics(order=harmonics)
    return [
        basis,
        MLPLayer(basis.out_features, embedding_features),
        MLPLayer(embedding_features, hidden),
    ]


def _angle_basis_layers(kind, triplet_bins, embedding_features, hidden):
    """Layers expanding a bond-angle cosine to a hidden-size feature.

    ``cosine_rbf`` is ALIGNN's own representation and is left byte-for-byte
    as it was; ``fourier`` swaps in the learnable Fourier basis on theta that
    this repository already carries, and exists only for the A6 ablation.
    DimeNet's joint spherical Fourier-Bessel distance-angle basis is *not*
    implemented here — see the ablation notes.
    """
    if kind == "fourier":
        order = max(1, (triplet_bins - 1) // 2)
        basis = FourierAngular(order=order)
        n_in = basis.out_features
    else:
        basis = RBFExpansion(vmin=-1.0, vmax=1.0, bins=triplet_bins)
        n_in = triplet_bins
    return [
        basis,
        MLPLayer(n_in, embedding_features),
        MLPLayer(embedding_features, hidden),
    ]


class ALIGNNCSPDenoiser(nn.Module):
    """Predict (coordinate score, lattice noise) for a noised crystal."""

    def __init__(
        self,
        hidden_features: int = 256,
        embedding_features: int = 128,
        alignn_layers: int = 3,
        gcn_layers: int = 3,
        fourier_k: int = 10,
        rbf_bins: int = 64,
        triplet_bins: int = 40,
        rbf_cutoff: float = 10.0,
        knn: int = 12,
        num_species: int = 120,
        num_steps: int = 1000,
        score_channels: int = 32,
        angle_mode: Optional[str] = None,
        angle_diffusion: Optional[bool] = None,
        angle_feedback: bool = True,
        topology: str = "knn",
        radius_cutoff: float = 5.0,
        envelope_exponent: int = 5,
        gate_pair_messages: bool = False,
        angle_basis: str = "cosine_rbf",
        angle_state_basis: str = "fourier",
        angle_state_harmonics: int = 8,
    ):
        """Build the denoiser.

        Parameters beyond the original set, all defaulting to the original
        behaviour:

        angle_mode
            ``"off"`` (default), ``"derived_aux"`` or ``"independent"``; see
            the module docstring.  ``"independent"`` makes ``theta_state`` and
            ``triplet_index`` mandatory arguments of :meth:`forward`.
        angle_diffusion
            Deprecated predecessor of ``angle_mode``, kept so that configs and
            checkpoints written before it keep loading.  ``True`` resolves to
            ``"derived_aux"`` and can never resolve to ``"independent"``.
            Ignored when ``angle_mode`` is given.
        angle_feedback
            Whether the angular features are allowed to reach the bond (and
            hence atom, coordinate and lattice) representations.  ``False`` is
            the coupling control: angular supervision on a shared trunk with
            the architectural coupling removed.  Note that the reverse
            dependence survives -- the line-graph convolution still updates
            the angular features from the bond features, so ``(F, L)`` still
            reaches the angular prediction.
        topology
            ``"knn"`` keeps the original rule — a bond may join a triplet if
            it is among the ``knn`` shortest bonds at its destination atom.
            ``"radius"`` replaces it with every bond shorter than
            ``radius_cutoff``, each weighted by the DimeNet envelope, with
            triplets weighted by the product of their two bonds' weights.
        radius_cutoff, envelope_exponent
            Cutoff radius and polynomial order of that envelope.  The default
            5 A sits between this repository's own three-body cutoff (3.5 A)
            and DimeNet's molecular cutoff (5 A), and is close to the radius
            the baseline's 12 nearest neighbours actually span in a crystal,
            which keeps the A1-vs-A3 comparison fair.
        gate_pair_messages
            Also weight the *pair* channel — the atom-graph messages and the
            per-edge terms of the coordinate score — by ``s_ij``.  The pair
            graph is dense rather than neighbour-ranked, so nothing is ever
            inserted or deleted there and this is not needed for continuity;
            it is the fuller reading of "smoothly vanishing pair
            interactions" and is switched on by the smooth-topology
            ablations.
        angle_basis
            ``"cosine_rbf"`` is ALIGNN's own angular representation and is
            what every primary experiment uses.  ``"fourier"`` is reserved
            for the A6 basis ablation.  This encodes the *geometry-derived*
            angle and has no effect under ``angle_mode="independent"``, where
            the line-graph feature starts from the diffused state instead.
        angle_state_basis, angle_state_harmonics
            Encoding of the independently diffused angular state: sine/cosine
            harmonics of the state in turns, ``angle_state_harmonics`` of
            them.  Periodic in the state itself, which the geometric bases
            are not.
        """
        super().__init__()
        if topology not in TOPOLOGIES:
            raise ValueError(
                f"topology must be one of {TOPOLOGIES}, got {topology!r}"
            )
        if angle_basis not in ANGLE_BASES:
            raise ValueError(
                f"angle_basis must be one of {ANGLE_BASES}, "
                f"got {angle_basis!r}"
            )
        if angle_state_basis not in ANGLE_STATE_BASES:
            raise ValueError(
                f"angle_state_basis must be one of {ANGLE_STATE_BASES}, "
                f"got {angle_state_basis!r}"
            )
        if gate_pair_messages and topology != "radius":
            raise ValueError(
                "gate_pair_messages requires topology='radius'; the gate is "
                "the radius envelope"
            )
        self.hidden_features = hidden_features
        self.fourier_k = fourier_k
        self.knn = knn
        self.num_steps = num_steps
        self.angle_mode = resolve_angle_mode(angle_mode, angle_diffusion)
        #: Retained under its old name so checkpoint metadata, the analysis
        #: scripts and existing tests that predate ``angle_mode`` still read
        #: "is there an angular channel at all".  It no longer says *which*.
        self.angle_diffusion = self.angle_mode != "off"
        self.angle_feedback = angle_feedback
        self.topology = topology
        self.radius_cutoff = radius_cutoff
        self.gate_pair_messages = gate_pair_messages
        self.angle_basis = angle_basis
        self.angle_state_basis = angle_state_basis
        self.angle_state_harmonics = angle_state_harmonics

        self.species_embedding = nn.Embedding(num_species, hidden_features)

        self.time_mlp = nn.Sequential(
            nn.Linear(embedding_features, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, hidden_features),
        )
        # The lattice head has to see the current lattice state explicitly.
        self.lattice_mlp = nn.Sequential(
            nn.Linear(7, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, hidden_features),
        )
        self.embedding_features = embedding_features

        # Edge features: RBF of minimum-image distance + Fourier of Δf.
        self.rbf = RBFExpansion(vmin=0.0, vmax=rbf_cutoff, bins=rbf_bins)
        edge_in = rbf_bins + 6 * fourier_k
        self.edge_embedding = nn.Sequential(
            MLPLayer(edge_in, embedding_features),
            MLPLayer(embedding_features, hidden_features),
        )
        # Two separate questions, because the ablation matrix crosses them.
        #
        # use_line_graph -- are there ALIGNN layers, i.e. does angular
        #   information propagate triplet -> bond -> atom?  This is the
        #   architectural factor.
        # use_triplets -- does the triplet set get built at all?  Needed by
        #   the line graph, and *also* by the angular objective on its own,
        #   which has to evaluate theta_ijk somewhere even when no message
        #   ever travels along a triplet.
        #
        # With neither, the angle encoder is not built and no triplet is
        # constructed, which keeps a plain no-line-graph arm honest on
        # parameter count and free of the cost of building triplets it would
        # then discard.
        self.use_line_graph = alignn_layers > 0
        self.use_triplets = self.use_line_graph or self.angle_diffusion
        # Under ``independent`` the line-graph feature starts from the
        # diffused state, so the geometry-derived angle encoder is not built
        # at all: building it and then not using it would leave dead
        # parameters in the checkpoint and in every parameter count.
        self.angle_embedding = (
            nn.Sequential(
                *_angle_basis_layers(
                    angle_basis,
                    triplet_bins,
                    embedding_features,
                    hidden_features,
                )
            )
            if self.use_triplets and self.angle_mode != "independent"
            else None
        )
        self.angle_state_embedding = (
            nn.Sequential(
                *_angle_state_basis_layers(
                    angle_state_basis,
                    angle_state_harmonics,
                    embedding_features,
                    hidden_features,
                )
            )
            if self.angle_mode == "independent"
            else None
        )
        # DimeNet's polynomial cutoff envelope, already implemented in this
        # repository for the smooth property model; u, u' and u'' all vanish
        # at the cutoff.
        self.envelope = (
            CutoffPolynomial(
                cutoff=radius_cutoff, coeff=float(envelope_exponent)
            )
            if topology == "radius"
            else None
        )

        self.alignn_layers = nn.ModuleList(
            [
                WeightedALIGNNConv(hidden_features, hidden_features)
                for _ in range(alignn_layers)
            ]
        )
        self.gcn_layers = nn.ModuleList(
            [
                WeightedEdgeGatedGraphConv(hidden_features, hidden_features)
                for _ in range(gcn_layers)
            ]
        )

        # Coordinate score head.
        #
        # An MLP straight off the node feature cannot reliably emit a
        # *direction*: ALIGNN's edge-gated convolution lets the edge feature
        # only gate a source-node feature, so the aggregated message carries
        # magnitude far more readily than orientation. (ALIGNN-FF sidesteps
        # this entirely — it never emits a vector, it differentiates a scalar
        # energy.) So the score is assembled from the edge vectors themselves:
        # each edge contributes its fractional offset weighted by a learned
        # scalar, which is direction-correct by construction and stays
        # invariant to a global shift of all coordinates.
        self.score_channels = score_channels
        self.edge_weight_mlp = nn.Sequential(
            nn.Linear(3 * hidden_features, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, score_channels),
        )
        self.score_combine = nn.Linear(score_channels, 1, bias=False)
        self.lattice_head = nn.Sequential(
            nn.Linear(hidden_features, hidden_features),
            nn.SiLU(),
            nn.Linear(hidden_features, 6),
        )
        # Angular denoising head. Reads the line-graph feature of the shared
        # backbone, so nothing about it is a second network: it is one more
        # output head on the representation that already denoises coordinates
        # and lattice.
        self.angle_head = (
            nn.Sequential(
                nn.Linear(hidden_features, hidden_features),
                nn.SiLU(),
                nn.Linear(hidden_features, 1),
            )
            if self.angle_diffusion
            else None
        )

        # Start from a near-zero prediction: diffusion training is much better
        # behaved when the model does not begin by shouting.
        nn.init.zeros_(self.score_combine.weight)
        nn.init.zeros_(self.lattice_head[-1].weight)
        nn.init.zeros_(self.lattice_head[-1].bias)
        if self.angle_head is not None:
            nn.init.zeros_(self.angle_head[-1].weight)
            nn.init.zeros_(self.angle_head[-1].bias)

    # ── geometry ─────────────────────────────────────────────────────────
    def _edge_geometry(
        self,
        frac: torch.Tensor,
        lattice: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_graph_id: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Method form of :func:`minimum_image_geometry`."""
        return minimum_image_geometry(frac, lattice, src, dst, edge_graph_id)

    def _fourier(self, df: torch.Tensor) -> torch.Tensor:
        """Fourier features of a fractional difference (periodic, signed)."""
        k = torch.arange(
            1, self.fourier_k + 1, device=df.device, dtype=df.dtype
        )
        ang = 2.0 * math.pi * df.unsqueeze(-1) * k  # (E, 3, K)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(
            df.shape[0], -1
        )

    # ── the angular channel ──────────────────────────────────────────────
    def _check_angle_state(
        self,
        theta_state: Optional[torch.Tensor],
        triplet_index: Optional[Tuple],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate the independent-mode angular inputs, loudly.

        A silent shape mismatch here would be a scrambled angular field that
        still trains, so every check raises rather than broadcasting.
        """
        if theta_state is None or triplet_index is None:
            raise ValueError(
                "angle_mode='independent' requires both theta_state and "
                "triplet_index; the angular state is an input to the model, "
                "not something it can recover from the geometry"
            )
        if len(triplet_index) != 3:
            raise ValueError(
                "triplet_index must be (lg_src, lg_dst, triplet_graph_id), "
                f"got {len(triplet_index)} tensors"
            )
        lg_src, lg_dst, triplet_graph_id = triplet_index
        if theta_state.dim() != 1:
            raise ValueError(
                f"theta_state must be 1-D (P,), got shape "
                f"{tuple(theta_state.shape)}"
            )
        sizes = {
            "theta_state": theta_state.shape[0],
            "lg_src": lg_src.shape[0],
            "lg_dst": lg_dst.shape[0],
            "triplet_graph_id": triplet_graph_id.shape[0],
        }
        if len(set(sizes.values())) != 1:
            raise ValueError(
                f"angular state and triplet index disagree on size: {sizes}"
            )
        return lg_src, lg_dst, triplet_graph_id

    def _angle_output(
        self,
        z: torch.Tensor,
        r: torch.Tensor,
        lg_src: torch.Tensor,
        lg_dst: torch.Tensor,
        tri_w: Optional[torch.Tensor],
        src: torch.Tensor,
        dst: torch.Tensor,
        image: torch.Tensor,
        edge_graph_id: torch.Tensor,
        triplet_graph_id: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Per-triplet angular prediction, plus what the loss needs with it.

        Identical whichever representation ``z`` came from, so the two arms of
        the line-graph factor differ only in how ``z`` was built and never in
        what is predicted or how it is weighted.

        What travels alongside the prediction differs by mode, and that
        difference is the point:

        ``independent``
            the prediction is a score for a state the caller already holds, so
            only the triplet identity and the message weight come back.  No
            geometry-derived angle is returned -- the model was handed the
            actual stochastic state and has no business reconstructing one.
        ``derived_aux``
            the target does not exist yet, so the angle at the noised
            geometry comes back together with the edge/triplet indices and the
            periodic images they were resolved against, which is what the
            legacy loss builds ``theta_0`` from.
        """
        out: Dict[str, torch.Tensor] = {
            "eps": self.angle_head(z).squeeze(-1),
            "weight": z.new_ones(z.shape[0]) if tri_w is None else tri_w,
            "lg_src": lg_src,
            "lg_dst": lg_dst,
        }
        if self.angle_mode == "independent":
            out["triplet_graph_id"] = triplet_graph_id
            return out
        out.update(
            {
                "theta_t": bond_angle(r[lg_src], r[lg_dst]),
                "src": src,
                "dst": dst,
                "image": image,
                "edge_graph_id": edge_graph_id,
            }
        )
        return out

    # ── forward ──────────────────────────────────────────────────────────
    def forward(
        self,
        frac: torch.Tensor,
        lattice: torch.Tensor,
        lattice_vec6: torch.Tensor,
        atomic_numbers: torch.Tensor,
        natoms: torch.Tensor,
        node_graph_id: torch.Tensor,
        t: torch.Tensor,
        cond_embedding: Optional[torch.Tensor] = None,
        pair_index: Optional[Tuple] = None,
        theta_state: Optional[torch.Tensor] = None,
        triplet_index: Optional[Tuple] = None,
    ) -> Dict[str, torch.Tensor]:
        """One joint denoising evaluation of the whole current state.

        With ``angle_mode="independent"`` the contract is

            D(x_t, F_t, Theta_t, t, c) -> (eps_lattice, eps_frac, eps_angle)

        from a single shared pass: ``Theta_t`` enters as the line-graph
        feature and reaches the coordinate and lattice heads through
        ``triplet -> pair -> atom``, while ``(F_t, L_t)`` reach the angular
        head through the same hierarchy in the other direction.  There is no
        second network and no separate angular denoiser.

        ``cond_embedding`` is a ``(B, hidden_features)`` vector produced by a
        :class:`~alignn.inverse.conditioners.MultiModalConditioner` -- the
        denoiser is deliberately agnostic to which modalities went into it.

        ``theta_state`` is ``(P,)`` in normalised turns and ``triplet_index``
        is ``(lg_src, lg_dst, triplet_graph_id)`` from
        :func:`dense_triplet_index`; both are mandatory in independent mode
        and ignored otherwise.  The state is used exactly as supplied: no path
        through this method overwrites it with, averages it against, or
        projects it onto the angle implied by ``(F_t, L_t)``.

        With ``angle_mode="derived_aux"`` the returned dict instead carries
        the angles at the noised geometry and the indices its legacy target is
        built from.
        """
        num_nodes = frac.shape[0]
        if pair_index is None:
            pair_index = dense_pair_index(natoms)
        src, dst, edge_graph_id = pair_index

        df, df_min, r, dist, image = minimum_image_geometry(
            frac, lattice, src, dst, edge_graph_id
        )

        # Smooth pair relevance s_ij = u(r_ij; r_c). Recomputed from the
        # current coordinates and lattice on every call, which is what makes
        # the topology follow the geometry through reverse diffusion rather
        # than being fixed up front.
        s_edge = None if self.envelope is None else self.envelope(dist)
        edge_w = s_edge if self.gate_pair_messages else None

        # Node features: species + timestep + conditioning + lattice state.
        h = self.species_embedding(atomic_numbers)
        t_emb = self.time_mlp(
            sinusoidal_embedding(
                t.float() / float(self.num_steps) * 1000.0,
                self.embedding_features,
            )
        )
        lat_feat = torch.cat(
            [lattice_vec6, natoms.to(lattice_vec6.dtype).view(-1, 1) / 20.0],
            dim=-1,
        )
        g_emb = t_emb + self.lattice_mlp(lat_feat)
        if cond_embedding is not None:
            g_emb = g_emb + cond_embedding
        h = h + g_emb[node_graph_id]

        # Edge features.
        y = self.edge_embedding(
            torch.cat([self.rbf(dist), self._fourier(df)], dim=-1)
        )

        # Triplet features.
        angle_out: Optional[Dict[str, torch.Tensor]] = None
        z: Optional[torch.Tensor] = None
        lg_src = lg_dst = tri_w = triplet_graph_id = None
        if self.angle_mode == "independent":
            lg_src, lg_dst, triplet_graph_id = self._check_angle_state(
                theta_state, triplet_index
            )
            # Relevance for *every* persistent triplet, and no `allowed`
            # mask anywhere: zero relevance silences a message, it does not
            # delete an angular variable.  The set of variables is fixed for
            # the whole trajectory by construction.
            tri_w = (
                None
                if s_edge is None
                else triplet_relevance(s_edge, lg_src, lg_dst)
            )
            # The line-graph feature *is* the diffused state, encoded
            # periodically. Nothing derives it from r.
            z = self.angle_state_embedding(theta_state)
        elif self.use_triplets:
            if s_edge is None:
                # Original topology: a bond may join a triplet if it is among
                # the k shortest at its destination atom.
                allowed = _knn_mask(dist, dst, num_nodes, self.knn)
            else:
                # Radius candidate set. s_ij is exactly zero at and beyond
                # r_c, so dropping those bonds removes only terms that
                # already contributed nothing.
                allowed = s_edge > 0.0
            lg_src, lg_dst = _line_graph_edges(
                src, dst, num_nodes, allowed=allowed
            )
            # ReaxFF-style product gate: an angle fades out when either of
            # its two bonds does.
            tri_w = (
                None
                if s_edge is None
                else triplet_relevance(s_edge, lg_src, lg_dst)
            )
            z = self.angle_embedding(torch_bond_cosines(r[lg_src], r[lg_dst]))

        if self.use_line_graph:
            # The coupling control: keep the angular features evolving and
            # supervised, but stop them from reaching the bond representation.
            conv_tri_w = tri_w
            if not self.angle_feedback:
                conv_tri_w = z.new_zeros(z.shape[0])
            for layer in self.alignn_layers:
                h, y, z = layer.forward_tensors(
                    src,
                    dst,
                    num_nodes,
                    lg_src,
                    lg_dst,
                    y.shape[0],
                    h,
                    y,
                    z,
                    edge_w,
                    conv_tri_w,
                )
            if self.angle_head is not None:
                angle_out = self._angle_output(
                    z,
                    r,
                    lg_src,
                    lg_dst,
                    tri_w,
                    src,
                    dst,
                    image,
                    edge_graph_id,
                    triplet_graph_id,
                )
        for layer in self.gcn_layers:
            h, y = layer.forward_tensors(src, dst, num_nodes, h, y, edge_w)

        if self.angle_head is not None and not self.use_line_graph:
            # No line graph, so there is no evolved triplet representation to
            # read.  Build one additively from the two bonds the angle is
            # between, plus the angle (or angular state) itself, at the
            # deepest point the pair trunk reaches -- which is what lets the
            # angular loss shape the whole trunk rather than only the edge
            # embedding, and what gives (F, L) -> eps_angle a forward path
            # even here.  No parameters are introduced, so this arm matches
            # the line-graph one exactly on parameter count.
            z = z + y[lg_src] + y[lg_dst]
            angle_out = self._angle_output(
                z,
                r,
                lg_src,
                lg_dst,
                tri_w,
                src,
                dst,
                image,
                edge_graph_id,
                triplet_graph_id,
            )

        # Coordinate score: sum the fractional edge offsets into their
        # destination atom, each weighted by a learned per-edge scalar.
        w = self.edge_weight_mlp(
            torch.cat([h[src], h[dst], y], dim=-1)
        )  # (E, C)
        if edge_w is not None:
            # Same continuity requirement as the messages: a pair leaving the
            # cutoff must stop contributing smoothly, not abruptly.
            w = w * edge_w.view(-1, 1)
        contrib = w.unsqueeze(-1) * df_min.unsqueeze(1)  # (E, C, 3)
        per_node = scatter_sum(contrib, dst, num_nodes)  # (N, C, 3)
        eps_frac = self.score_combine(per_node.transpose(1, 2)).squeeze(
            -1
        )  # (N, 3)

        pooled = scatter_mean(h, node_graph_id, int(natoms.shape[0]))
        eps_lattice = self.lattice_head(pooled)
        out: Dict = {"eps_frac": eps_frac, "eps_lattice": eps_lattice}
        if angle_out is not None:
            out["angle"] = angle_out
        return out
