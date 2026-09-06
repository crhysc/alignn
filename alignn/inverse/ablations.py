"""Named configurations for the angular ablation suites.

The point of this extension is not to obtain one better model, it is to
separate claims that a single "it improved" number cannot.

The **A suite** asks three of them:

1. does an **explicit three-body denoising objective** help, over and above
   angles being an ordinary ALIGNN input feature?
2. does **continuously varying interaction topology** help in the noisy
   regime, independently of any angular objective?
3. does it matter that the angular channel is **coupled back** into the
   coordinate/lattice pathway, rather than merely supervised alongside it?

The **B suite** asks a fourth, which the A suite cannot: does it matter that
the angular channel is a *state* of the diffusion process rather than a target
derived from the coordinate one?  In the A arms there is no ``Theta_t`` to
speak of -- the objective is read off the ``(F, L)`` corruption.  In the B arms
the bond-angle field is independently corrupted on a persistent triplet index,
jointly denoised with the other two channels, and thrown away at readout.  See
:data:`ANGLE_STATE`.

Every entry below is a keyword dict for
:class:`alignn.inverse.denoiser.ALIGNNCSPDenoiser`.  They differ *only* in the
switches under test — hidden size, depth, schedule, optimiser, data splits and
seed policy come from the training script and must be held fixed across a
comparison for it to mean anything.

    A0  (A, F, L)                      current model, no angular objective
    A1  (A, F, L, Theta)               + explicit angular denoising
    A2  (A, F, L) + smooth topology    smooth graph, no angular objective
    A3  (A, F, L, Theta) + smooth      the proposed model
    A4  A3 with the coupling cut       control: auxiliary supervision only
    A6  A3 with a Fourier angle basis  angular-representation ablation

A5 in the design brief — hard kNN versus the smooth radius graph — is a
*comparison*, not a fifth configuration: it is A1 against A3 (and A0 against
A2), which is why there is no ``"A5"`` key.  :data:`COMPARISONS` spells out
which pair of runs answers which question.

    B0  (F, L)                         baseline again (= A0)
    B1  (F, L) + derived angle target  the A-suite objective (= A3)
    B2  (F, L, Theta), coupling cut    control: is it just a second task?
    B3  (F, L, Theta), fully coupled   the proposed model

Atom types are not diffused in this implementation.  The generator is
conditioned on composition and solves crystal structure prediction, so the
state is really ``(F, L)`` and, in the B arms, ``(F, L, Theta)``; the ``A`` in
the A-suite names is kept only to match the design brief's notation.  Note
that ``Theta`` is a *redundant* representation of geometry the crystal already
has, not an additional physical degree of freedom: the generated structure is
read from ``(F_0, L_0)`` alone.
"""

from __future__ import annotations

from typing import Dict

__all__ = [
    "ABLATIONS",
    "ANGLE_STATE",
    "ANGLE_STATE_COMPARISONS",
    "ANGLE_STATE_DESCRIPTIONS",
    "COMPARISONS",
    "MATRIX",
    "MATRIX_COMPARISONS",
    "MATRIX_DESCRIPTIONS",
    "MATRIX_STATE",
    "MATRIX_STATE_COMPARISONS",
    "MATRIX_STATE_DESCRIPTIONS",
    "all_cells",
    "matrix_cells",
    "ablation_config",
    "ablation_names",
    "describe",
]

_SMOOTH = {
    "topology": "radius",
    "gate_pair_messages": True,
}

ABLATIONS: Dict[str, Dict] = {
    "A0": {
        "angle_diffusion": False,
        "topology": "knn",
        "gate_pair_messages": False,
        "angle_feedback": True,
    },
    "A1": {
        "angle_diffusion": True,
        "topology": "knn",
        "gate_pair_messages": False,
        "angle_feedback": True,
    },
    "A2": {
        "angle_diffusion": False,
        "angle_feedback": True,
        **_SMOOTH,
    },
    "A3": {
        "angle_diffusion": True,
        "angle_feedback": True,
        **_SMOOTH,
    },
    "A4": {
        "angle_diffusion": True,
        "angle_feedback": False,
        **_SMOOTH,
    },
    "A6": {
        "angle_diffusion": True,
        "angle_feedback": True,
        "angle_basis": "fourier",
        **_SMOOTH,
    },
}

#: What each ablation is for, and which contrast it belongs to.
DESCRIPTIONS: Dict[str, str] = {
    "A0": "baseline: current ALIGNN 2.0 diffusion, angles as features only",
    "A1": "explicit angular denoising, baseline kNN line-graph topology",
    "A2": "smooth radius topology, no angular denoising objective",
    "A3": "proposed: explicit angular denoising + smooth topology",
    "A4": "control: angular objective with the angle->bond coupling removed",
    "A6": "A3 with the Fourier angular basis instead of ALIGNN's cosine RBF",
}

COMPARISONS = {
    "does explicit angular denoising help": ("A0", "A1"),
    "does smooth topology alone help": ("A0", "A2"),
    "do the two together help": ("A0", "A3"),
    "is the coupling doing the work (not just auxiliary loss)": ("A4", "A3"),
    "A5: hard kNN vs smooth radius, with angles on": ("A1", "A3"),
    "A5: hard kNN vs smooth radius, with angles off": ("A0", "A2"),
    "A6: does the angular basis matter": ("A3", "A6"),
}


# ---------------------------------------------------------------------------
# The redundant bond-angle *field*
# ---------------------------------------------------------------------------
#
# The A suite above asks whether explicit angular supervision helps.  It gets
# that supervision from a target *derived* from the (F, L) corruption, because
# under the sparse geometric triplet rule there is no persistent angular
# variable to diffuse.  Preliminary reconstruction results say even that
# weaker inductive bias improves nearly every benchmark, which is why none of
# it is deleted here.
#
# The B suite asks the stronger question.  With a persistent triplet index the
# angular field *can* be a genuine state: independently corrupted, jointly
# denoised, discarded at readout.  The claim under test is no longer "predict
# bond angles too" but:
#
#     an ALIGNN denoiser can improve reconstruction by jointly denoising
#     several independently corrupted, redundant geometric representations of
#     the same crystal, letting information cross between them at every
#     reverse step.
#
# Two comparisons carry it.  ``B1`` vs ``B3`` asks whether promoting angles
# from a derived auxiliary target to an actual member of the stochastic state
# buys anything.  ``B2`` vs ``B3`` asks whether cross-representation coupling
# is what does the work, or whether a second denoising task on a shared trunk
# would have done the same.
#
# ``B0`` and ``B1`` are deliberately *identical* to ``A0`` and ``A3``, not
# merely similar: the B suite has to stand on its own, and re-deriving the two
# arms it shares with the A suite would invite them to drift apart.
ANGLE_STATE: Dict[str, Dict] = {
    "B0": dict(ABLATIONS["A0"]),
    "B1": {
        "angle_mode": "derived_aux",
        "angle_feedback": True,
        **_SMOOTH,
    },
    "B2": {
        "angle_mode": "independent",
        "angle_feedback": False,
        **_SMOOTH,
    },
    "B3": {
        "angle_mode": "independent",
        "angle_feedback": True,
        **_SMOOTH,
    },
}

ANGLE_STATE_DESCRIPTIONS: Dict[str, str] = {
    "B0": "baseline: state is (F, L); angles are ordinary ALIGNN features "
    "(= A0)",
    "B1": "derived angular auxiliary objective, no angular state (= A3)",
    "B2": "control: Theta is an independent state, but its forward path to "
    "the pair/atom channels is severed; (F, L) -> eps_angle survives",
    "B3": "proposed: state is (F, L, Theta), independently corrupted, "
    "persistent triplets, smooth relevance gates, one joint denoiser",
}

#: Which pair of runs answers which question about the angular *field*.
ANGLE_STATE_COMPARISONS = {
    "does an angular state beat an angular target": ("B1", "B3"),
    "is cross-representation coupling doing the work": ("B2", "B3"),
    "does the angular channel help at all": ("B0", "B3"),
    "does the derived objective help (the earlier result)": ("B0", "B1"),
}

#: Secondary controls for the B suite, none of which is a fifth arm.
#:
#: * **smooth topology alone** is ``A2``: it is already an arm, and adding a
#:   second name for it would only invite the two to diverge.
#: * **angular loss weighting** is ``--angle-loss-weighting {uniform,
#:   relevance}`` on ``B3``.  It is a *training* flag, not a denoiser
#:   configuration, and that is the point: message relevance and supervision
#:   relevance are separate design choices, and one switch must never move
#:   both.  Neither setting changes which angular variables exist.
#: * **state representation** is ``--angle-state-basis`` / the A6 basis
#:   ablation, if that representation question is still being run.
#:
#: Deliberately absent: any consistency penalty pulling Theta_t towards
#: g(F_t, L_t).  The primary model must not have one -- intermediate
#: disagreement between the two representations is what it is being asked to
#: resolve, and penalising it would answer a different question.  It is a
#: later ablation if anyone wants it, not a component of B3.
ANGLE_STATE_CONTROLS = {
    "smooth topology alone": "A2",
    "uniform vs relevance angular loss": "B3 with --angle-loss-weighting",
    "angular state representation": "B3 with --angle-state-basis",
}


#: The line-graph x bond-angle-diffusion factorial.
#:
#: This is a *reading* of the table above, not an addition to it: every cell
#: names an existing switch set plus the depth that realises it, so nothing new
#: is configured here.  The point is that the manuscript's two claims about
#: three-body information -- that the line graph earns its place, and that
#: making angles a denoised variable is a good inductive bias -- were tested
#: separately and never crossed.  Crossed, they ask the question neither
#: answers alone: does the angular objective still buy anything once the
#: architecture that carries angles is gone?
#:
#: Two properties make the cells comparable.
#:
#: * **Convolution budget.**  Three ALIGNN layers are six edge-gated
#:   convolutions plus three pair convolutions; the no-line-graph arms spend
#:   the same nine on the pair graph.  This is the manuscript's own control.
#: * **Continuity travels with the objective, not beside it.**  ``A3`` swaps
#:   the hard kNN triplet rule for the radius envelope, which adds *no*
#:   parameters and changes no module (``CutoffPolynomial`` holds none) -- it
#:   makes theta a continuous function of the coordinates, which is what a
#:   denoising target on theta requires in the first place.  Under hard kNN
#:   the triplet set jumps when two neighbours swap rank, so theta is
#:   discontinuous in f and a score with respect to it is not well defined.
#:   Treating the topology as a third factor would therefore cross a
#:   configuration (``A1``) that is not coherent, which is why it rides with
#:   the angular column instead.
MATRIX: Dict[str, Dict] = {
    "neither": {
        "config": "nolg",
        "ablation": "A0",
        "alignn_layers": 0,
        "gcn_layers": 9,
    },
    "line graph": {
        "config": "A0",
        "ablation": "A0",
        "alignn_layers": 3,
        "gcn_layers": 3,
    },
    "angle diffusion": {
        "config": "nolg_ad",
        "ablation": "A3",
        "alignn_layers": 0,
        "gcn_layers": 9,
    },
    "both": {
        "config": "A3",
        "ablation": "A3",
        "alignn_layers": 3,
        "gcn_layers": 3,
    },
}

MATRIX_DESCRIPTIONS: Dict[str, str] = {
    "neither": "no angular channel at all; nine pair-graph convolutions "
    "(manuscript Table 3, arm B)",
    "line graph": "angles as ALIGNN input features, no angular objective "
    "(manuscript Table 3, arm A; = A0)",
    "angle diffusion": "the angular denoising objective with no line graph: "
    "triplets are built and supervised, but no message travels along one, so "
    "the coupling to coordinates is through the shared trunk's gradient only",
    "both": "angles as features and as a denoised variable, coupled through "
    "angles -> bonds -> atoms (= A3, the proposed model)",
}

#: Main effects at each level of the other factor, then the joint effect.  The
#: two line-graph rows and the two angle-diffusion rows are what a 2x2 is for:
#: if the effect of one factor differs between levels of the other, the two
#: mechanisms are not independent and neither main effect alone is the answer.
MATRIX_COMPARISONS = {
    "line graph, without angle diffusion": ("neither", "line graph"),
    "line graph, with angle diffusion": ("angle diffusion", "both"),
    "angle diffusion, without a line graph": ("neither", "angle diffusion"),
    "angle diffusion, with a line graph": ("line graph", "both"),
    "both together, against neither": ("neither", "both"),
}

#: Known, accepted limitation of the depth-matched budget above: it is
#: parameter-matched, not compute-matched.  A line-graph layer holds the same
#: parameters as two pair convolutions but runs its edge update over the
#: triplet set, which on a real 64-crystal Alexandria batch outnumbers the
#: pairs 5.4 to 1 -- measured on a GB10, the line-graph cells (`line graph`,
#: `both`) cost 1.50x the wall-clock per training step of the no-line-graph
#: ones (`neither`, `angle diffusion`) at this matched parameter count.
#: Levelling compute instead would need a second, differently-depthed 2x2 and
#: doubles the run count for a difference this harness reports more simply:
#: analyze.py sums each cell's own measured wall-clock into GPU-hours, so the
#: asymmetry is visible as a number next to every result rather than
#: papered over or re-run away.


#: The same 2x2 with the angular factor promoted from the derived auxiliary
#: target to an *independently diffused* angular state.
#:
#: :data:`MATRIX` above crosses the line graph with ``A3``, and ``A3`` is
#: ``angle_mode="derived_aux"``: a per-triplet regression of the angular
#: displacement the ``(F, L)`` corruption happened to induce, with no forward
#: kernel and no state of its own (``B1`` in the table above).  On JARVIS
#: Supercon-3D that arm reproduced the sibling suite's null: no change in the
#: structural loss, and an angular loss that sits at ~0.28 from epoch 300
#: onwards even while the network memorises the coordinate noise.  Whatever
#: that says, it says nothing about the claim the B suite exists for.
#:
#: This matrix therefore keeps the two non-angular cells *identical* to
#: :data:`MATRIX` -- same config names, so a run tree that already holds
#: them is reused rather than retrained -- and replaces the two angular
#: cells with ``B3``: the bond-angle field as a third diffusion state,
#: independently corrupted on a persistent triplet index, jointly denoised,
#: discarded at readout.  Continuity again rides with the angular column
#: (``B3`` carries the radius topology and the gate) for the reason given
#: above :data:`MATRIX`.
#:
#: Parameter-matched in the same sense as :data:`MATRIX`: the two angular
#: cells agree exactly with each other (the angular-state embedding adds the
#: same weights whether or not a line graph is present), and the whole
#: matrix sits within a ~3 percent spread.
MATRIX_STATE: Dict[str, Dict] = {
    "neither": dict(MATRIX["neither"]),
    "line graph": dict(MATRIX["line graph"]),
    "angle state": {
        "config": "nolg_b3",
        "ablation": "B3",
        "alignn_layers": 0,
        "gcn_layers": 9,
    },
    "line graph + angle state": {
        "config": "B3",
        "ablation": "B3",
        "alignn_layers": 3,
        "gcn_layers": 3,
    },
}

MATRIX_STATE_DESCRIPTIONS: Dict[str, str] = {
    "neither": MATRIX_DESCRIPTIONS["neither"],
    "line graph": MATRIX_DESCRIPTIONS["line graph"],
    "angle state": "the bond-angle field as an independently diffused state "
    "with no line graph: the persistent triplet set is embedded, supervised "
    "with a score-matching loss, and coupled to coordinates through the "
    "shared trunk only (= B3 at alignn_layers=0)",
    "line graph + angle state": "the proposed model: state is (F, L, Theta), "
    "independently corrupted, persistent triplets, smooth relevance gates, "
    "one joint denoiser, coupled through angles -> bonds -> atoms (= B3)",
}

MATRIX_STATE_COMPARISONS = {
    "line graph, without an angle state": ("neither", "line graph"),
    "line graph, with an angle state": (
        "angle state",
        "line graph + angle state",
    ),
    "angle state, without a line graph": ("neither", "angle state"),
    "angle state, with a line graph": (
        "line graph",
        "line graph + angle state",
    ),
    "both together, against neither": ("neither", "line graph + angle state"),
}

#: Every 2x2 this module defines, by name.  ``"parameter"`` is
#: :data:`MATRIX`; ``"state"`` is :data:`MATRIX_STATE`.
_MATRICES: Dict[str, Dict[str, Dict]] = {
    "parameter": MATRIX,
    "state": MATRIX_STATE,
}


def matrix_cells(name: str = "parameter") -> Dict[str, Dict]:
    """The cells of one named 2x2.  ``all_cells()`` is ``matrix_cells()``."""
    if name not in _MATRICES:
        raise KeyError(
            f"unknown matrix {name!r}; available: {', '.join(_MATRICES)}"
        )
    return dict(_MATRICES[name])


def all_cells() -> Dict[str, Dict]:
    """All four cells, keyed by label.  Thin wrapper so callers do not care
    whether the matrix is one dict or a union of several."""
    return dict(MATRIX)


def _registry() -> Dict[str, Dict]:
    """Every named configuration, A suite and B suite together."""
    return {**ABLATIONS, **ANGLE_STATE}


def ablation_names() -> list:
    """Sorted names of every named ablation, for a CLI ``choices=``."""
    return sorted(_registry())


def ablation_config(name: str) -> Dict:
    """Denoiser keyword arguments for one named ablation."""
    key = name.upper()
    registry = _registry()
    if key not in registry:
        raise KeyError(
            f"unknown ablation {name!r}; available: "
            f"{', '.join(sorted(registry))} "
            "(A5 is the A1-vs-A3 comparison, not a configuration)"
        )
    return dict(registry[key])


def describe(name: str) -> str:
    """One-line description of a named ablation."""
    key = name.upper()
    return {**DESCRIPTIONS, **ANGLE_STATE_DESCRIPTIONS}[key]
