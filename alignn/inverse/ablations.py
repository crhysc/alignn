"""Named configurations for the angular-diffusion ablation suite.

The point of this extension is not to obtain one better model, it is to
separate three claims that a single "it improved" number cannot:

1. does an **explicit three-body denoising objective** help, over and above
   angles being an ordinary ALIGNN input feature?
2. does **continuously varying interaction topology** help in the noisy
   regime, independently of any angular objective?
3. does it matter that the angular channel is **coupled back** into the
   coordinate/lattice pathway, rather than merely supervised alongside it?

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

Atom types are not diffused in this implementation.  The generator is
conditioned on composition and solves crystal structure prediction, so the
state is really ``(F, L)`` and, with these switches, ``(F, L, Theta)``; the
``A`` in the names is kept only to match the design brief's notation.
"""

from __future__ import annotations

from typing import Dict

__all__ = [
    "ABLATIONS",
    "COMPARISONS",
    "MATRIX",
    "MATRIX_COMPARISONS",
    "MATRIX_COMPUTE",
    "MATRIX_COMPUTE_COMPARISONS",
    "MATRIX_COMPUTE_DESCRIPTIONS",
    "MATRIX_DESCRIPTIONS",
    "all_cells",
    "ablation_config",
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


#: Pair-graph depth at which the no-line-graph cells match the line-graph ones
#: on *compute* rather than on parameters.
#:
#: MEASURED on a GB10 over a real 64-crystal Alexandria batch (299 atoms, 1497
#: pairs), as a full forward+backward+optimiser step, not estimated:
#:
#:     line graph   3/3   3.7899 M   19.9 ms/step        <- targets
#:     both         3/3   3.8559 M   21.4 ms/step
#:
#:     neither         0/16   6.0607 M   18.6 ms   0.94x its target
#:     angle diffusion 0/16   6.1658 M   21.9 ms   1.02x its target
#:
#: 16 is a compromise, and deliberately one number rather than two.  Matched
#: individually the two cells want different depths -- 18 without the angular
#: objective and 15 with it, because the objective carries its own cost -- but
#: then the two cells of the no-line-graph row would differ in depth, and the
#: angular contrast *within* that row would be confounded with a three-layer
#: depth change.  One depth keeps the factorial clean at the price of matching
#: compute to 6% instead of 2%.
COMPUTE_MATCHED_GCN = 16

#: The same 2x2, with COMPUTE held level instead of parameters.
#:
#: Depth cannot normalise both at once.  A line-graph layer holds the same
#: parameters as two pair convolutions but runs its edge update over triplets,
#: which outnumber pairs 5.4 to 1 on a real batch -- so the line graph costs
#: 1.50x per step at equal parameters, and buying that back with pair depth
#: costs +59.9% parameters.  The two matrices carry the two confounds:
#:
#:   MATRIX          parameters level (+-1.03%), line-graph cells get 1.5x the
#:                   compute.  A line-graph win could be the extra compute.
#:   MATRIX_COMPUTE  compute level (+-6%), no-line-graph cells get 1.6x the
#:                   parameters.  A line-graph win is then the stronger claim,
#:                   but a line-graph loss becomes ambiguous.
#:
#: Run both.  They share their two line-graph cells, so the pair costs only two
#: extra trainings rather than four.
MATRIX_COMPUTE: Dict[str, Dict] = {
    "neither (compute)": {
        "config": "nolg_d16",
        "ablation": "A0",
        "alignn_layers": 0,
        "gcn_layers": COMPUTE_MATCHED_GCN,
    },
    "line graph": dict(MATRIX["line graph"]),
    "angle diffusion (compute)": {
        "config": "nolg_ad_d16",
        "ablation": "A3",
        "alignn_layers": 0,
        "gcn_layers": COMPUTE_MATCHED_GCN,
    },
    "both": dict(MATRIX["both"]),
}

MATRIX_COMPUTE_DESCRIPTIONS: Dict[str, str] = {
    "neither (compute)": "no angular channel; pair-graph depth raised to "
    f"{COMPUTE_MATCHED_GCN} so the step cost matches the line-graph cells "
    "instead of the parameter count",
    "angle diffusion (compute)": "the angular denoising objective with no "
    f"line graph, at the same compute-matched depth of "
    f"{COMPUTE_MATCHED_GCN}",
}

MATRIX_COMPUTE_COMPARISONS = {
    "line graph, without angle diffusion (compute-matched)": (
        "neither (compute)",
        "line graph",
    ),
    "line graph, with angle diffusion (compute-matched)": (
        "angle diffusion (compute)",
        "both",
    ),
    "angle diffusion, without a line graph (compute-matched)": (
        "neither (compute)",
        "angle diffusion (compute)",
    ),
}


def all_cells() -> Dict[str, Dict]:
    """Every distinct configuration both matrices need, keyed by cell label.

    The two matrices share their line-graph cells, so this is six entries, not
    eight -- which is why running both normalisations costs two extra
    trainings rather than four.
    """
    cells = dict(MATRIX)
    for label, cell in MATRIX_COMPUTE.items():
        cells.setdefault(label, cell)
    return cells


def ablation_config(name: str) -> Dict:
    """Denoiser keyword arguments for one named ablation."""
    key = name.upper()
    if key not in ABLATIONS:
        raise KeyError(
            f"unknown ablation {name!r}; available: "
            f"{', '.join(sorted(ABLATIONS))} "
            "(A5 is the A1-vs-A3 comparison, not a configuration)"
        )
    return dict(ABLATIONS[key])


def describe(name: str) -> str:
    """One-line description of a named ablation."""
    return DESCRIPTIONS[name.upper()]
