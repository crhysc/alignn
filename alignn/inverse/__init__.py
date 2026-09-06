"""Inverse design (generative crystal structure prediction) for ALIGNN.

``alignn.inverse`` implements ALIGNN-CSP: a joint diffusion model over the
lattice and the fractional coordinates of a crystal, conditioned on the
composition and a scalar target property, with a pure-PyTorch ALIGNN as the
denoising network.

The pieces:

``diffusion``  noise schedules: the DDPM process for the symmetric lattice
               representation and the wrapped-normal (torus) process used both
               for fractional coordinates and for the redundant bond-angle
               field, whose corruption is independent of theirs.
``denoiser``   the ALIGNN denoising network.
``data``       dataset / collation from the AtomBench split JSONs.
``sample``     ancestral + Langevin-corrector sampling with classifier-free
               guidance on the conditioning property.
``angles``     the redundant bond-angle field (a persistent, independently
               diffused state), the legacy derived angular target it replaces,
               and the smooth (DimeNet envelope / ReaxFF product gate) triplet
               topology.
``layers``     ALIGNN convolutions taking an optional per-edge or per-triplet
               weight, so a message can fade out instead of being deleted.
``ablations``  named configurations for the angular ablation suites.
``evaluate``   bond-angle distribution and relaxation-displacement metrics.
"""

__all__ = [
    "ablations",
    "angles",
    "data",
    "denoiser",
    "diffusion",
    "evaluate",
    "layers",
    "sample",
]
