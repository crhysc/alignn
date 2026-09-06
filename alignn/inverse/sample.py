"""Reverse-diffusion sampling for ALIGNN-CSP.

The lattice follows standard DDPM ancestral sampling in its normalised
log-symmetric 6-vector space.  The fractional coordinates follow the
predictor–corrector scheme for a variance-exploding process on the torus:
a reverse-SDE predictor step, then a few annealed Langevin corrector steps
that let the coordinates settle into the basin the score points at.

With ``angle_mode="independent"`` a third state rides along: the redundant
bond-angle field, on a persistent triplet index built once and carried
unchanged to the end.  It uses the same wrapped-VE mathematics as the
coordinates, because both live on a unit-period domain, and it starts from its
own uniform prior drawn independently of theirs.  Every prediction used for
one transition comes from a *single* denoiser call on the whole current state
``(x_lat, frac, theta)`` -- the angular state is never recomputed from the
geometry between substeps, and the geometry is never projected onto it.

The angular latent is a means, not a product: ``sample`` returns the crystal,
which is ``(frac, lattice)`` and nothing else.  ``return_latents=True`` exposes
the final angular state for mechanism diagnostics only, and no
structure-building code reads it.

Classifier-free guidance runs the conditional and unconditional branches in a
single doubled batch.  Because the model was trained with each modality
dropped independently, ``active_modalities`` lets you guide on any subset —
composition only, property only, an XRD pattern only, or all of them.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

from alignn.inverse.data import Normalizer
from alignn.inverse.denoiser import (
    dense_pair_index,
    dense_triplet_index,
    resolve_angle_mode,
)
from alignn.inverse.diffusion import (
    DiffusionSchedule,
    vec6_to_lattice,
    wrap_frac,
)
from alignn.inverse.model import ALIGNNCSP, build_cond_values


def _double_pair_index(pair_index, n_nodes: int, n_graphs: int):
    """Replicate a pair index for the doubled (cond, uncond) batch."""
    src, dst, egid = pair_index
    return (
        torch.cat([src, src + n_nodes]),
        torch.cat([dst, dst + n_nodes]),
        torch.cat([egid, egid + n_graphs]),
    )


def _double_triplet_index(triplet_index, n_edges: int, n_graphs: int):
    """Replicate a persistent triplet index for the doubled batch.

    Three different offsets are in play here and mixing them up is the easiest
    mistake in this file.  ``lg_src`` and ``lg_dst`` index the *pair-edge*
    list, so they shift by the number of pair edges; ``triplet_graph_id``
    indexes crystals, so it shifts by the number of graphs.  Neither shifts by
    the number of *nodes*, which is the offset :func:`_double_pair_index`
    uses -- a node offset here would silently point every triplet at the wrong
    bonds and still run.
    """
    lg_src, lg_dst, triplet_graph_id = triplet_index
    return (
        torch.cat([lg_src, lg_src + n_edges]),
        torch.cat([lg_dst, lg_dst + n_edges]),
        torch.cat([triplet_graph_id, triplet_graph_id + n_graphs]),
    )


def _wrapped_ve_langevin(
    x: torch.Tensor, score: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    """One annealed-Langevin corrector step on a unit-period variable."""
    noise = torch.randn_like(x)
    return wrap_frac(x + step * score + torch.sqrt(2.0 * step) * noise)


def _wrapped_ve_predictor(
    x: torch.Tensor,
    score: torch.Tensor,
    sigma_t: torch.Tensor,
    sigma_prev: torch.Tensor,
) -> torch.Tensor:
    """One reverse-SDE predictor step for a VE process on a unit torus."""
    d_sigma2 = sigma_t**2 - sigma_prev**2
    noise_scale = torch.sqrt(
        (sigma_prev**2 * d_sigma2 / sigma_t**2).clamp_min(0.0)
    )
    return wrap_frac(x + d_sigma2 * score + noise_scale * torch.randn_like(x))


@torch.no_grad()
def sample(
    model: ALIGNNCSP,
    schedule: DiffusionSchedule,
    normalizer: Normalizer,
    batch: Dict,
    guidance: float = 2.0,
    active_modalities: Optional[Iterable[str]] = None,
    n_corrector: int = 1,
    step_lr: float = 1e-5,
    x0_clip: float = 4.0,
    device=None,
    return_latents: bool = False,
) -> Dict[str, torch.Tensor]:
    """Generate lattices and fractional coordinates for a conditioning batch.

    ``batch`` supplies the composition (``atomic_numbers``, ``natoms``,
    ``node_graph_id``) and whatever conditioning values the model was trained
    on; no geometry is needed.

    ``return_latents`` additionally returns the final angular state and its
    triplet index.  That is a diagnostic hook -- the generated crystal is
    defined by ``(frac, lattice)`` alone.
    """
    device = device or batch["atomic_numbers"].device
    model.eval()
    schedule = schedule.to(device)
    normalizer = normalizer.to(device)

    natoms = batch["natoms"]
    node_graph_id = batch["node_graph_id"]
    z_atoms = batch["atomic_numbers"]
    n_graphs = int(natoms.shape[0])
    n_nodes = int(z_atoms.shape[0])

    # Composition is fixed throughout sampling, so the pair index is built
    # once instead of at every one of the T denoising steps.
    pair_index = dense_pair_index(natoms)
    n_edges = int(pair_index[0].shape[0])

    # ... and so, therefore, is the triplet index.  This exact index must
    # survive the whole reverse trajectory: it is what makes the angular
    # variables persistent rather than a set that reshuffles as the
    # coordinates move.
    independent = (
        getattr(model.denoiser, "angle_mode", "off") == "independent"
    )
    triplet_index = (
        dense_triplet_index(pair_index, num_nodes=n_nodes)
        if independent
        else None
    )
    n_triplets = 0 if triplet_index is None else int(
        triplet_index[0].shape[0]
    )

    cond_values = build_cond_values(batch, model.conditioner)
    on = model.conditioner.full_masks(n_graphs, device, active_modalities)
    off = model.conditioner.zero_masks(n_graphs, device)

    use_cfg = guidance != 1.0 and len(model.conditioner.names) > 0
    if use_cfg:
        pair_index_in = _double_pair_index(pair_index, n_nodes, n_graphs)
        triplet_index_in = (
            None
            if triplet_index is None
            else _double_triplet_index(triplet_index, n_edges, n_graphs)
        )
        z_in = torch.cat([z_atoms, z_atoms])
        gid_in = torch.cat([node_graph_id, node_graph_id + n_graphs])
        natoms_in = torch.cat([natoms, natoms])
        cond_in = {
            k: (None if v is None else torch.cat([v, v]))
            for k, v in cond_values.items()
        }
        masks_in = {
            k: torch.cat([on[k], off[k]]) for k in model.conditioner.names
        }
    else:
        pair_index_in = pair_index
        triplet_index_in = triplet_index
        z_in, gid_in, natoms_in = z_atoms, node_graph_id, natoms
        cond_in, masks_in = cond_values, on

    # Priors: uniform on the torus, standard normal for the lattice.
    frac = torch.rand(n_nodes, 3, device=device)
    x_lat = torch.randn(n_graphs, 6, device=device)
    # The angular prior is uniform on its own unit-period domain and drawn
    # independently of the other two: the forward process corrupted the three
    # channels independently, so the reverse process starts them that way.
    theta = torch.rand(n_triplets, device=device) if independent else None

    # Crystals whose reverse trajectory left the reals.  A sampled batch is
    # block-diagonal by crystal -- every scatter, every norm and every
    # convolution here is per-crystal -- so one crystal going non-finite can
    # never perturb another's arithmetic, only abort the batch it happens to
    # be travelling in.  It used to do exactly that: the run that found this
    # lost 908 structures to one of them, several hundred steps in.
    #
    # The state is unbounded in one place and one only.  `frac` and `theta`
    # are wrapped every step, so they cannot drift -- but `wrap_frac` sends
    # an infinity to NaN (`inf - floor(inf)`), which is how an overflow in
    # either of them becomes a NaN rather than a large number.  The lattice
    # channel then has no defence: `x0_clip` bounds an infinite `eps_lattice`
    # (`clamp` maps it to the boundary) but not a NaN one, so the NaN reaches
    # `x_lat`, and the next `vec6_to_lattice` raises on it.
    diverged = torch.zeros(n_graphs, dtype=torch.bool, device=device)
    tri_graph_id = None if triplet_index is None else triplet_index[2]

    def _quarantine(frac_t, x_lat_t, theta_t):
        """Freeze any crystal whose state is no longer finite.

        Returns the state unchanged -- the identical tensor objects, with no
        random numbers drawn and no arithmetic performed -- whenever every
        crystal is finite, which is the only case that has ever produced a
        result.  A trajectory that never diverges is therefore bit-for-bit
        what it was before this guard existed.

        When one has diverged its entries are replaced by zeros so the batch
        can carry on to the end, and it is recorded so the caller can drop
        it.  Zeroing is not an attempt to rescue the sample: the crystal is
        discarded, and the zeros exist only to keep the arithmetic finite for
        the crystals travelling beside it.
        """
        finite = torch.isfinite(x_lat_t).all() & torch.isfinite(frac_t).all()
        if theta_t is not None:
            finite = finite & torch.isfinite(theta_t).all()
        if bool(finite):
            return frac_t, x_lat_t, theta_t
        bad = ~torch.isfinite(x_lat_t).all(dim=1)
        node_bad = ~torch.isfinite(frac_t).all(dim=1)
        if bool(node_bad.any()):
            bad = bad.clone()
            bad[node_graph_id[node_bad]] = True
        if theta_t is not None:
            tri_bad = ~torch.isfinite(theta_t)
            if bool(tri_bad.any()):
                bad = bad.clone()
                bad[tri_graph_id[tri_bad]] = True
        diverged.copy_(diverged | bad)
        x_lat_t = torch.where(bad.view(-1, 1), torch.zeros_like(x_lat_t), x_lat_t)
        frac_t = torch.where(
            bad[node_graph_id].view(-1, 1), torch.zeros_like(frac_t), frac_t
        )
        if theta_t is not None:
            theta_t = torch.where(
                bad[tri_graph_id], torch.zeros_like(theta_t), theta_t
            )
        return frac_t, x_lat_t, theta_t

    def _denoise(frac_t, x_lat_t, theta_t, t_idx):
        """All three predictions, from one pass over the joint state."""
        lattice = vec6_to_lattice(normalizer.denorm_lattice(x_lat_t), natoms)
        if use_cfg:
            frac_in = torch.cat([frac_t, frac_t])
            lattice_in = torch.cat([lattice, lattice])
            xlat_in = torch.cat([x_lat_t, x_lat_t])
            theta_in = (
                None if theta_t is None else torch.cat([theta_t, theta_t])
            )
        else:
            frac_in, lattice_in, xlat_in = frac_t, lattice, x_lat_t
            theta_in = theta_t
        t_vec = torch.full(
            (natoms_in.shape[0],), t_idx, device=device, dtype=torch.long
        )
        out = model(
            frac=frac_in,
            lattice=lattice_in,
            lattice_vec6=xlat_in,
            atomic_numbers=z_in,
            natoms=natoms_in,
            node_graph_id=gid_in,
            t=t_vec,
            cond_values=cond_in,
            cond_masks=masks_in,
            pair_index=pair_index_in,
            theta_state=theta_in,
            triplet_index=triplet_index_in,
        )
        eps_angle = out["angle"]["eps"] if independent else None
        if not use_cfg:
            return out["eps_frac"], out["eps_lattice"], eps_angle
        ef_c, ef_u = out["eps_frac"][:n_nodes], out["eps_frac"][n_nodes:]
        el_c, el_u = (
            out["eps_lattice"][:n_graphs],
            out["eps_lattice"][n_graphs:],
        )
        # Guidance applies to the angular channel exactly as it does to the
        # structural ones: it is a state of the same model, conditioned the
        # same way, and guiding two of three would bias the joint transition.
        ea_g = None
        if eps_angle is not None:
            ea_c, ea_u = eps_angle[:n_triplets], eps_angle[n_triplets:]
            ea_g = ea_u + guidance * (ea_c - ea_u)
        return (
            ef_u + guidance * (ef_c - ef_u),
            el_u + guidance * (el_c - el_u),
            ea_g,
        )

    sigmas = schedule.sigmas
    angle_sigmas = getattr(schedule, "angle_sigmas", sigmas)
    alphas = schedule.alphas
    alpha_bar = schedule.alpha_bar
    betas = schedule.betas

    for t in range(schedule.num_steps, 0, -1):
        sigma_t = sigmas[t]
        sigma_prev = sigmas[t - 1]
        a_sigma_t = angle_sigmas[t]
        a_sigma_prev = angle_sigmas[t - 1]

        # ── corrector: annealed Langevin on the wrapped channels ─────────
        for _ in range(n_corrector):
            eps_f, _, eps_a = _denoise(frac, x_lat, theta, t)
            step = step_lr * (sigma_t / sigmas[1]) ** 2
            frac = _wrapped_ve_langevin(frac, eps_f / sigma_t, step)
            if independent:
                a_step = step_lr * (a_sigma_t / angle_sigmas[1]) ** 2
                theta = _wrapped_ve_langevin(
                    theta, eps_a / a_sigma_t, a_step
                )

        # ── predictor ────────────────────────────────────────────────────
        # One evaluation, three predictions, all from the same current joint
        # state.  Denoising one channel and then re-evaluating the model to
        # denoise the next would mean the two transitions came from different
        # states, which is not the reverse process being approximated.
        eps_f, eps_l, eps_a = _denoise(frac, x_lat, theta, t)

        # Coordinates: reverse-SDE step for a VE process on the torus.
        frac = _wrapped_ve_predictor(
            frac, eps_f / sigma_t, sigma_t, sigma_prev
        )
        # Angles: the same step, on its own unit-period domain and its own
        # sigma ladder.
        if independent:
            theta = _wrapped_ve_predictor(
                theta, eps_a / a_sigma_t, a_sigma_t, a_sigma_prev
            )

        # Lattice: DDPM ancestral step, written in posterior-mean form.
        # The equivalent "eps" form multiplies by 1/sqrt(alpha_t), which near
        # t=T (beta -> 0.999) is a ~30x per-step amplification and overflows
        # the moment the noise prediction is even slightly off. Reconstructing
        # x0 and clipping it keeps every quantity bounded instead.
        a_t = alphas[t - 1]
        b_t = betas[t - 1]
        ab_t = alpha_bar[t]
        ab_prev = alpha_bar[t - 1]
        x0_hat = ((x_lat - (1.0 - ab_t).sqrt() * eps_l) / ab_t.sqrt()).clamp(
            -x0_clip, x0_clip
        )
        coef_x0 = ab_prev.sqrt() * b_t / (1.0 - ab_t)
        coef_xt = a_t.sqrt() * (1.0 - ab_prev) / (1.0 - ab_t)
        mean = coef_x0 * x0_hat + coef_xt * x_lat
        if t > 1:
            var = b_t * (1.0 - ab_prev) / (1.0 - ab_t)
            x_lat = mean + var.sqrt() * torch.randn_like(x_lat)
        else:
            x_lat = mean

        # End of the step, and the only point at which all three channels
        # have been updated -- so the only point where the joint state is
        # worth checking.  It is also *before* the next iteration's first
        # `vec6_to_lattice`, which is what would otherwise raise.
        frac, x_lat, theta = _quarantine(frac, x_lat, theta)

    lattice = vec6_to_lattice(normalizer.denorm_lattice(x_lat), natoms)
    # The crystal is (F_0, L_0).  Theta_0 is discarded: it is a redundant
    # representation of the same geometry, not an extra degree of freedom, and
    # reading the structure back off it -- or projecting the structure onto
    # it -- would defeat the experiment.
    out = {
        "frac": wrap_frac(frac),
        "lattice": lattice,
        "natoms": natoms,
        # Per-crystal, True where the trajectory diverged and the sample is
        # meaningless.  Callers must drop these rather than score them.
        "diverged": diverged,
    }
    if return_latents:
        out["theta_state"] = theta
        out["triplet_index"] = triplet_index
    return out


def to_jarvis_atoms(
    frac: torch.Tensor,
    lattice: torch.Tensor,
    atomic_numbers: torch.Tensor,
    natoms: torch.Tensor,
) -> List:
    """Split a flattened sample batch into jarvis ``Atoms`` objects."""
    from jarvis.core.atoms import Atoms
    from jarvis.core.specie import atomic_numbers_to_symbols

    out = []
    offset = 0
    frac_np = frac.detach().cpu().numpy()
    lat_np = lattice.detach().cpu().numpy()
    z_np = atomic_numbers.detach().cpu().numpy()
    for b, n in enumerate(natoms.tolist()):
        elements = list(
            atomic_numbers_to_symbols(
                [int(z) for z in z_np[offset : offset + n]]
            )
        )
        out.append(
            Atoms(
                lattice_mat=np.asarray(lat_np[b], dtype=float),
                coords=np.asarray(frac_np[offset : offset + n], dtype=float),
                elements=elements,
                cartesian=False,
            )
        )
        offset += n
    return out


def denoiser_config_from_run(cfg: Dict) -> Dict:
    """Denoiser keyword arguments recorded in a training run's config.

    Checkpoints written before the angular channel existed simply lack the
    new keys, and the denoiser defaults reproduce their original behaviour,
    so old models keep loading unchanged.

    One case is not merely a default and is handled by
    :func:`~alignn.inverse.denoiser.resolve_angle_mode`: a checkpoint from
    before ``angle_mode`` carries ``angle_diffusion=True`` and no mode.  It
    contains an auxiliary angular head trained on a target derived from the
    ``(F, L)`` process, and it must load as ``"derived_aux"``.  Reading it as
    the independently diffused model would feed it an angular state it has
    never seen and quietly report the result as that model's behaviour.
    """
    out = {
        "hidden_features": cfg["hidden_features"],
        "alignn_layers": cfg["alignn_layers"],
        "gcn_layers": cfg["gcn_layers"],
        "knn": cfg["knn"],
        "num_steps": cfg["num_steps"],
    }
    for key in (
        "angle_feedback",
        "topology",
        "radius_cutoff",
        "envelope_exponent",
        "gate_pair_messages",
        "angle_basis",
        "angle_state_basis",
        "angle_state_harmonics",
    ):
        if cfg.get(key) is not None:
            out[key] = cfg[key]
    out["angle_mode"] = resolve_angle_mode(
        cfg.get("angle_mode"), cfg.get("angle_diffusion")
    )
    return out


def load_model(checkpoint_path, device, use_ema: bool = True):
    """Load an ALIGNN-CSP checkpoint into a ready-to-sample model."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ALIGNNCSP(
        denoiser_config=denoiser_config_from_run(cfg),
        conditioner_spec=ckpt["conditioner_spec"],
    ).to(device)
    # Released checkpoints carry only the EMA weights, which are the ones
    # used for sampling; fall back to whichever of the two is present.
    state = ckpt.get("ema" if use_ema else "model")
    if state is None:
        state = ckpt.get("ema") or ckpt["model"]
    model.load_state_dict(state)
    model.eval()
    normalizer = Normalizer.from_dict(ckpt["normalizer"]).to(device)
    schedule = DiffusionSchedule(
        num_steps=cfg["num_steps"],
        sigma_min=cfg["sigma_min"],
        sigma_max=cfg["sigma_max"],
        # Absent in configs written before the angular channel, where the
        # fallback is exactly what that run would have used.
        angle_sigma_min=cfg.get("angle_sigma_min", cfg["sigma_min"]),
        angle_sigma_max=cfg.get("angle_sigma_max", cfg["sigma_max"]),
    ).to(device)
    return model, schedule, normalizer, cfg
