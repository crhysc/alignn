"""Training loop for ALIGNN-CSP."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from alignn.inverse.ablations import (
    ablation_config,
    ablation_names,
    describe,
)
from alignn.inverse.angles import (
    angle_score_loss,
    clean_angle_state,
    derived_angle_loss,
    derived_angular_target,
)
from alignn.inverse.data import (
    CrystalDataset,
    Normalizer,
    batch_to,
    collate,
    compute_normalizer,
)
from alignn.inverse.denoiser import (
    dense_pair_index,
    dense_triplet_index,
    minimum_image_geometry,
    resolve_angle_mode,
)
from alignn.inverse.diffusion import (
    DiffusionSchedule,
    lattice_to_vec6,
    vec6_to_lattice,
)
from alignn.inverse.model import (
    ALIGNNCSP,
    available_modalities,
    build_cond_values,
)


class EMA:
    """Exponential moving average of parameters.

    Sampling quality for diffusion models depends on this far more than on the
    last few points of training loss, so it is on by default.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        for s, p in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(p)


def derived_angle_loss_from_output(
    out: Dict, batch: Dict
) -> Optional[torch.Tensor]:
    """Legacy angular loss for one forward pass, or ``None`` if disabled.

    Only for ``angle_mode="derived_aux"``.  There is no angular state, so the
    target has to be built here: it is the angular displacement the ``(F, L)``
    process applied to each triplet, evaluated on the same periodic images the
    noised geometry was resolved against, under FoldingDiff's
    relevance-weighted wrapped smooth-L1.  See :mod:`alignn.inverse.angles`.

    The independent channel does not come through here.  Its target is a
    wrapped-normal score produced by the forward kernel itself, which is the
    whole difference between an auxiliary regression and a diffusion channel.
    """
    aux = out.get("angle")
    if aux is None:
        return None
    target = derived_angular_target(
        aux["theta_t"],
        batch["frac"],
        batch["lattice"],
        aux["src"],
        aux["dst"],
        aux["edge_graph_id"],
        aux["image"],
        aux["lg_src"],
        aux["lg_dst"],
    )
    return derived_angle_loss(aux["eps"], target, aux["weight"])


def clean_angle_field(batch: Dict, pair_index, triplet_index) -> torch.Tensor:
    """``Theta_0 = g(F_0, L_0)`` on the persistent triplet set, in turns.

    No gradient is wanted here: this is data, exactly as ``f_0`` is.
    """
    lg_src, lg_dst, _ = triplet_index
    with torch.no_grad():
        _, _, r0, _, _ = minimum_image_geometry(
            batch["frac"], batch["lattice"], *pair_index
        )
        return clean_angle_state(r0, lg_src, lg_dst)


def diffusion_loss(
    model: ALIGNNCSP,
    schedule: DiffusionSchedule,
    normalizer: Normalizer,
    batch: Dict,
    cond_dropout: Dict[str, float],
    lattice_weight: float,
    frac_weight: float,
    angle_weight: float = 0.0,
    angle_loss_weighting: str = "relevance",
) -> Dict[str, torch.Tensor]:
    """One training step's losses for every channel the model carries.

    Under ``angle_mode="independent"`` this is a three-channel diffusion
    objective.  The forward corruption factorises -- lattice, coordinates and
    the redundant bond-angle field share the timestep ``t`` and draw
    independent noise -- and the reverse model does not: all three current
    states go into a *single* denoiser call, which returns all three
    predictions.  That asymmetry between forward and reverse is the point of
    the whole construction.

    The three weights are ordinary hyperparameters and are not required to be
    equal.  "Coequal diffusion state" is a statement about the process, not
    about the numerical scale of three mean-squared errors.
    """
    device = batch["frac"].device
    natoms = batch["natoms"]
    n_graphs = int(natoms.shape[0])
    num_nodes = int(batch["frac"].shape[0])
    mode = getattr(model.denoiser, "angle_mode", "off")

    # Persistent indices first, before anything is noised: the angular field
    # is indexed by a set that must not depend on the corrupted geometry.
    pair_index = dense_pair_index(natoms)
    triplet_index = (
        dense_triplet_index(pair_index, num_nodes=num_nodes)
        if mode == "independent"
        else None
    )

    x0 = normalizer.norm_lattice(lattice_to_vec6(batch["lattice"], natoms))
    t = torch.randint(1, schedule.num_steps + 1, (n_graphs,), device=device)

    # ── three independent forward corruptions, one shared timestep ──────
    x_t, eps_lat = schedule.noise_lattice(x0, t)

    t_node = t[batch["node_graph_id"]]
    f_t, target_frac = schedule.noise_frac(batch["frac"], t_node)

    theta_t = target_angle = None
    if triplet_index is not None:
        theta0 = clean_angle_field(batch, pair_index, triplet_index)
        t_triplet = t[triplet_index[2]]
        theta_t, target_angle = schedule.noise_angle(theta0, t_triplet)

    lattice_t = vec6_to_lattice(normalizer.denorm_lattice(x_t), natoms)

    # Classifier-free guidance: drop each modality independently, so one set
    # of weights serves every subset of conditioning at sampling time.
    cond_values = build_cond_values(batch, model.conditioner)
    cond_masks = model.conditioner.sample_masks(
        n_graphs,
        device,
        cond_dropout,
        available=available_modalities(batch, model.conditioner),
    )

    out = model(
        frac=f_t,
        lattice=lattice_t,
        lattice_vec6=x_t,
        atomic_numbers=batch["atomic_numbers"],
        natoms=natoms,
        node_graph_id=batch["node_graph_id"],
        t=t,
        cond_values=cond_values,
        cond_masks=cond_masks,
        pair_index=pair_index,
        theta_state=theta_t,
        triplet_index=triplet_index,
    )
    loss_lat = torch.nn.functional.mse_loss(out["eps_lattice"], eps_lat)
    loss_frac = torch.nn.functional.mse_loss(out["eps_frac"], target_frac)
    total = lattice_weight * loss_lat + frac_weight * loss_frac
    if mode == "independent":
        # A score-matching loss like the coordinate one, because the target
        # is a score and not an angular displacement.
        loss_ang = angle_score_loss(
            out["angle"]["eps"],
            target_angle,
            out["angle"]["weight"],
            weighting=angle_loss_weighting,
        )
    else:
        loss_ang = derived_angle_loss_from_output(out, batch)
    if loss_ang is None:
        loss_ang = loss_frac.new_zeros(())
    else:
        total = total + angle_weight * loss_ang
    return {
        "loss": total,
        "loss_lattice": loss_lat.detach(),
        "loss_frac": loss_frac.detach(),
        "loss_angle": loss_ang.detach(),
    }


@torch.no_grad()
def sigma_bucket_report(
    model: ALIGNNCSP,
    schedule: DiffusionSchedule,
    normalizer: Normalizer,
    batch: Dict,
    buckets=((1, 300), (300, 600), (600, 800), (800, 1000)),
) -> str:
    """Score losses against the predict-zero baseline, per noise level.

    The aggregate coordinate loss is a poor progress signal: most of it comes
    from small-sigma steps whose target is near-unit-variance noise, so a
    model that has learned a lot and one that has learned nothing can look
    almost identical. Comparing to the achievable baseline per bucket makes
    real progress visible.

    The redundant angular field gets the same treatment when it is on, and it
    is worth reading: unlike the legacy auxiliary regression, that channel is
    a genuine score-matching problem with a predict-zero baseline of its own,
    so "is the angular channel learning anything" is now an answerable
    question rather than a number that only ever goes down because it is being
    optimised.

    Returns one labelled line per channel.
    """
    device = batch["frac"].device
    n_graphs = int(batch["natoms"].shape[0])
    num_nodes = int(batch["frac"].shape[0])
    mode = getattr(model.denoiser, "angle_mode", "off")
    cond_values = build_cond_values(batch, model.conditioner)
    cond_masks = model.conditioner.full_masks(n_graphs, device)

    pair_index = dense_pair_index(batch["natoms"])
    triplet_index = (
        dense_triplet_index(pair_index, num_nodes=num_nodes)
        if mode == "independent"
        else None
    )
    theta0 = (
        None
        if triplet_index is None
        else clean_angle_field(batch, pair_index, triplet_index)
    )

    scale = schedule.num_steps / 1000.0
    frac_parts, angle_parts = [], []
    for lo, hi in buckets:
        lo_s, hi_s = max(1, int(lo * scale)), max(2, int(hi * scale))
        torch.manual_seed(99)
        t = torch.randint(lo_s, hi_s, (n_graphs,), device=device)
        x0 = normalizer.norm_lattice(
            lattice_to_vec6(batch["lattice"], batch["natoms"])
        )
        x_t, _ = schedule.noise_lattice(x0, t)
        f_t, tgt = schedule.noise_frac(
            batch["frac"], t[batch["node_graph_id"]]
        )
        theta_t = tgt_ang = None
        if triplet_index is not None:
            theta_t, tgt_ang = schedule.noise_angle(
                theta0, t[triplet_index[2]]
            )
        lat_t = vec6_to_lattice(
            normalizer.denorm_lattice(x_t), batch["natoms"]
        )
        out = model(
            frac=f_t,
            lattice=lat_t,
            lattice_vec6=x_t,
            atomic_numbers=batch["atomic_numbers"],
            natoms=batch["natoms"],
            node_graph_id=batch["node_graph_id"],
            t=t,
            cond_values=cond_values,
            cond_masks=cond_masks,
            pair_index=pair_index,
            theta_state=theta_t,
            triplet_index=triplet_index,
        )
        base = float((tgt**2).mean())
        got = float(((out["eps_frac"] - tgt) ** 2).mean())
        frac_parts.append(f"[{lo}-{hi}) {base:.3f}->{got:.3f}")
        if tgt_ang is not None:
            a_base = float((tgt_ang**2).mean())
            a_got = float(((out["angle"]["eps"] - tgt_ang) ** 2).mean())
            angle_parts.append(f"[{lo}-{hi}) {a_base:.3f}->{a_got:.3f}")
    lines = ["frac  vs baseline: " + "  ".join(frac_parts)]
    if angle_parts:
        lines.append("angle vs baseline: " + "  ".join(angle_parts))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--hidden-features", type=int, default=256)
    ap.add_argument("--alignn-layers", type=int, default=3)
    ap.add_argument("--gcn-layers", type=int, default=3)
    ap.add_argument("--knn", type=int, default=12)
    ap.add_argument("--num-steps", type=int, default=1000)
    ap.add_argument("--sigma-min", type=float, default=0.005)
    ap.add_argument("--sigma-max", type=float, default=0.5)
    ap.add_argument(
        "--angle-sigma-min",
        type=float,
        default=None,
        help="sigma ladder for the redundant bond-angle field; defaults to "
        "the coordinate ladder, which is the right default because the "
        "angular state is stored in turns and so has unit period like a "
        "fractional coordinate",
    )
    ap.add_argument("--angle-sigma-max", type=float, default=None)
    ap.add_argument("--prop-dropout", type=float, default=0.15)
    ap.add_argument("--composition-dropout", type=float, default=0.1)
    ap.add_argument("--lattice-weight", type=float, default=1.0)
    ap.add_argument("--frac-weight", type=float, default=10.0)

    # ── angular channel and graph topology ──────────────────────────────
    # --ablation picks a named configuration; the individual switches below
    # override it, and on their own default to the original model.
    ap.add_argument(
        "--ablation",
        default="A0",
        choices=ablation_names(),
        help="named ablation (see alignn.inverse.ablations); "
        "A0 is the unmodified baseline",
    )
    ap.add_argument(
        "--angle-mode",
        default=None,
        choices=["off", "derived_aux", "independent"],
        help="'off' = angles are an input feature only; 'derived_aux' = the "
        "legacy angular objective read off the (F, L) process; "
        "'independent' = bond angles are their own diffusion state, "
        "independently corrupted and jointly denoised",
    )
    ap.add_argument(
        "--angle-diffusion",
        type=int,
        default=None,
        help="deprecated: use --angle-mode.  1 means 'derived_aux' and can "
        "never mean 'independent'",
    )
    ap.add_argument("--angle-feedback", type=int, default=None)
    ap.add_argument("--topology", default=None, choices=["knn", "radius"])
    ap.add_argument("--radius-cutoff", type=float, default=None)
    ap.add_argument("--envelope-exponent", type=int, default=None)
    ap.add_argument("--gate-pair-messages", type=int, default=None)
    ap.add_argument(
        "--angle-basis", default=None, choices=["cosine_rbf", "fourier"]
    )
    ap.add_argument(
        "--angle-state-basis",
        default=None,
        choices=["fourier"],
        help="encoding of the independently diffused angular state; must be "
        "periodic in the state, so the geometric bases do not apply",
    )
    ap.add_argument("--angle-state-harmonics", type=int, default=None)
    ap.add_argument(
        "--angle-loss-weighting",
        default="relevance",
        choices=["uniform", "relevance"],
        help="whether the angular score loss is weighted by triplet "
        "relevance ('relevance') or supervises every persistent triplet "
        "equally ('uniform').  Independent of message gating, which always "
        "uses the relevance -- supervision relevance and message relevance "
        "are separate design choices and this ablation keeps them separate. "
        "Neither ever changes which angular variables exist",
    )
    ap.add_argument(
        "--angle-weight",
        type=float,
        default=1.0,
        help="weight on the angular denoising loss; ignored when the "
        "angular channel is off, and must be held fixed across an "
        "ablation comparison",
    )
    ap.add_argument(
        "--select-on",
        default="total",
        choices=["total", "structural"],
        help="which validation loss picks best_model.pt.  'total' is the "
        "objective actually trained, including the angular term, and is the "
        "default.  'structural' is lattice+coordinate only -- the part every "
        "arm shares -- which is what an ablation crossing the angular "
        "objective must select on, or arms with and without that term are "
        "selected by different criteria",
    )
    ap.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="stop after this many epochs with no improvement in the "
        "selection loss (0 = never).  best_model.pt is already the best-val "
        "checkpoint, so this changes wall-clock and not the model chosen",
    )
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument(
        "--augment",
        type=int,
        default=1,
        help="random signed-permutation relabelling of the lattice basis",
    )
    ap.add_argument(
        "--init-from",
        default=None,
        help="checkpoint to initialise weights from " "(pretrain -> finetune)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=25)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    train_ds = CrystalDataset(
        data_dir / "train.json", augment=bool(args.augment)
    )
    val_ds = CrystalDataset(data_dir / "val.json")
    normalizer = compute_normalizer(train_ds).to(device)
    print(f"train={len(train_ds)} val={len(val_ds)}")
    print("normalizer:", json.dumps(normalizer.to_dict(), indent=None))

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        drop_last=False,
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )

    # Conditioning: the target property plus the element-count vector. Both
    # are dropped independently during training, so the same checkpoint can
    # generate from composition alone, property alone, or both.
    conditioner_spec = {
        "prop": {
            "type": "scalar",
            "mean": normalizer.prop_mean,
            "std": normalizer.prop_std,
        },
        "composition": {"type": "composition"},
    }
    cond_dropout = {
        "prop": args.prop_dropout,
        "composition": args.composition_dropout,
    }

    denoiser_config = {
        "hidden_features": args.hidden_features,
        "alignn_layers": args.alignn_layers,
        "gcn_layers": args.gcn_layers,
        "knn": args.knn,
        "num_steps": args.num_steps,
        **ablation_config(args.ablation),
    }
    # Explicit switches win over the named ablation, so a one-off variant does
    # not need a new entry in the table.
    overrides = {
        "angle_mode": args.angle_mode,
        "angle_diffusion": args.angle_diffusion,
        "angle_feedback": args.angle_feedback,
        "topology": args.topology,
        "radius_cutoff": args.radius_cutoff,
        "envelope_exponent": args.envelope_exponent,
        "gate_pair_messages": args.gate_pair_messages,
        "angle_basis": args.angle_basis,
        "angle_state_basis": args.angle_state_basis,
        "angle_state_harmonics": args.angle_state_harmonics,
    }
    for key, value in overrides.items():
        if value is None:
            continue
        if key in ("angle_diffusion", "angle_feedback", "gate_pair_messages"):
            value = bool(value)
        denoiser_config[key] = value
    # Settle the angular mode once, here, and record it explicitly alongside
    # the flag it replaced.  A config written from this point on is
    # unambiguous about which of the two angular channels it means; one
    # written before it carries only angle_diffusion and resolves -- always --
    # to the legacy derived arm.
    denoiser_config["angle_mode"] = resolve_angle_mode(
        denoiser_config.get("angle_mode"),
        denoiser_config.get("angle_diffusion"),
    )
    denoiser_config["angle_diffusion"] = (
        denoiser_config["angle_mode"] != "off"
    )
    # Record what was actually built, so a checkpoint reconstructs itself.
    for key, value in denoiser_config.items():
        setattr(args, key, value)

    model = ALIGNNCSP(
        denoiser_config=denoiser_config,
        conditioner_spec=conditioner_spec,
    ).to(device)
    # Record what the denoiser actually *resolved*, not merely what it was
    # asked for.  A field left at its default would otherwise be written as
    # null, and the checkpoint would silently inherit whatever that default
    # happens to be whenever it is next loaded rather than what it trained
    # with.  Same reasoning as writing back the angular sigma ladder below.
    for key in ("angle_mode", "angle_state_basis", "angle_state_harmonics"):
        denoiser_config[key] = getattr(model.denoiser, key)
        setattr(args, key, denoiser_config[key])

    n_par = sum(p.numel() for p in model.parameters())
    print(f"ablation {args.ablation}: {describe(args.ablation)}")
    print(f"denoiser: {json.dumps(denoiser_config)}")
    print(f"parameters: {n_par / 1e6:.2f}M  modalities: {model.modalities}")

    if args.init_from:
        # Fine-tuning from a pretrained checkpoint. The property conditioner's
        # standardisation buffers must come from *this* dataset, not from the
        # pretraining run (where the property column was a placeholder), so
        # they are restored after loading.
        ckpt = torch.load(
            args.init_from, map_location=device, weights_only=False
        )
        state = ckpt.get("ema") or ckpt["model"]
        keep = {
            k: v.clone()
            for k, v in model.state_dict().items()
            if k.endswith(("mean", "std")) and "conditioner" in k
        }
        missing, unexpected = model.load_state_dict(state, strict=False)
        with torch.no_grad():
            for k, v in keep.items():
                model.state_dict()[k].copy_(v)
        print(
            f"initialised from {args.init_from} "
            f"(epoch {ckpt.get('epoch')}); "
            f"missing={len(missing)} unexpected={len(unexpected)}; "
            f"restored {len(keep)} conditioner stat buffers"
        )
        if missing:
            print(f"  missing keys (freshly initialised): {missing[:8]}")

    schedule = DiffusionSchedule(
        num_steps=args.num_steps,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        angle_sigma_min=args.angle_sigma_min,
        angle_sigma_max=args.angle_sigma_max,
    ).to(device)
    # Write back what the schedule resolved None to, so the checkpoint's
    # config names the ladder actually trained with rather than inheriting
    # whatever the default is when it is next loaded.
    args.angle_sigma_min = schedule.angle_sigma_min
    args.angle_sigma_max = schedule.angle_sigma_max
    ema = EMA(model, decay=args.ema_decay)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=args.lr,
        total_steps=args.epochs * max(1, len(train_dl)),
        pct_start=0.05,
    )

    cfg = vars(args) | {"n_parameters": n_par}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # One fixed batch reused for the per-noise-level report, so the numbers
    # are comparable across epochs.
    report_batch = batch_to(
        collate([val_ds[i] for i in range(len(val_ds))]), device
    )

    best_val = float("inf")
    best_epoch = 0
    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        agg = {
            "loss": 0.0,
            "loss_lattice": 0.0,
            "loss_frac": 0.0,
            "loss_angle": 0.0,
        }
        nb = 0
        for batch in train_dl:
            batch = batch_to(batch, device)
            losses = diffusion_loss(
                model,
                schedule,
                normalizer,
                batch,
                cond_dropout,
                args.lattice_weight,
                args.frac_weight,
                args.angle_weight,
                args.angle_loss_weighting,
            )
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            ema.update(model)
            for k in agg:
                agg[k] += float(losses[k])
            nb += 1
        for k in agg:
            agg[k] /= max(nb, 1)

        # Validation uses the EMA weights, with the timestep draw fixed so the
        # curve is comparable epoch to epoch rather than dominated by noise.
        val_agg = {
            "loss": 0.0,
            "loss_lattice": 0.0,
            "loss_frac": 0.0,
            "loss_angle": 0.0,
        }
        nv = 0
        gen_state = torch.random.get_rng_state()
        torch.manual_seed(1234)
        with torch.no_grad():
            for batch in val_dl:
                batch = batch_to(batch, device)
                losses = diffusion_loss(
                    ema.shadow,
                    schedule,
                    normalizer,
                    batch,
                    {k: 0.0 for k in cond_dropout},
                    args.lattice_weight,
                    args.frac_weight,
                    args.angle_weight,
                    args.angle_loss_weighting,
                )
                for k in val_agg:
                    val_agg[k] += float(losses[k])
                nv += 1
        torch.random.set_rng_state(gen_state)
        for k in val_agg:
            val_agg[k] /= max(nv, 1)
        # The lattice + coordinate objective, which every configuration
        # optimises whether or not it also has an angular term.  Recorded
        # unconditionally so a comparison across the angular factor has one
        # commensurable loss to quote, and so the number is in history.json
        # rather than being reconstructed downstream from the weights.
        val_agg["loss_structural"] = (
            args.lattice_weight * val_agg["loss_lattice"]
            + args.frac_weight * val_agg["loss_frac"]
        )

        history.append({"epoch": epoch, "train": agg, "val": val_agg})
        selection = (
            val_agg["loss_structural"]
            if args.select_on == "structural"
            else val_agg["loss"]
        )
        if selection < best_val:
            best_val = selection
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema.shadow.state_dict(),
                    "normalizer": normalizer.to_dict(),
                    "conditioner_spec": conditioner_spec,
                    "config": cfg,
                    "epoch": epoch,
                    "val_loss": best_val,
                    "select_on": args.select_on,
                },
                out_dir / "best_model.pt",
            )
        elif (
            args.early_stop_patience
            and epoch - best_epoch >= args.early_stop_patience
        ):
            print(
                f"early stop at epoch {epoch}: no improvement in "
                f"{args.select_on} val loss for "
                f"{args.early_stop_patience} epochs "
                f"(best {best_val:.4f} at epoch {best_epoch})",
                flush=True,
            )
            break
        if epoch % args.log_every == 0 or epoch == 1:
            ang = (
                f" ang {agg['loss_angle']:.4f}/{val_agg['loss_angle']:.4f}"
                if denoiser_config.get("angle_diffusion")
                else ""
            )
            print(
                f"epoch {epoch:5d}  train {agg['loss']:.4f} "
                f"(lat {agg['loss_lattice']:.4f} frac {agg['loss_frac']:.4f})"
                f"  val {val_agg['loss']:.4f} "
                f"(lat {val_agg['loss_lattice']:.4f} "
                f"frac {val_agg['loss_frac']:.4f})"
                f"{ang}"
                f"  best {best_val:.4f}  {time.time() - t_start:.0f}s",
                flush=True,
            )
            report = sigma_bucket_report(
                ema.shadow, schedule, normalizer, report_batch
            )
            for line in report.splitlines():
                print("    " + line, flush=True)
            (out_dir / "history.json").write_text(json.dumps(history))

    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.shadow.state_dict(),
            "normalizer": normalizer.to_dict(),
            "conditioner_spec": conditioner_spec,
            "config": cfg,
            "epoch": args.epochs,
        },
        out_dir / "last_model.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(history))
    print(
        f"done in {time.time() - t_start:.0f}s  "
        f"best {args.select_on} val {best_val:.4f} at epoch {best_epoch}"
    )


if __name__ == "__main__":
    main()
