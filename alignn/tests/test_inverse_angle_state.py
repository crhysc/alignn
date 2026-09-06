"""Tests for the redundant bond-angle field as an independent diffusion state.

The legacy derived-angle arm is covered by
``test_inverse_angle_diffusion.py``; this file is about the contract that
makes bond angles a *state* rather than a target:

* the three forward corruptions factorise -- same timestep, independent noise,
* the angular kernel really is the unit-period wrapped normal,
* the set of angular variables is fixed by atom counts and never by geometry,
* relevance gates a message to zero without deleting the variable behind it,
* one shared reverse pass couples all three representations, in both
  directions, with gradients to prove it,
* the supplied angular state is consumed exactly as given -- never recomputed
  from, projected onto, or averaged with the geometry,
* the sampler carries the state through every step and then throws it away,
* an old ``angle_diffusion=True`` checkpoint still means the legacy arm.
"""

import math

import pytest
import torch

from alignn.inverse.ablations import ablation_config
from alignn.inverse.angles import (
    angle_score_loss,
    circular_turn_distance,
    clean_angle_state,
)
from alignn.inverse.data import Normalizer
from alignn.inverse.denoiser import (
    ALIGNNCSPDenoiser,
    dense_pair_index,
    dense_triplet_index,
    minimum_image_geometry,
    resolve_angle_mode,
)
from alignn.inverse.diffusion import (
    DiffusionSchedule,
    lattice_to_vec6,
    wrap_frac,
    wrapped_normal_score,
)
from alignn.inverse.evaluate import angular_consistency
from alignn.inverse.model import ALIGNNCSP
from alignn.inverse.sample import (
    _double_pair_index,
    _double_triplet_index,
    denoiser_config_from_run,
    sample,
)
from alignn.inverse.train_csp import diffusion_loss

CUTOFF = 5.0

SMALL = dict(
    hidden_features=32,
    embedding_features=16,
    alignn_layers=2,
    gcn_layers=1,
    rbf_bins=16,
    triplet_bins=8,
    score_channels=4,
    num_steps=50,
)


@pytest.fixture(autouse=True)
def _float32_default():
    """Pin the default dtype; see the sibling test module."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)


def _batch(seed=0, natoms=(3, 2), cell=4.0):
    torch.manual_seed(seed)
    n = torch.tensor(natoms)
    total = int(n.sum())
    return {
        "frac": torch.rand(total, 3),
        "lattice": torch.eye(3).repeat(len(natoms), 1, 1) * cell,
        "atomic_numbers": torch.randint(1, 60, (total,)),
        "natoms": n,
        "node_graph_id": torch.repeat_interleave(torch.arange(len(natoms)), n),
        "prop": torch.zeros(len(natoms)),
    }


def _indices(batch):
    pair_index = dense_pair_index(batch["natoms"])
    triplet_index = dense_triplet_index(
        pair_index, num_nodes=int(batch["frac"].shape[0])
    )
    return pair_index, triplet_index


def _clean_theta(batch, pair_index, triplet_index):
    _, _, r0, _, _ = minimum_image_geometry(
        batch["frac"], batch["lattice"], *pair_index
    )
    return clean_angle_state(r0, triplet_index[0], triplet_index[1])


def _model(name="B3", seed=11, loud=True, **over):
    """One denoiser, optionally with its zero-init heads given signal.

    Every output head is zero-initialised so that training starts from a
    silent prediction.  That is right for training and useless for an
    architecture test, which needs to see whether an input reaches an output
    at all, so ``loud`` replaces those final layers with known nonzero
    weights.
    """
    torch.manual_seed(seed)
    model = ALIGNNCSPDenoiser(
        **SMALL, **{**ablation_config(name), **over}
    ).eval()
    if loud:
        torch.nn.init.normal_(model.score_combine.weight, std=0.5)
        torch.nn.init.normal_(model.lattice_head[-1].weight, std=0.5)
        if model.angle_head is not None:
            torch.nn.init.normal_(model.angle_head[-1].weight, std=0.5)
    return model


def _perturb(batch, seed=0, scale=0.1):
    """Move the atoms *non-rigidly*.

    A constant added to every fractional coordinate is a rigid translation of
    the crystal, which leaves every distance and every angle untouched -- the
    model is invariant to it by construction, so it is useless as a probe of
    whether geometry reaches an output.
    """
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(batch["frac"].shape, generator=gen) * scale
    return dict(batch, frac=wrap_frac(batch["frac"] + noise))


def _forward(model, batch, theta, triplet_index, pair_index, t=25):
    return model(
        frac=batch["frac"],
        lattice=batch["lattice"],
        lattice_vec6=torch.zeros(len(batch["natoms"]), 6),
        atomic_numbers=batch["atomic_numbers"],
        natoms=batch["natoms"],
        node_graph_id=batch["node_graph_id"],
        t=torch.full((len(batch["natoms"]),), t, dtype=torch.long),
        pair_index=pair_index,
        theta_state=theta,
        triplet_index=triplet_index,
    )


# ── J1: the forward corruptions factorise ────────────────────────────────
def test_angle_noise_is_independent_of_frac_noise():
    """Same t, same coordinate noise, different angular noise.

    This is the whole content of "independent channel": one shared timestep,
    three separate draws.  If the angular corruption were derived from the
    coordinate one, redrawing it alone would be impossible.
    """
    b = _batch(seed=3)
    pair_index, triplet_index = _indices(b)
    theta0 = _clean_theta(b, pair_index, triplet_index)
    schedule = DiffusionSchedule(num_steps=SMALL["num_steps"])
    t = torch.tensor([7, 31])
    x0 = lattice_to_vec6(b["lattice"], b["natoms"])

    def run(angle_seed):
        torch.manual_seed(1234)  # identical lattice + coordinate noise
        x_t, _ = schedule.noise_lattice(x0, t)
        f_t, _ = schedule.noise_frac(b["frac"], t[b["node_graph_id"]])
        torch.manual_seed(angle_seed)  # ... and its own angular noise
        theta_t, _ = schedule.noise_angle(theta0, t[triplet_index[2]])
        return x_t, f_t, theta_t

    x_a, f_a, th_a = run(1)
    x_b, f_b, th_b = run(2)
    assert torch.equal(x_a, x_b)
    assert torch.equal(f_a, f_b)
    assert not torch.allclose(th_a, th_b)
    # ... and the angular state is a wrapped unit-period variable.
    assert float(th_a.min()) >= 0.0 and float(th_a.max()) < 1.0


def test_three_channels_share_one_timestep():
    """Every angular variable carries its own crystal's timestep."""
    b = _batch(seed=5)
    _, triplet_index = _indices(b)
    t = torch.tensor([4, 40])
    t_triplet = t[triplet_index[2]]
    assert t_triplet.shape == triplet_index[0].shape
    # 3 atoms -> 27 triplets at t=4, 2 atoms -> 8 triplets at t=40.
    assert int((t_triplet == 4).sum()) == 27
    assert int((t_triplet == 40).sum()) == 8


# ── J2: the angular kernel is the wrapped normal ─────────────────────────
def test_noise_angle_matches_the_wrapped_normal_score():
    schedule = DiffusionSchedule(num_steps=SMALL["num_steps"])
    theta0 = torch.rand(64)
    t = torch.randint(1, SMALL["num_steps"] + 1, (64,))
    torch.manual_seed(0)
    theta_t, target = schedule.noise_angle(theta0, t)
    expected = wrapped_normal_score(theta_t - theta0, schedule.angle_sigmas[t])
    assert torch.allclose(target, expected, atol=1e-6)
    assert torch.isfinite(target).all()


@pytest.mark.parametrize("step", [1, 25, 50])
def test_angle_score_is_finite_at_both_ends_of_the_ladder(step):
    schedule = DiffusionSchedule(num_steps=50)
    theta0 = torch.rand(256)
    torch.manual_seed(step)
    theta_t, target = schedule.noise_angle(
        theta0, torch.full((256,), step, dtype=torch.long)
    )
    assert torch.isfinite(target).all()
    assert float(theta_t.min()) >= 0.0 and float(theta_t.max()) < 1.0


def test_angle_kernel_is_periodic_in_the_clean_state():
    """Shifting the clean state by whole turns changes nothing."""
    schedule = DiffusionSchedule(num_steps=50)
    theta0 = torch.rand(128)
    t = torch.full((128,), 20, dtype=torch.long)
    torch.manual_seed(4)
    theta_a, target_a = schedule.noise_angle(theta0, t)
    torch.manual_seed(4)
    theta_b, target_b = schedule.noise_angle(theta0 + 3.0, t)
    assert torch.allclose(theta_a, theta_b, atol=1e-5)
    assert torch.allclose(target_a, target_b, atol=1e-5)


def test_angle_sigmas_default_to_the_coordinate_ladder():
    plain = DiffusionSchedule(num_steps=50)
    assert torch.equal(plain.angle_sigmas, plain.sigmas)
    tuned = DiffusionSchedule(
        num_steps=50, angle_sigma_min=0.01, angle_sigma_max=0.2
    )
    assert not torch.equal(tuned.angle_sigmas, tuned.sigmas)
    assert float(tuned.angle_sigmas[1]) == pytest.approx(0.01, rel=1e-5)
    assert float(tuned.angle_sigmas[-1]) == pytest.approx(0.2, rel=1e-5)


def test_clean_state_is_the_bond_angle_in_turns():
    """A right angle is a quarter turn; physical angles never exceed a half."""
    lattice = torch.eye(3).unsqueeze(0) * 12.0
    frac = torch.tensor(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.25, 0.0]]
    )
    pair_index = dense_pair_index(torch.tensor([3]))
    triplet_index = dense_triplet_index(pair_index, num_nodes=3)
    _, _, r, _, _ = minimum_image_geometry(frac, lattice, *pair_index)
    theta = clean_angle_state(r, triplet_index[0], triplet_index[1])
    assert float(theta.min()) >= 0.0
    assert float(theta.max()) <= 0.5 + 1e-6
    src, dst = pair_index[0], pair_index[1]
    lg_src, lg_dst = triplet_index[0], triplet_index[1]
    at_zero = (
        (dst[lg_src] == 0) & (src[lg_src] == 1) & (dst[lg_dst] == 2)
    )
    assert bool(at_zero.any())
    assert float(theta[at_zero][0]) == pytest.approx(0.25, abs=1e-4)


# ── J3 / J4: the state set is persistent, relevance only gates ───────────
def test_triplet_index_is_invariant_under_geometry_changes():
    """Two radically different geometries, one identical index."""
    natoms = torch.tensor([3, 2])
    pair_index = dense_pair_index(natoms)
    first = dense_triplet_index(pair_index, num_nodes=5)
    second = dense_triplet_index(dense_pair_index(natoms), num_nodes=5)
    for a, b in zip(first, second):
        assert torch.equal(a, b)
    # N^3 per crystal, and never anything else.
    assert first[0].shape[0] == 3**3 + 2**3
    assert torch.equal(
        first[2], torch.cat([torch.zeros(27), torch.ones(8)]).long()
    )


def test_relevance_falls_to_zero_without_deleting_a_state():
    """Sweep an atom past the cutoff: weights vanish, the state set does not.

    This is the replacement for the old expectation that triplets are
    inserted and deleted at the cutoff.  Under a persistent field the
    variable stays and its message weight goes to zero, which is what lets it
    keep a score target at every noise level.
    """
    model = _model("B3", radius_cutoff=CUTOFF)
    cell = 20.0
    lattice = torch.eye(3).unsqueeze(0) * cell
    natoms = torch.tensor([3])
    pair_index = dense_pair_index(natoms)
    triplet_index = dense_triplet_index(pair_index, num_nodes=3)
    theta = torch.full((triplet_index[0].shape[0],), 0.3)

    counts, weights = [], []
    with torch.no_grad():
        for x in torch.linspace(CUTOFF - 0.3, CUTOFF + 0.3, 61):
            frac = torch.tensor(
                [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]
            )
            frac[2, 0] = float(x) / cell
            b = {
                "frac": wrap_frac(frac),
                "lattice": lattice,
                "atomic_numbers": torch.tensor([6, 6, 6]),
                "natoms": natoms,
                "node_graph_id": torch.zeros(3, dtype=torch.long),
            }
            aux = _forward(model, b, theta, triplet_index, pair_index)["angle"]
            counts.append(int(aux["eps"].shape[0]))
            weights.append(aux["weight"].clone())

    assert len(set(counts)) == 1  # the state set never changes size
    stacked = torch.stack(weights)
    assert float(stacked.min()) == pytest.approx(0.0, abs=1e-6)
    # Some triplet's weight really does move across the sweep, smoothly.
    moved = (stacked.max(dim=0).values - stacked.min(dim=0).values).max()
    assert float(moved) > 0.05
    steps = (stacked[1:] - stacked[:-1]).abs().max(dim=1).values
    assert float(steps.max()) < 20.0 * float(steps.median()) + 1e-6


def test_independent_mode_never_masks_the_triplet_set():
    """Even with every pair beyond the cutoff, every variable survives."""
    model = _model("B3", radius_cutoff=0.5)  # nothing is within 0.5 A
    b = _batch(seed=2, cell=8.0)
    pair_index, triplet_index = _indices(b)
    theta = torch.rand(triplet_index[0].shape[0])
    with torch.no_grad():
        aux = _forward(model, b, theta, triplet_index, pair_index)["angle"]
    assert aux["eps"].shape[0] == triplet_index[0].shape[0]
    assert float(aux["weight"].abs().max()) == pytest.approx(0.0, abs=1e-9)


# ── J5 / J6 / J7: the reverse model is joint ─────────────────────────────
def test_theta_changes_the_structural_predictions():
    b = _batch(seed=6)
    pair_index, triplet_index = _indices(b)
    model = _model("B3")
    n = triplet_index[0].shape[0]
    torch.manual_seed(0)
    theta1, theta2 = torch.rand(n), torch.rand(n)
    with torch.no_grad():
        a = _forward(model, b, theta1, triplet_index, pair_index)
        c = _forward(model, b, theta2, triplet_index, pair_index)
    assert float((a["eps_frac"] - c["eps_frac"]).abs().max()) > 1e-6
    assert float((a["eps_lattice"] - c["eps_lattice"]).abs().max()) > 1e-6


def test_geometry_changes_the_angular_prediction():
    """Hold Theta fixed, move the atoms: the angular score must respond."""
    b = _batch(seed=7)
    pair_index, triplet_index = _indices(b)
    model = _model("B3")
    theta = torch.rand(triplet_index[0].shape[0])
    moved = _perturb(b, seed=1)
    with torch.no_grad():
        a = _forward(model, b, theta, triplet_index, pair_index)
        c = _forward(model, moved, theta, triplet_index, pair_index)
    assert (
        float((a["angle"]["eps"] - c["angle"]["eps"]).abs().max()) > 1e-6
    )
    # ... and so must a change of lattice.
    stretched = dict(b, lattice=b["lattice"] * 1.4)
    with torch.no_grad():
        d = _forward(model, stretched, theta, triplet_index, pair_index)
    assert (
        float((a["angle"]["eps"] - d["angle"]["eps"]).abs().max()) > 1e-6
    )


def test_coupling_off_control_severs_only_one_direction():
    """B2: Theta stops reaching structure; (F, L) still reaches the angle."""
    b = _batch(seed=8)
    pair_index, triplet_index = _indices(b)
    model = _model("B2")
    n = triplet_index[0].shape[0]
    torch.manual_seed(1)
    theta1, theta2 = torch.rand(n), torch.rand(n)
    with torch.no_grad():
        a = _forward(model, b, theta1, triplet_index, pair_index)
        c = _forward(model, b, theta2, triplet_index, pair_index)
    assert float((a["eps_frac"] - c["eps_frac"]).abs().max()) == 0.0
    assert float((a["eps_lattice"] - c["eps_lattice"]).abs().max()) == 0.0
    # The angular prediction still moved, so the two states differ and this
    # is a severed forward path rather than a model ignoring its input.
    assert float((a["angle"]["eps"] - c["angle"]["eps"]).abs().max()) > 1e-6
    moved = _perturb(b, seed=2)
    with torch.no_grad():
        d = _forward(model, moved, theta1, triplet_index, pair_index)
    assert float((a["angle"]["eps"] - d["angle"]["eps"]).abs().max()) > 1e-6


# ── J13: gradients, the strongest form of the coupling claim ─────────────
def test_gradient_connectivity_in_both_directions():
    b = _batch(seed=9)
    pair_index, triplet_index = _indices(b)
    model = _model("B3")
    theta = torch.rand(
        triplet_index[0].shape[0], requires_grad=True
    )
    frac = b["frac"].clone().requires_grad_(True)
    out = _forward(
        model, dict(b, frac=frac), theta, triplet_index, pair_index
    )

    g_frac = torch.autograd.grad(
        out["eps_frac"].sum(), theta, retain_graph=True
    )[0]
    g_lat = torch.autograd.grad(
        out["eps_lattice"].sum(), theta, retain_graph=True
    )[0]
    g_ang = torch.autograd.grad(out["angle"]["eps"].sum(), frac)[0]
    assert float(g_frac.abs().sum()) > 0.0  # d eps_frac / d Theta != 0
    assert float(g_lat.abs().sum()) > 0.0  # d eps_lattice / d Theta != 0
    assert float(g_ang.abs().sum()) > 0.0  # d eps_angle / d F != 0


def test_coupling_off_control_has_no_theta_gradient_to_structure():
    b = _batch(seed=9)
    pair_index, triplet_index = _indices(b)
    model = _model("B2")
    theta = torch.rand(triplet_index[0].shape[0], requires_grad=True)
    out = _forward(model, b, theta, triplet_index, pair_index)
    g = torch.autograd.grad(
        out["eps_frac"].sum() + out["eps_lattice"].sum(),
        theta,
        retain_graph=True,
        allow_unused=True,
    )[0]
    assert g is None or float(g.abs().sum()) == 0.0


# ── J8: the state is consumed exactly as supplied ────────────────────────
def test_model_consumes_the_supplied_state_unchanged():
    """Feed a state that flatly contradicts the geometry, and watch it land.

    A forward hook on the state encoder catches any path that would quietly
    replace, average or project the supplied ``Theta_t`` onto the angle the
    current coordinates imply.
    """
    b = _batch(seed=10)
    pair_index, triplet_index = _indices(b)
    geometric = _clean_theta(b, pair_index, triplet_index)
    # Deliberately inconsistent: a half-turn away from the true angle.
    theta = wrap_frac(geometric + 0.5)
    assert float(circular_turn_distance(theta, geometric).min()) > 0.49

    model = _model("B3")
    seen = []
    model.angle_state_embedding[0].register_forward_hook(
        lambda _m, inputs, _o: seen.append(inputs[0].detach().clone())
    )
    with torch.no_grad():
        _forward(model, b, theta, triplet_index, pair_index)
    assert len(seen) == 1
    assert torch.equal(seen[0], theta)
    # And the diagnostic agrees the two representations disagree, which is
    # the intended intermediate state rather than a bug.
    _, _, r, _, _ = minimum_image_geometry(
        b["frac"], b["lattice"], *pair_index
    )
    assert angular_consistency(
        theta, r, triplet_index[0], triplet_index[1]
    ) == pytest.approx(0.5, abs=1e-4)


def test_missing_angular_state_fails_loudly():
    b = _batch(seed=11)
    pair_index, triplet_index = _indices(b)
    model = _model("B3", loud=False)
    with pytest.raises(ValueError, match="requires both theta_state"):
        _forward(model, b, None, None, pair_index)
    bad = torch.rand(triplet_index[0].shape[0] + 1)
    with pytest.raises(ValueError, match="disagree on size"):
        _forward(model, b, bad, triplet_index, pair_index)
    with pytest.raises(ValueError, match="must be 1-D"):
        _forward(
            model,
            b,
            torch.rand(triplet_index[0].shape[0], 1),
            triplet_index,
            pair_index,
        )


# ── G2: classifier-free guidance duplicates the triplet index correctly ──
def test_cfg_duplication_offsets_edges_and_graphs_not_nodes():
    """The doubled index must equal one built on the doubled batch.

    Node, edge and graph offsets are three different numbers here.  Using the
    node offset for ``lg_src``/``lg_dst`` would point every triplet in the
    unconditional half at the wrong bonds and still run silently, so this is
    checked against ground truth rather than by inspection.
    """
    natoms = torch.tensor([3, 2])
    n_nodes, n_graphs = 5, 2
    pair_index = dense_pair_index(natoms)
    triplet_index = dense_triplet_index(pair_index, num_nodes=n_nodes)
    n_edges = int(pair_index[0].shape[0])

    doubled_pairs = _double_pair_index(pair_index, n_nodes, n_graphs)
    doubled_triplets = _double_triplet_index(
        triplet_index, n_edges, n_graphs
    )

    truth_pairs = dense_pair_index(torch.cat([natoms, natoms]))
    truth_triplets = dense_triplet_index(
        truth_pairs, num_nodes=2 * n_nodes
    )
    for got, want in zip(doubled_pairs, truth_pairs):
        assert torch.equal(got, want)
    for got, want in zip(doubled_triplets, truth_triplets):
        assert torch.equal(got, want)
    # The offsets really are different numbers, so a mix-up would show.
    assert n_edges != n_nodes and n_edges != n_graphs


# ── J9 / J10 / J11: the sampler ──────────────────────────────────────────
def _tiny_model(name="B3", seed=0, loud=False):
    torch.manual_seed(seed)
    model = ALIGNNCSP(
        denoiser_config={**SMALL, **ablation_config(name)},
        conditioner_spec={"composition": {"type": "composition"}},
    )
    if loud:
        # Zero-initialised final layers pass no gradient *backwards*, so a
        # test that asks which parameters the loss reaches has to look at the
        # model one step into training rather than at initialisation.
        d = model.denoiser
        torch.nn.init.normal_(d.score_combine.weight, std=0.5)
        torch.nn.init.normal_(d.lattice_head[-1].weight, std=0.5)
        torch.nn.init.normal_(d.angle_head[-1].weight, std=0.5)
    schedule = DiffusionSchedule(num_steps=SMALL["num_steps"])
    normalizer = Normalizer(
        lattice_mean=torch.zeros(6),
        lattice_std=torch.ones(6),
        prop_mean=0.0,
        prop_std=1.0,
    )
    return model, schedule, normalizer


def test_every_denoiser_call_receives_the_whole_joint_state():
    """J9: no predictor step is evaluated on a partial state."""
    model, schedule, normalizer = _tiny_model()
    b = _batch(seed=12)
    calls = []
    original = model.denoiser.forward

    def recording(**kw):
        calls.append(
            {
                "frac": kw["frac"].clone(),
                "lattice": kw["lattice"].clone(),
                "theta": (
                    None
                    if kw.get("theta_state") is None
                    else kw["theta_state"].clone()
                ),
            }
        )
        out = original(**kw)
        assert set(out) >= {"eps_frac", "eps_lattice", "angle"}
        return out

    model.denoiser.forward = recording
    out = sample(
        model,
        schedule,
        normalizer,
        b,
        guidance=2.0,
        n_corrector=1,
        device=torch.device("cpu"),
    )
    assert len(calls) == 2 * schedule.num_steps  # corrector + predictor
    assert all(c["theta"] is not None for c in calls)
    # The angular state genuinely evolves rather than being carried inert.
    assert not torch.allclose(calls[0]["theta"], calls[-1]["theta"])
    assert torch.isfinite(out["frac"]).all()


def test_angular_prior_is_uniform_and_not_read_off_the_geometry():
    """J10: the reverse process starts the angular channel independently."""
    model, schedule, normalizer = _tiny_model()
    b = _batch(seed=13, natoms=(4, 4))
    seen = []
    original = model.denoiser.forward

    def recording(**kw):
        seen.append((kw["theta_state"].clone(), kw["frac"].clone()))
        return original(**kw)

    model.denoiser.forward = recording
    torch.manual_seed(0)
    sample(
        model,
        schedule,
        normalizer,
        b,
        guidance=1.0,
        n_corrector=0,
        device=torch.device("cpu"),
    )
    theta0, frac0 = seen[0]
    assert float(theta0.min()) >= 0.0 and float(theta0.max()) < 1.0
    assert float(theta0.mean()) == pytest.approx(0.5, abs=0.15)
    assert float(theta0.min()) < 0.1 and float(theta0.max()) > 0.9
    # A prior read off the coordinates would land in [0, 0.5] and would match
    # the geometric angle; this does neither.
    pair_index = dense_pair_index(b["natoms"])
    triplet_index = dense_triplet_index(pair_index, num_nodes=8)
    _, _, r, _, _ = minimum_image_geometry(
        frac0, torch.eye(3).repeat(2, 1, 1) * 4.0, *pair_index
    )
    geometric = clean_angle_state(r, triplet_index[0], triplet_index[1])
    assert float(theta0.max()) > 0.5
    assert not torch.allclose(theta0, geometric, atol=0.05)


def test_sample_discards_the_angular_state_by_default():
    """J11: the crystal is (F, L); Theta is diagnostics, on request only."""
    model, schedule, normalizer = _tiny_model()
    b = _batch(seed=14)
    plain = sample(
        model,
        schedule,
        normalizer,
        b,
        guidance=1.0,
        n_corrector=0,
        device=torch.device("cpu"),
    )
    # ``diverged`` is unconditional: it is the per-crystal validity flag the
    # caller must consult before scoring a sample, not a diagnostic.  The
    # angular state is what this test is about, and it stays absent.
    assert set(plain) == {"frac", "lattice", "natoms", "diverged"}
    assert plain["diverged"].shape == (b["natoms"].shape[0],)
    assert not bool(plain["diverged"].any())
    with_latents = sample(
        model,
        schedule,
        normalizer,
        b,
        guidance=1.0,
        n_corrector=0,
        device=torch.device("cpu"),
        return_latents=True,
    )
    assert set(with_latents) == {
        "frac",
        "lattice",
        "natoms",
        "diverged",
        "theta_state",
        "triplet_index",
    }
    theta = with_latents["theta_state"]
    assert float(theta.min()) >= 0.0 and float(theta.max()) < 1.0
    assert theta.shape[0] == with_latents["triplet_index"][0].shape[0]


def test_a_diverged_crystal_is_quarantined_not_fatal():
    """One crystal leaving the reals must not take the batch with it.

    The failure this guards against is not hypothetical: an angular score
    that overflows becomes a NaN the moment ``wrap_frac`` touches it
    (``inf - floor(inf)``), and with a line graph that NaN reaches the
    lattice head, whose ``x0_clip`` bounds an infinity but not a NaN.  A
    single such crystal used to abort every structure sampled alongside it.

    Sampling is block-diagonal by crystal, so the correct behaviour is to
    record that crystal as invalid and leave its neighbours bit-for-bit
    untouched.  Both halves are asserted here; the second is the one that
    makes the surviving samples usable as results.
    """
    model, schedule, normalizer = _tiny_model()
    b = _batch(seed=21)
    _, triplet_index = _indices(b)
    victim = 1
    kw = dict(guidance=1.0, n_corrector=1, device=torch.device("cpu"))

    torch.manual_seed(3)
    clean = sample(model, schedule, normalizer, b, **kw)
    assert not bool(clean["diverged"].any())

    victim_triplets = triplet_index[2] == victim
    original = model.forward

    def poisoned(*args, **kwargs):
        out = original(*args, **kwargs)
        if out.get("angle") is not None:
            eps = out["angle"]["eps"]
            if eps.shape[0] == victim_triplets.shape[0]:
                eps = eps.clone()
                eps[victim_triplets] = float("inf")
                out["angle"]["eps"] = eps
        return out

    model.forward = poisoned
    try:
        torch.manual_seed(3)
        got = sample(model, schedule, normalizer, b, **kw)
    finally:
        model.forward = original

    assert bool(got["diverged"][victim])
    assert int(got["diverged"].sum()) == 1
    # Still a usable batch: nothing non-finite escapes to the caller.
    assert bool(torch.isfinite(got["frac"]).all())
    assert bool(torch.isfinite(got["lattice"]).all())
    # And the innocent crystals are untouched, exactly.
    keep = torch.ones_like(got["diverged"])
    keep[victim] = False
    nodes = keep[b["node_graph_id"]]
    assert torch.equal(got["frac"][nodes], clean["frac"][nodes])
    assert torch.equal(got["lattice"][keep], clean["lattice"][keep])


# ── the training objective ───────────────────────────────────────────────
@pytest.mark.parametrize("weighting", ["uniform", "relevance"])
def test_training_step_runs_and_reaches_every_channel(weighting):
    model, schedule, normalizer = _tiny_model(loud=True)
    b = _batch(seed=15)
    losses = diffusion_loss(
        model,
        schedule,
        normalizer,
        b,
        {"composition": 0.1},
        lattice_weight=1.0,
        frac_weight=10.0,
        angle_weight=1.0,
        angle_loss_weighting=weighting,
    )
    losses["loss"].backward()
    assert float(losses["loss_angle"]) > 0.0
    touched = {
        name
        for name, p in model.named_parameters()
        if p.grad is not None and float(p.grad.abs().sum()) > 0
    }
    assert any("angle_state_embedding" in n for n in touched)
    assert any("angle_head" in n for n in touched)
    assert any("alignn_layers" in n for n in touched)
    assert any("edge_embedding" in n for n in touched)


def test_loss_weighting_choices_differ_without_changing_the_state_set():
    pred = torch.tensor([0.5, -0.5, 2.0])
    target = torch.zeros(3)
    weight = torch.tensor([1.0, 0.0, 0.0])
    uniform = float(angle_score_loss(pred, target, weight, "uniform"))
    relevance = float(angle_score_loss(pred, target, weight, "relevance"))
    assert uniform == pytest.approx((0.25 + 0.25 + 4.0) / 3.0)
    assert relevance == pytest.approx(0.25)
    assert uniform != relevance


# ── J12: backward compatibility ──────────────────────────────────────────
def test_old_angle_diffusion_config_resolves_to_the_legacy_arm():
    """An auxiliary-angle checkpoint must never load as the new model."""
    assert resolve_angle_mode(None, True) == "derived_aux"
    assert resolve_angle_mode(None, False) == "off"
    assert resolve_angle_mode(None, None) == "off"
    assert resolve_angle_mode("independent", True) == "independent"
    model = ALIGNNCSPDenoiser(**SMALL, angle_diffusion=True)
    assert model.angle_mode == "derived_aux"
    assert model.angle_state_embedding is None
    cfg = {
        "hidden_features": 32,
        "alignn_layers": 2,
        "gcn_layers": 1,
        "knn": 12,
        "num_steps": 50,
        "angle_diffusion": True,
    }
    assert denoiser_config_from_run(cfg)["angle_mode"] == "derived_aux"
    cfg["angle_mode"] = "independent"
    assert denoiser_config_from_run(cfg)["angle_mode"] == "independent"


def test_independent_mode_builds_no_geometric_angle_encoder():
    model = ALIGNNCSPDenoiser(**SMALL, **ablation_config("B3"))
    assert model.angle_mode == "independent"
    assert model.angle_diffusion is True
    assert model.angle_embedding is None
    assert model.angle_state_embedding is not None
    keys = set(model.state_dict())
    assert not any(k.startswith("angle_embedding") for k in keys)
    assert any(k.startswith("angle_state_embedding") for k in keys)


def test_state_encoding_is_periodic_in_the_state():
    """Whole turns are invisible; a half turn is not.

    The geometric encoders fold the circle through ``acos``, which is right
    for a physical bond angle and wrong for a state noise can carry anywhere.
    """
    model = ALIGNNCSPDenoiser(**SMALL, **ablation_config("B3")).eval()
    phi = torch.rand(32)
    with torch.no_grad():
        base = model.angle_state_embedding(phi)
        shifted = model.angle_state_embedding(phi + 2.0)
        moved = model.angle_state_embedding(wrap_frac(phi + 0.5))
    assert torch.allclose(base, shifted, atol=1e-4)
    assert float((base - moved).abs().max()) > 1e-3


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="angle_mode must be one of"):
        ALIGNNCSPDenoiser(**SMALL, angle_mode="sometimes")
    with pytest.raises(ValueError, match="angle_state_basis must be one of"):
        ALIGNNCSPDenoiser(
            **SMALL, angle_mode="independent", angle_state_basis="cosine_rbf"
        )


def test_angular_consistency_is_a_circular_distance():
    a = torch.tensor([0.0, 0.9, 0.25])
    b = torch.tensor([0.0, 0.1, 0.75])
    d = circular_turn_distance(a, b)
    assert torch.allclose(d, torch.tensor([0.0, 0.2, 0.5]), atol=1e-6)
    assert float(d.max()) <= 0.5 + 1e-6
    assert math.isfinite(float(d.sum()))
