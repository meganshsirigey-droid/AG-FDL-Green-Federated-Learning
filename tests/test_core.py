"""Unit tests for the AG-FDL math: energy, aggregation, compression, scheduling, partitioning."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agfdl.aggregation import aggregate, energy_adaptive_weights, fedavg_weights, green_scores  # noqa: E402
from agfdl.carbon import CarbonTraces, start_hour_for_seed  # noqa: E402
from agfdl.compression import Compressor, quantize_int8_blockwise, topk_sparsify  # noqa: E402
from agfdl.data import partition_dirichlet, partition_iid  # noqa: E402
from agfdl.energy import ClientProfile, DeviceProfile, EnergyModel, assign_profiles  # noqa: E402
from agfdl.metrics import jain_index, rounds_to_target  # noqa: E402
from agfdl.scheduling import (FuzzyScheduler, GreedyCarbonScheduler, GreenFuzzySystem,  # noqa: E402
                              RandomScheduler, SelectionContext)
from agfdl.scheduling.fuzzy import trapmf, trimf  # noqa: E402


# ------------------------------------------------------------------------------ energy
def test_energy_formulas_by_hand():
    em = EnergyModel(sec_per_sample_ref=0.002, comm_kwh_per_mb=0.00003)
    dev = DeviceProfile("laptop", power_w=40.0, speed_factor=1.0)
    # 1000 samples * 0.002 s = 2 s; 40 W * 2 s = 80 J = 80/3.6e6 kWh
    assert em.compute_kwh(dev, 1000) == pytest.approx(80 / 3.6e6)
    assert em.comm_kwh(10.0) == pytest.approx(0.0003)
    rep = em.report(dev, 1000, 10.0, carbon_intensity=200.0)
    assert rep.co2_g == pytest.approx((80 / 3.6e6 + 0.0003) * 200.0)
    assert rep.total_kwh == pytest.approx(80 / 3.6e6 + 0.0003)


def test_slow_device_takes_longer():
    em = EnergyModel(0.002, 0.0)
    pi = DeviceProfile("pi", 6.0, 8.0)
    assert em.compute_seconds(pi, 100) == pytest.approx(100 * 0.002 * 8)


def test_co2_scales_linearly_with_carbon_intensity():
    em = EnergyModel(0.002, 0.00003)
    dev = DeviceProfile("x", 10, 1)
    a = em.report(dev, 500, 4.0, 100).co2_g
    b = em.report(dev, 500, 4.0, 300).co2_g
    assert b == pytest.approx(3 * a)


def test_assign_profiles_balanced():
    devs = {n: DeviceProfile(n, 1, 1) for n in ["a", "b", "c", "d", "e"]}
    cl = assign_profiles(20, ["r1", "r2", "r3", "r4"], devs, [10] * 20, seed=0)
    regions = [c.region for c in cl]
    assert all(regions.count(r) == 5 for r in ["r1", "r2", "r3", "r4"])
    assert all([c.device.name for c in cl].count(d) == 4 for d in devs)


# ------------------------------------------------------------------------------ carbon
def test_carbon_traces_load_and_align():
    tr = CarbonTraces(ROOT / "data" / "carbon", ["california", "france", "great_britain", "germany"])
    assert tr.n_hours == 8784
    assert (tr.matrix > 0).all()
    # France (nuclear) is cleaner than Germany on average
    assert tr.matrix[1].mean() < tr.matrix[3].mean()
    s = start_hour_for_seed(0, tr.n_hours, 60, 1)
    assert s % 24 == 0 and s + 60 < tr.n_hours


# ------------------------------------------------------------------------- aggregation
def test_fedavg_weights():
    w = fedavg_weights([100, 300])
    assert np.allclose(w, [0.25, 0.75])


def test_energy_adaptive_b0_equals_fedavg():
    n = [100, 200, 700]
    g = np.array([1.0, 0.5, 0.3])
    assert np.allclose(energy_adaptive_weights(n, g, a=1.0, b=0.0), fedavg_weights(n))


def test_energy_adaptive_favours_green():
    w = energy_adaptive_weights([100, 100], np.array([1.0, 0.25]), b=0.5)
    assert w[0] > w[1] and w.sum() == pytest.approx(1.0)
    assert w[0] / w[1] == pytest.approx(2.0)  # sqrt(1/0.25)


def test_green_scores():
    g = green_scores([1.0, 2.0, 10.0], g_min=0.3)
    assert np.allclose(g, [1.0, 0.5, 0.3])


def test_aggregate():
    gflat = torch.zeros(3)
    out = aggregate(gflat, [torch.ones(3), 3 * torch.ones(3)], np.array([0.5, 0.5]))
    assert torch.allclose(out, 2 * torch.ones(3))


# ------------------------------------------------------------------------- compression
def test_int8_roundtrip_error_small():
    torch.manual_seed(0)
    x = torch.randn(10_000)
    deq, nbytes = quantize_int8_blockwise(x, 2048)
    assert nbytes == 10_000 + 4 * 5
    # max error is at most half a quantization step per block
    assert (deq - x).abs().max() <= x.abs().max() / 127 / 2 + 1e-6


def test_topk_keeps_largest():
    x = torch.tensor([0.1, -5.0, 0.2, 3.0, -0.05])
    out, idx, k = topk_sparsify(x, 0.4)
    assert k == 2
    assert torch.allclose(out, torch.tensor([0.0, -5.0, 0.0, 3.0, 0.0]))


def test_compression_bytes():
    x = torch.randn(1000)
    assert Compressor("none").compress(0, x).num_bytes == 4000
    assert Compressor("topk", 0.1).compress(0, x).num_bytes == 8 * 100
    assert Compressor("topk_int8", 0.1).compress(0, x).num_bytes == 5 * 100 + 4


def test_error_feedback_conserves_mass():
    """With error feedback, sent + residual equals everything the client wanted to send."""
    torch.manual_seed(1)
    c = Compressor("topk", 0.05, error_feedback=True)
    total_in = torch.zeros(500)
    total_sent = torch.zeros(500)
    for _ in range(5):
        d = torch.randn(500)
        total_in += d
        total_sent += c.compress(7, d).tensor
    assert torch.allclose(total_sent + c.residuals[7], total_in, atol=1e-5)


# -------------------------------------------------------------------------- scheduling
def _ctx(ci, kwh, stale, k=2, seed=0):
    ci, kwh = np.asarray(ci, float), np.asarray(kwh, float)
    return SelectionContext(0, k, ci, ci * kwh, kwh, np.asarray(stale), np.ones(len(ci)) * 100,
                            np.random.default_rng(seed))


def test_random_scheduler_k_unique():
    sel = RandomScheduler().select(_ctx([1] * 10, [1] * 10, [0] * 10, k=4))
    assert len(sel) == 4 == len(set(sel))


def test_greedy_picks_lowest_co2():
    sel = GreedyCarbonScheduler(max_staleness=10).select(_ctx([500, 50, 300, 20], [1, 1, 1, 1], [0, 0, 0, 0]))
    assert sel == [1, 3]


def test_greedy_fairness_forces_stale_client():
    sel = GreedyCarbonScheduler(max_staleness=5).select(_ctx([500, 50, 300, 20], [1, 1, 1, 1], [9, 0, 0, 0]))
    assert 0 in sel and 3 in sel


def test_membership_functions():
    assert trimf(5, 0, 5, 10) == pytest.approx(1.0)
    assert trimf(2.5, 0, 5, 10) == pytest.approx(0.5)
    assert trimf(12, 0, 5, 10) == pytest.approx(0.0)
    assert trapmf(50, 0, 0, 80, 200) == pytest.approx(1.0)
    assert trapmf(140, 0, 0, 80, 200) == pytest.approx(0.5)


def test_fuzzy_stage1_hand_computed_case():
    """carbon=40 (fully LOW), energy=0.1 (fully LOW) -> only rule 'LOW,LOW -> HIGH' fires
    with strength 1, so greenness = centroid of the HIGH set [0.55, 0.85, 1, 1] (about 0.83)."""
    fis = GreenFuzzySystem()
    r = fis.stage1.infer(carbon=40, energy=0.1)
    assert r.firing[0] == pytest.approx(1.0)
    assert sum(1 for f in r.firing if f > 0) == 1
    y = fis.stage1.y
    hi = trapmf(y, 0.55, 0.85, 1, 1)
    assert r.value == pytest.approx((hi * y).sum() / hi.sum(), abs=1e-6)


def test_fuzzy_greener_is_higher():
    fis = GreenFuzzySystem()
    g = [fis.infer(c, 0.5, 3).greenness for c in [30, 150, 300, 500]]
    assert g == sorted(g, reverse=True)
    p = [fis.infer(c, 0.5, 3).priority for c in [30, 150, 300, 500]]
    assert p == sorted(p, reverse=True)


def test_fuzzy_monotone_in_staleness():
    """Waiting longer must never lower a client's priority (checked over a grid of inputs)."""
    for scale in [1.0, 1.5]:
        fis = GreenFuzzySystem(scale)
        for c in [30, 120, 220, 320, 450, 580]:
            for e in [0.0, 0.5, 1.0]:
                p = [fis.infer(c, e, s).priority for s in np.arange(0, 20.5, 0.5)]
                assert all(b >= a - 1e-6 for a, b in zip(p, p[1:])), (scale, c, e, p)


def test_fuzzy_stale_dirty_beats_fresh_green():
    """The fairness property: a long-waiting client on a dirty grid outranks a green one that just trained."""
    fis = GreenFuzzySystem()
    assert fis.infer(500, 0.9, 12).priority > fis.infer(40, 0.0, 0).priority


def test_fuzzy_scheduler_selects_green_when_equally_stale():
    sel = FuzzyScheduler().select(_ctx([500, 40, 450, 60], [1, 1, 1, 1], [2, 2, 2, 2]))
    assert sel == [1, 3]


def test_fuzzy_scheduler_rotates_out_fresh_green():
    # client 1 is greenest but just trained (staleness 1); client 0 is dirty but waited 12 rounds
    sel = FuzzyScheduler().select(_ctx([500, 40, 450, 60], [1, 1, 1, 1], [12, 1, 3, 3]))
    assert 0 in sel


def test_greedy_cooldown():
    # client 3 is greenest but trained last round; with cooldown=1 it is skipped
    sel = GreedyCarbonScheduler(max_staleness=10, cooldown=1).select(
        _ctx([500, 50, 300, 20], [1, 1, 1, 1], [3, 3, 3, 1]))
    assert sel == [1, 2]


# ---------------------------------------------------------------- partitions & metrics
def test_partitions_cover_all_samples_once():
    labels = np.repeat(np.arange(10), 100)
    for parts in [partition_iid(labels, 7, np.random.default_rng(0)),
                  partition_dirichlet(labels, 7, 0.5, np.random.default_rng(0))]:
        allidx = np.concatenate(parts)
        assert len(allidx) == 1000 and len(np.unique(allidx)) == 1000


def test_dirichlet_is_skewed():
    labels = np.repeat(np.arange(10), 500)
    parts = partition_dirichlet(labels, 10, 0.1, np.random.default_rng(0))
    # with alpha=0.1, most clients are dominated by a few classes
    dom = [np.bincount(labels[p], minlength=10).max() / len(p) for p in parts]
    assert np.mean(dom) > 0.4


def test_jain_and_target():
    assert jain_index([5, 5, 5, 5]) == pytest.approx(1.0)
    assert jain_index([20, 0, 0, 0]) == pytest.approx(0.25)
    assert rounds_to_target([10, 30, 55, 60], 50) == 3
    assert rounds_to_target([10, 20], 50) is None


# ---------------------------------------------------------------- GA-tuned membership functions
def test_ruspini_terms_sum_to_one():
    from agfdl.scheduling.fuzzy import mf, ruspini_terms
    t = ruspini_terms(100, 350, 0, 600)
    xs = np.linspace(0, 600, 121)
    total = sum(mf(xs, spec) for spec in t.values())
    assert np.allclose(total, 1.0)


def test_ga_fuzzy_still_monotone_in_staleness():
    from agfdl.scheduling.fuzzy import GreenFuzzySystem
    fis = GreenFuzzySystem(1.0, {"carbon": [60, 300], "energy": [0.2, 0.8], "staleness": [2, 10]})
    for c in (40, 200, 450):
        pr = [fis.infer(carbon=c, energy=0.5, staleness=s).priority for s in range(0, 21)]
        assert all(b >= a - 1e-9 for a, b in zip(pr, pr[1:]))
