"""Exact identities of Surplus, checked on random and adversarial inputs."""
import numpy as np, pytest
from speaking_edge import surplus as sp, surrogates as sg, tracking as tr

rng = np.random.default_rng(20261222)
CASES = [rng.normal(size=1000), np.cumsum(rng.normal(size=777)), np.sin(np.arange(500) / 7.0),
         np.ones(50), np.arange(100.0), -np.arange(100.0) ** 2, rng.standard_cauchy(333),
         np.round(rng.normal(size=400)), np.array([0.0, 1.0]), np.array([3.0, 3.0])]


@pytest.mark.parametrize("p", CASES)
def test_S_is_2min(p):
    U, D = sp.up_down(p)
    assert np.isclose(sp.surplus(p), 2 * min(U, D), rtol=1e-10, atol=1e-9)
    assert np.isclose(sp.travel(p), U + D)
    if p[-1] <= p[0]:
        assert np.isclose(sp.surplus(p), 2 * U, rtol=1e-10, atol=1e-9)   # manuscript Lemma 2


@pytest.mark.parametrize("p", CASES)
def test_partition_monotone_and_block_identity(p):
    N = len(p) - 1
    rc = sp.retention_curve(p)
    assert np.all(rc["S_P"] <= rc["S"] + 1e-9)
    assert np.all(np.diff(rc["S_P"]) <= 1e-9)            # nested dyadic partitions: non-increasing
    assert rc["S_P"][-1] >= -1e-9
    for L in range(len(rc["lags"])):
        idx = sp.dyadic_partition(N, L)
        loss, alt = sp.block_losses(p, idx)
        assert np.allclose(loss, alt, atol=1e-8)
        assert np.isclose(loss.sum(), rc["loss"][L], atol=1e-7)


def test_arbitrary_partition_inequality():
    p = CASES[1]
    N = len(p) - 1
    for _ in range(50):
        idx = np.unique(np.concatenate([[0, N], rng.integers(0, N, rng.integers(1, 60))]))
        assert sp.partition_travel(p, idx) - sp.direct(p) <= sp.surplus(p) + 1e-9
        loss, alt = sp.block_losses(p, idx)
        assert np.allclose(loss, alt, atol=1e-8)


def test_ensemble_identities_shared_and_free_endpoints():
    X = rng.normal(size=(40, 300)).cumsum(axis=1)
    e = sp.ensemble_cancellation(X)
    assert np.allclose(e["J"], e["J_alt"], atol=1e-10)
    assert np.isclose(e["J"].sum(), e["L_sync"])
    assert e["L_sync"] >= 0 and e["endpoint_term"] >= -1e-12
    assert np.isclose(e["mean_S"] - e["S_mean"], e["L_sync"] - e["endpoint_term"])
    # shared endpoints: Lemma 5 exactly
    Y = X - X[:, :1]
    Y = Y - np.outer(Y[:, -1], np.linspace(0, 1, Y.shape[1])) + np.linspace(0, -3, Y.shape[1])
    e = sp.ensemble_cancellation(Y)
    assert abs(e["endpoint_term"]) < 1e-9
    assert np.isclose(e["mean_S"] - e["S_mean"], e["L_sync"])
    # weighted measure
    w = rng.dirichlet(np.ones(40))
    e = sp.ensemble_cancellation(Y, w)
    assert np.isclose(e["mean_S"] - e["S_mean"], e["J"].sum())


def test_free_endpoint_counterexample():
    """With different endpoints averaging can ADD Surplus: two monotone paths (S = 0 each)
    whose mean rises then falls. Lemma 5 needs shared endpoints."""
    X = np.array([[0.0, 2.0, 2.0], [0.0, 0.0, -2.0]])
    e = sp.ensemble_cancellation(X)
    assert e["mean_S"] == 0 and np.isclose(e["S_mean"], 2.0)
    assert np.isclose(e["mean_S"] - e["S_mean"], e["L_sync"] - e["endpoint_term"])
    assert e["L_sync"] >= 0            # travel is still never added


def test_group_decomposition():
    X = rng.normal(size=(60, 200)).cumsum(axis=1)
    g = rng.integers(0, 4, 60)
    d = sp.group_decomposition(X, g)
    assert np.isclose(d["L_total"], d["L_within"] + d["L_between"])
    assert d["L_within"] >= 0 and d["L_between"] >= -1e-10


def test_circular_travel_is_not_surplus():
    p = CASES[1]
    assert np.isclose(sp.circular_travel(p) - sp.surplus(p), 2 * sp.direct(p))


def test_surrogate_invariants():
    x = rng.normal(size=4096) ** 3
    assert np.allclose(np.sort(sg.shuffle(x, rng)), np.sort(x))
    y = sg.phase_randomised(x, rng)
    assert np.allclose(np.abs(np.fft.rfft(y)), np.abs(np.fft.rfft(x)), rtol=1e-8, atol=1e-8)
    z = sg.iaaft(x, rng)
    assert np.allclose(np.sort(z), np.sort(x))
    rel = np.sqrt(np.mean((np.abs(np.fft.rfft(z)) - np.abs(np.fft.rfft(x))) ** 2) / np.mean(np.abs(np.fft.rfft(x)) ** 2))
    assert rel < 0.1
    b = sg.block_shuffle(x, rng, 64)
    assert np.allclose(np.sort(b), np.sort(x))


def test_tracker_lemmas():
    for Q, R in [(1, 1), (1, 10), (10, 1), (0.3, 2.0)]:
        K = tr.k_star(Q, R)
        assert np.isclose(R * K ** 2 + Q * K - Q, 0)
        grid = np.linspace(0.01, 0.99, 981)
        assert abs(grid[np.argmin(tr.err_var(grid, Q, R))] - K) < 2e-3
        assert np.isclose(tr.step_var(K, Q, R), Q)                    # Lemma 9
        assert np.all(np.diff(tr.step_var(grid, Q, R)) > 0)
    assert np.isclose(tr.k_star(1, 1), (np.sqrt(5) - 1) / 2)


def test_echo_equals_reduced_gain():
    x, y = tr.simulate(1.0, 1.0, 5000, rng)
    a, K = 0.3, 0.8
    assert np.allclose(tr.run_tracker(y, K, a=a), tr.run_tracker(y, K * (1 - a)))   # Lemma 11, pathwise
