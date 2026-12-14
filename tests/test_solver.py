import numpy as np
import pytest

from pdms import dms, grad, grad_adjoint, jaccard, psnr, true_edges
from pdms.solver import _symbols, curl, curl_adjoint, prox_at


def synthetic(n=48, noise=0.1, seed=0):
    x = np.full((n, n), 0.2)
    x[8:30, 10:40] = 0.8
    yy, xx = np.mgrid[:n, :n]
    x[(yy - 34) ** 2 + (xx - 20) ** 2 < 64] = 0.5
    rng = np.random.default_rng(seed)
    return x, x + noise * rng.normal(size=x.shape)


def test_grad_adjoint():
    rng = np.random.default_rng(1)
    x, g = rng.normal(size=(7, 9, 3)), rng.normal(size=(7, 9, 3, 2))
    assert np.isclose(np.sum(grad(x) * g), np.sum(x * grad_adjoint(g)))


def test_curl_adjoint():
    rng = np.random.default_rng(3)
    e, f = rng.normal(size=(5, 7, 2)), rng.normal(size=(5, 7))
    assert np.isclose(np.sum(curl(e) * f), np.sum(e * curl_adjoint(f)))


def test_curl_of_gradient_vanishes():
    """DEC exactness D1 D0 = 0 on the periodic complex."""
    u = np.random.default_rng(4).normal(size=(6, 9, 1))
    assert np.allclose(curl(grad(u)[:, :, 0, :]), 0)


def test_prox_at_matches_dense_solve():
    """Proposition 1: (eta1 Id + eta2 D1* D1)^{-1} y, Fourier vs dense matrix."""
    h, w, eta1, eta2 = 4, 5, 1.3, 0.7
    n = h * w * 2
    basis = np.eye(n).reshape(n, h, w, 2)
    mat = np.stack([(eta1 * b + eta2 * curl_adjoint(curl(b))).ravel() for b in basis], axis=1)
    y = np.random.default_rng(5).normal(size=(h, w, 2))
    expected = np.linalg.solve(mat, y.ravel()).reshape(h, w, 2)
    assert np.allclose(prox_at(y, eta1, eta2, _symbols(h, w)), expected)


@pytest.mark.parametrize("algo", ["PALM", "SLPAM"])
@pytest.mark.parametrize("norm", ["l1", "AT"])
def test_energy_decreases_and_denoises(algo, norm):
    x, z = synthetic()
    res = dms(z, beta=4, lamb=0.02, algo=algo, norm=norm, eps=0.05, max_iter=150, tol=0)
    en = np.array(res.energies)
    assert np.all(np.diff(en) <= 1e-8 * np.abs(en[:-1]))
    assert psnr(res.x, x) > psnr(z, x) + 3
    # l1 projects on [0, 1]; with AT the paper adds no constraint and e stays near [0, 1]
    slack = 1e-9 if norm == "l1" else 1e-2
    assert res.e.min() >= -slack and res.e.max() <= 1 + slack


def test_edges_found():
    x, z = synthetic(noise=0.05)
    res = dms(z, beta=4, lamb=0.02, algo="SLPAM", norm="l1", max_iter=300)
    assert jaccard(res.e, true_edges(x)) > 0.6


def test_eps_descent_stages():
    _, z = synthetic()
    res = dms(z, beta=4, lamb=0.02, algo="SLPAM-eps-descent", norm="AT", eps=0.2,
              eps_min=0.02, max_iter=20)
    assert len(res.stage_e) == len(res.eps_values) > 1
    assert np.allclose(np.diff(np.log(res.eps_values)), -np.log(1.5))


def test_color_shared_edges():
    x, z = synthetic()
    zc = np.stack([z, 1 - z, z], axis=2)
    res = dms(zc, beta=4, lamb=0.02, max_iter=30)
    assert res.x.shape == zc.shape and res.e.shape == zc.shape[:2] + (2,)


def test_bad_args():
    with pytest.raises(ValueError):
        dms(np.zeros((4, 4)), 1, 1, algo="nope")


def test_golden_grid_search_finds_peak():
    from pdms import golden_grid_search
    score = lambda b, l: -((np.log10(b) - 0.6) ** 2 + (np.log10(l) + 1.7) ** 2)  # noqa: E731
    res = golden_grid_search(score, (0.1, 100), (1e-4, 1), n_levels=5)
    assert abs(np.log10(res.best[0]) - 0.6) < 0.1 and abs(np.log10(res.best[1]) + 1.7) < 0.1
    assert len(res.levels) == 5
