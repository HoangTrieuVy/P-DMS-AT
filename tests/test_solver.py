import numpy as np
import pytest

from pdms import dms, grad, grad_adjoint, jaccard, psnr, true_edges
from pdms.solver import _laplacian, _laplacian_eigenvalues
from scipy.fft import dctn, idctn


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


def test_dct_diagonalises_laplacian():
    rng = np.random.default_rng(2)
    e = rng.normal(size=(6, 8, 2))
    eig = _laplacian_eigenvalues(6, 8)
    via_dct = idctn(eig * dctn(e, type=2, axes=(0, 1), norm="ortho"), type=2, axes=(0, 1), norm="ortho")
    assert np.allclose(via_dct, _laplacian(e))


@pytest.mark.parametrize("algo", ["PALM", "SLPAM"])
@pytest.mark.parametrize("norm", ["l1", "AT"])
def test_energy_decreases_and_denoises(algo, norm):
    x, z = synthetic()
    res = dms(z, beta=4, lamb=0.02, algo=algo, norm=norm, eps=0.05, max_iter=150, tol=0)
    en = np.array(res.energies)
    assert np.all(np.diff(en) <= 1e-8 * np.abs(en[:-1]))
    assert psnr(res.x, x) > psnr(z, x) + 3
    assert res.e.min() >= -1e-9 and res.e.max() <= 1 + 1e-9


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
