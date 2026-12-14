r"""Discrete Mumford-Shah denoising with PALM and SL-PAM (Le, Foare & Pustelnik, 2022).

Model (denoising, A = identity), eq. (2) of the paper::

    min_{u, e}  1/2 ||u - z||^2  +  beta ||(1 - e) * D0 u||^2  +  lambda R(e)

Discretisation, following the paper's discrete exterior calculus (DEC) set-up:

* The image is a 2D cell complex: pixels are vertices (0-cells), and the contour variable
  ``e`` lives on the edges between neighbouring pixels (1-cells). Faces (2-cells) sit
  between four pixels. Boundaries are periodic, as in the paper's experiments (its Fig. 2),
  so ``|E| = 2N`` and ``|F| = N``.
* ``D0 = [H; V]`` is the oriented vertex-to-edge incidence matrix: ``H`` and ``V`` are the
  horizontal and vertical forward differences. ``e = [e_h; e_v]`` has shape (H, W, 2).
* ``D1 = [V, -H]`` is the edge-to-face incidence matrix, a discrete curl:
  ``(D1 e)_f = (V e_h)_f - (H e_v)_f``. Since H and V commute, ``D1 D0 = 0``.
* ``R`` is either

  - ``"l1"``: ``||e||_1`` (the earlier D-MS model, SL-PAM paper), with e in [0, 1], or
  - ``"AT"``: Ambrosio-Tortorelli, eq. (4): ``R_AT(e) = 1/(4 eps) ||e||^2 + eps ||D1 e||^2``.

Algorithms (one u-step, then one e-step, per iteration):

* ``PALM`` (Algorithm 1): proximal gradient steps on u and on e. With AT, the e-step is
  Proposition 1, ``e = (eta2 D1* D1 + eta1 Id)^{-1} y`` with ``eta1 = 1 + lambda/(2 eps d)``
  and ``eta2 = 2 lambda eps / d``. With periodic boundaries it is solved exactly in the
  Fourier domain: per frequency the matrix is ``eta1 Id + eta2 conj(w) w^T`` with
  ``w = (v, -h)``, inverted by the Sherman-Morrison formula (the paper's block
  inversion lemma).
* ``SLPAM`` (Algorithm 2): same u-step. The e-step is the exact proximal step of
  ``beta S(u, .) + lambda R`` with weight d. With l1 it is separable. With AT it is
  Proposition 2, a linear system whose diagonal part depends on ``(D0 u)^2``. That
  breaks the Fourier structure, so it is solved here by conjugate gradient.
* ``*-eps-descent``: run the solver for ``eps, eps/q, eps/q^2, ...`` down to
  ``eps_min`` (``q = 1.5``), warm-starting each stage from the previous one.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

ALGORITHMS = ("PALM", "SLPAM", "PALM-eps-descent", "SLPAM-eps-descent")
PENALTIES = ("l1", "AT")
EPS_DECREASE = 1.5
STEP_SAFETY = 1.01  # c_k = 1.01 beta L_u and d_k = 1.01 beta L_e, as in the paper


# ---------------------------------------------------------------------------
# DEC operators on the periodic pixel grid
# ---------------------------------------------------------------------------
def _h(a):
    """Horizontal forward difference H (periodic) along axis 1."""
    return np.roll(a, -1, axis=1) - a


def _v(a):
    """Vertical forward difference V (periodic) along axis 0."""
    return np.roll(a, -1, axis=0) - a


def _h_adj(a):
    return np.roll(a, 1, axis=1) - a


def _v_adj(a):
    return np.roll(a, 1, axis=0) - a


def grad(x):
    """D0 = [H; V]: pixels (H, W, C) -> edges (H, W, C, 2)."""
    return np.stack([_h(x), _v(x)], axis=-1)


def grad_adjoint(g):
    """D0^*: edges (H, W, C, 2) -> pixels (H, W, C)."""
    return _h_adj(g[..., 0]) + _v_adj(g[..., 1])


def curl(e):
    """D1 = [V, -H]: edges (H, W, 2) -> faces (H, W)."""
    return _v(e[..., 0]) - _h(e[..., 1])


def curl_adjoint(f):
    """D1^*: faces (H, W) -> edges (H, W, 2)."""
    return np.stack([_v_adj(f), -_h_adj(f)], axis=-1)


def _symbols(h, w):
    """Fourier symbols of H and V on an (h, w) periodic grid."""
    kx = np.exp(2j * np.pi * np.fft.fftfreq(w))[None, :]
    ky = np.exp(2j * np.pi * np.fft.fftfreq(h))[:, None]
    return np.broadcast_to(kx - 1, (h, w)), np.broadcast_to(ky - 1, (h, w))


def prox_at(y, eta1, eta2, symbols):
    """Solve (eta1 Id + eta2 D1* D1) e = y exactly (Proposition 1), y of shape (H, W, 2)."""
    sh, sv = symbols
    yh, yv = np.fft.fft2(y[..., 0]), np.fft.fft2(y[..., 1])
    # D1 in Fourier: w^T e_hat with w = (sv, -sh); D1* D1 = conj(w) w^T (rank one).
    wy = sv * yh - sh * yv
    coef = eta2 * wy / (eta1 + eta2 * (np.abs(sv) ** 2 + np.abs(sh) ** 2))
    eh = (yh - np.conj(sv) * coef) / eta1
    ev = (yv + np.conj(sh) * coef) / eta1
    return np.stack([np.fft.ifft2(eh).real, np.fft.ifft2(ev).real], axis=-1)


# ---------------------------------------------------------------------------
# Objective and metrics
# ---------------------------------------------------------------------------
def penalty(e, norm, eps):
    """Edge penalty R(e)."""
    if norm == "l1":
        return np.abs(e).sum()
    return np.sum(e ** 2) / (4 * eps) + eps * np.sum(curl(e) ** 2)


def energy(x, e, z, beta, lamb, norm="l1", eps=0.02):
    """Value of the D-MS objective."""
    x, z = _as3d(x), _as3d(z)
    coupling = np.sum(((1 - e)[:, :, None, :] * grad(x)) ** 2)
    return 0.5 * np.sum((x - z) ** 2) + beta * coupling + lamb * penalty(e, norm, eps)


def psnr(x, ref, peak=1.0):
    """Peak signal-to-noise ratio in dB, for images in [0, peak]."""
    mse = np.mean((np.asarray(x, float) - np.asarray(ref, float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def true_edges(x, tol=1e-6):
    """Binary edge map (H, W, 2) of a piecewise-constant image."""
    return (np.abs(grad(_as3d(x))).max(axis=2) > tol).astype(float)


def jaccard(e, e_ref, threshold=0.5):
    """Jaccard index between thresholded edges and a binary reference."""
    a, b = e > threshold, e_ref > 0.5
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


# ---------------------------------------------------------------------------
# Block updates
# ---------------------------------------------------------------------------
def _x_step(x, e, z, beta):
    """Proximal gradient step on x (shared by PALM and SL-PAM)."""
    w = (1 - e) ** 2
    lipschitz = 2 * beta * 8 * max(w.max(), 1e-12)  # ||D||^2 <= 8
    tau = 1 / (STEP_SAFETY * lipschitz)
    y = x - tau * 2 * beta * grad_adjoint(w[:, :, None, :] * grad(x))
    return (y + tau * z) / (1 + tau)  # prox of tau/2 ||. - z||^2


def _palm_e_step(e, g2, beta, lamb, norm, eps, symbols):
    lipschitz = 2 * beta * max(g2.max(), 1e-12)
    sigma = 1 / (STEP_SAFETY * lipschitz)
    y = e + sigma * 2 * beta * (1 - e) * g2
    if norm == "l1":
        return np.clip(y - sigma * lamb, 0, 1)
    # Proposition 1 with d_k = 1 / sigma
    return prox_at(y, 1 + sigma * lamb / (2 * eps), 2 * sigma * lamb * eps, symbols)


def _slpam_e_step(e, g2, beta, lamb, norm, eps, d):
    if norm == "l1":
        return np.clip((2 * beta * g2 + d * e - lamb) / (2 * beta * g2 + d), 0, 1)
    # Proposition 2 (times d):
    # (2 beta g2 + d + lambda/(2 eps)) e + 2 lambda eps D1* D1 e = 2 beta g2 + d e_k
    diag = 2 * beta * g2 + d + lamb / (2 * eps)
    shape = e.shape

    def matvec(v):
        v = v.reshape(shape)
        return (diag * v + 2 * lamb * eps * curl_adjoint(curl(v))).ravel()

    op = LinearOperator((e.size, e.size), matvec=matvec)
    precond = LinearOperator((e.size, e.size),
                             matvec=lambda v: v / (diag + 4 * lamb * eps).ravel())
    rhs = (2 * beta * g2 + d * e).ravel()
    sol, _ = cg(op, rhs, x0=e.ravel(), rtol=1e-6, maxiter=200, M=precond)
    return sol.reshape(shape)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
@dataclass
class DMSResult:
    x: np.ndarray                     # restored image, same shape as z
    e: np.ndarray                     # edges (H, W, 2)
    energies: list = field(default_factory=list)   # objective after each iteration
    eps_values: list = field(default_factory=list)  # eps of each stage (eps-descent)
    stage_x: list = field(default_factory=list)     # x at the end of each stage
    stage_e: list = field(default_factory=list)     # e at the end of each stage
    history_x: list = field(default_factory=list)   # snapshots, if record_every > 0
    history_e: list = field(default_factory=list)
    iterations: int = 0


def _as3d(x):
    x = np.asarray(x, dtype=float)
    return x[:, :, None] if x.ndim == 2 else x


def dms(z, beta, lamb, algo="SLPAM", norm="l1", eps=0.02, eps_min=0.002, max_iter=300,
        tol=1e-4, d=1.0, record_every=0, x0=None, e0=None):
    """Minimise the D-MS objective.

    Parameters
    ----------
    z : array (H, W) or (H, W, C), values in [0, 1]
    beta, lamb : smoothing and contour-length weights
    algo : "PALM", "SLPAM", "PALM-eps-descent" or "SLPAM-eps-descent"
    norm : "l1" or "AT"
    eps, eps_min : AT parameter, and the smallest value reached by eps-descent
    max_iter : iterations per stage
    tol : stop when the relative change of (x, e) falls below it
    d : proximal weight d_k of the SL-PAM e-step. The paper uses 1e-4. Here 1 is the
        default because it is more robust: with a tiny d, the first e-step (computed on the
        noisy image) can switch smoothing off almost everywhere and the iterates stall.
    record_every : store (x, e) every that many iterations (0: never)
    """
    if algo not in ALGORITHMS:
        raise ValueError(f"algo must be one of {ALGORITHMS}")
    if norm not in PENALTIES:
        raise ValueError(f"norm must be one of {PENALTIES}")
    if beta <= 0 or lamb <= 0 or eps <= 0:
        raise ValueError("beta, lamb and eps must be positive")

    squeeze = np.ndim(z) == 2
    z = _as3d(z)
    h, w, _ = z.shape
    x = z.copy() if x0 is None else _as3d(x0).copy()
    e = np.zeros((h, w, 2)) if e0 is None else np.array(e0, dtype=float)
    symbols = _symbols(h, w)
    base = algo.replace("-eps-descent", "")

    if algo.endswith("eps-descent"):
        eps_values = [eps]
        while eps_values[-1] / EPS_DECREASE >= eps_min:
            eps_values.append(eps_values[-1] / EPS_DECREASE)
    else:
        eps_values = [eps]

    result = DMSResult(x=x, e=e, eps_values=eps_values)
    for stage_eps in eps_values:
        for _ in range(max_iter):
            x_new = _x_step(x, e, z, beta)
            g2 = np.sum(grad(x_new) ** 2, axis=2)
            if base == "PALM":
                e_new = _palm_e_step(e, g2, beta, lamb, norm, stage_eps, symbols)
            else:
                e_new = _slpam_e_step(e, g2, beta, lamb, norm, stage_eps, d)
            change = (np.linalg.norm(x_new - x) + np.linalg.norm(e_new - e)) / (
                np.linalg.norm(x) + np.linalg.norm(e) + 1e-12)
            x, e = x_new, e_new
            result.iterations += 1
            result.energies.append(energy(x, e, z, beta, lamb, norm, stage_eps))
            if record_every and result.iterations % record_every == 0:
                result.history_x.append(x[..., 0] if squeeze else x.copy())
                result.history_e.append(e.copy())
            if change < tol:
                break
        result.stage_x.append(x[..., 0] if squeeze else x.copy())
        result.stage_e.append(e.copy())

    result.x = x[..., 0] if squeeze else x
    result.e = e
    return result
