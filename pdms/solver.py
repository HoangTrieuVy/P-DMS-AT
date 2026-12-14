r"""Discrete Mumford-Shah denoising with PALM and SL-PAM.

Model (denoising, A = identity)::

    min_{x, e}  1/2 ||x - z||^2  +  beta ||(1 - e) * D x||^2  +  lambda h(e)

* ``x`` is the image, shape (H, W, C). ``z`` is the noisy image.
* ``D`` is the forward-difference gradient with Neumann boundary: ``D x`` has shape
  (H, W, C, 2), the last axis holding horizontal and vertical differences.
* ``e`` lives on the edges between pixels, shape (H, W, 2), shared by all channels.
  ``e`` near 1 marks a contour: it switches off smoothing across that edge.
* ``h`` is either

  - ``"l1"``: ``||e||_1`` with ``e`` in [0, 1], or
  - ``"AT"``: Ambrosio-Tortorelli, ``eps ||D e||^2 + 1/(4 eps) ||e||^2``.

  ``eps`` is in pixels (grid spacing 1). Each unit of contour costs about ``lambda/2``
  with AT and ``lambda`` with l1. Once eps is well below one pixel, a one-pixel-wide
  contour costs ``lambda/(4 eps)``, so contours fade unless lambda is lowered.
  The original ``tools_dms`` library may scale eps differently.

Algorithms (one x-step and one e-step per iteration):

* ``PALM``: a proximal gradient step on each block, with steps set by the
  block Lipschitz constants.
* ``SLPAM``: the same x-step. The e-step minimises the coupling term exactly, plus a
  proximal term ``d/2 ||e - e_k||^2`` (semi-linearized PAM). With ``l1`` this has a
  closed form. With ``AT`` it is a linear system, solved by conjugate gradient.
* ``*-eps-descent``: run the solver for ``eps, eps/q, eps/q^2, ...`` down to
  ``eps_min`` (``q = 1.5``), warm-starting each stage from the previous one.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import LinearOperator, cg

ALGORITHMS = ("PALM", "SLPAM", "PALM-eps-descent", "SLPAM-eps-descent")
PENALTIES = ("l1", "AT")
EPS_DECREASE = 1.5
STEP_SAFETY = 1.01  # PALM steps are 1 / (STEP_SAFETY * Lipschitz constant)


# ---------------------------------------------------------------------------
# Finite differences
# ---------------------------------------------------------------------------
def grad(x):
    """Forward differences of x (H, W, C) -> (H, W, C, 2), zero at the far border."""
    g = np.zeros(x.shape + (2,))
    g[:, :-1, :, 0] = x[:, 1:] - x[:, :-1]
    g[:-1, :, :, 1] = x[1:] - x[:-1]
    return g


def grad_adjoint(g):
    """Adjoint of :func:`grad`: (H, W, C, 2) -> (H, W, C)."""
    gx, gy = g[..., 0], g[..., 1]
    out = np.zeros(g.shape[:-1])
    out[:, :-1] -= gx[:, :-1]
    out[:, 1:] += gx[:, :-1]
    out[:-1] -= gy[:-1]
    out[1:] += gy[:-1]
    return out


def _laplacian(e):
    """D^T D applied to each of the two edge maps; e has shape (H, W, 2)."""
    return grad_adjoint(grad(e))


def _laplacian_eigenvalues(h, w):
    """Eigenvalues of the Neumann Laplacian D^T D in the DCT-II basis, shape (H, W, 1)."""
    ev_h = 2 - 2 * np.cos(np.pi * np.arange(h) / h)
    ev_w = 2 - 2 * np.cos(np.pi * np.arange(w) / w)
    return (ev_h[:, None] + ev_w[None, :])[:, :, None]


# ---------------------------------------------------------------------------
# Objective and metrics
# ---------------------------------------------------------------------------
def penalty(e, norm, eps):
    """Edge penalty h(e); eps in pixels."""
    if norm == "l1":
        return np.abs(e).sum()
    return eps * np.sum(grad(e) ** 2) + np.sum(e ** 2) / (4 * eps)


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


def _palm_e_step(e, g2, beta, lamb, norm, eps, eig):
    lipschitz = 2 * beta * max(g2.max(), 1e-12)
    sigma = 1 / (STEP_SAFETY * lipschitz)
    y = e + sigma * 2 * beta * (1 - e) * g2
    if norm == "l1":
        return np.clip(y - sigma * lamb, 0, 1)
    # prox of sigma*lambda*AT: (1 + s/(2 eps)) e + 2 s eps D^T D e = y, diagonal in DCT
    s = sigma * lamb
    denom = 1 + s / (2 * eps) + 2 * s * eps * eig
    return idctn(dctn(y, type=2, axes=(0, 1), norm="ortho") / denom,
                 type=2, axes=(0, 1), norm="ortho")


def _slpam_e_step(e, g2, beta, lamb, norm, eps, d):
    if norm == "l1":
        return np.clip((2 * beta * g2 + d * e - lamb) / (2 * beta * g2 + d), 0, 1)
    # (2 beta g2 + d + lambda/(2 eps)) e + 2 lambda eps D^T D e = 2 beta g2 + d e_k
    diag = 2 * beta * g2 + d + lamb / (2 * eps)
    shape = e.shape

    def matvec(v):
        v = v.reshape(shape)
        return (diag * v + 2 * lamb * eps * _laplacian(v)).ravel()

    op = LinearOperator((e.size, e.size), matvec=matvec)
    precond = LinearOperator((e.size, e.size),
                             matvec=lambda v: v / (diag + 8 * lamb * eps).ravel())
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
    eps, eps_min : AT parameter in pixels, and the smallest value reached by eps-descent
    max_iter : iterations per stage
    tol : stop when the relative change of (x, e) falls below it
    d : proximal weight of the SL-PAM e-step. A tiny d makes the first e-step, computed
        on the noisy image, switch smoothing off almost everywhere, and the iterates stall
        there. d around 1 avoids that on images in [0, 1].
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
    eig = _laplacian_eigenvalues(h, w)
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
                e_new = _palm_e_step(e, g2, beta, lamb, norm, stage_eps, eig)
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
