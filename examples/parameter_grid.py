"""Grid search of (beta, lambda), scored by PSNR against the clean image.

    python examples/parameter_grid.py --save grid.png
"""
import numpy as np
from _common import edge_pixels, finish, parser, setup_matplotlib

from pdms import dms, jaccard, psnr, true_edges
from pdms.data import add_noise, synthetic_image


def main():
    p = parser(__doc__)
    p.add_argument("--n", type=int, default=7, help="grid points per parameter")
    p.add_argument("--it", type=int, default=150)
    args = p.parse_args()
    setup_matplotlib(args)
    import matplotlib.pyplot as plt

    x = synthetic_image(96)
    z = add_noise(x, 0.1)
    betas = np.logspace(-0.5, 1.5, args.n)
    lambdas = np.logspace(-3, -0.5, args.n)  # wide enough that the optimum is inside
    scores = np.zeros((args.n, args.n))
    jacc = np.zeros_like(scores)
    best = None
    for i, beta in enumerate(betas):
        for j, lamb in enumerate(lambdas):
            res = dms(z, beta, lamb, algo="SLPAM", norm="l1", max_iter=args.it)
            scores[i, j], jacc[i, j] = psnr(res.x, x), jaccard(res.e, true_edges(x))
            if best is None or scores[i, j] > best[0]:
                best = (scores[i, j], beta, lamb, res)
    print(f"best PSNR {best[0]:.2f} dB at beta={best[1]:.3g}, lambda={best[2]:.3g}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    extent = [np.log10(lambdas[0]), np.log10(lambdas[-1]), np.log10(betas[0]), np.log10(betas[-1])]
    for ax, data, title in [(axes[0], scores, "PSNR (dB)"), (axes[1], jacc, "Jaccard of edges")]:
        im = ax.imshow(data, origin="lower", extent=extent, aspect="auto", cmap="viridis")
        ax.set_xlabel("log10 lambda")
        ax.set_ylabel("log10 beta")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    axes[0].plot(np.log10(best[2]), np.log10(best[1]), "r*", ms=14)
    axes[2].imshow(best[3].x, cmap="gray", vmin=0, vmax=1)
    axes[2].contour(edge_pixels(best[3].e), levels=[0.5], colors="r", linewidths=0.6)
    axes[2].set_title(f"best: {best[0]:.2f} dB")
    axes[2].axis("off")
    fig.tight_layout()
    finish(fig, args)


if __name__ == "__main__":
    main()
