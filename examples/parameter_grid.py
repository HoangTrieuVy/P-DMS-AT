"""Choose (beta, lambda): plain grid search vs multiresolution Golden-grid search.

Both maximise the Jaccard index of the edges (or PSNR, with --score psnr) against the clean image,
with about the same number of solver runs (the paper's Table 1).

    python examples/parameter_grid.py --save grid.png
"""
import numpy as np
from _common import edge_pixels, finish, parser, setup_matplotlib

from pdms import dms, golden_grid_search, grid_search, jaccard, psnr, true_edges
from pdms.data import add_noise, synthetic_image

BETA_RANGE, LAMB_RANGE = (0.3, 30.0), (1e-4, 1.0)


def main():
    p = parser(__doc__)
    p.add_argument("--score", choices=["psnr", "jaccard"], default="jaccard")
    p.add_argument("--it", type=int, default=150)
    args = p.parse_args()
    setup_matplotlib(args)
    import matplotlib.pyplot as plt

    x = synthetic_image(96)
    z = add_noise(x, 0.1)
    ref = true_edges(x)
    cache = {}

    def run(beta, lamb):
        key = (round(np.log10(beta), 6), round(np.log10(lamb), 6))
        if key not in cache:
            cache[key] = dms(z, beta, lamb, algo="PALM", norm="AT", eps=0.2, max_iter=args.it)
        return cache[key]

    def score(beta, lamb):
        res = run(beta, lamb)
        return psnr(res.x, x) if args.score == "psnr" else jaccard(res.e, ref)

    plain = grid_search(score, np.logspace(*np.log10(BETA_RANGE), 10),
                        np.logspace(*np.log10(LAMB_RANGE), 10))
    golden = golden_grid_search(score, BETA_RANGE, LAMB_RANGE, n_levels=4)
    for name, res in [("grid (100 runs)", plain), ("golden-grid (4 x 25 runs)", golden)]:
        print(f"{name:26s} best {args.score} {res.best_score:.3f} at "
              f"beta={res.best[0]:.3g}, lambda={res.best[1]:.3g}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    betas, lambdas, scores = plain.levels[0]
    extent = [np.log10(lambdas[0]), np.log10(lambdas[-1]), np.log10(betas[0]), np.log10(betas[-1])]
    im = axes[0].imshow(scores, origin="lower", extent=extent, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=axes[0])
    axes[0].set_title(f"grid search: {args.score}")
    colors = plt.cm.autumn(np.linspace(0, 1, len(golden.levels)))
    for (lb, ll, _), c in zip(golden.levels, colors):
        bb, lll = np.meshgrid(np.log10(lb), np.log10(ll), indexing="ij")
        axes[1].scatter(lll, bb, s=12, color=c)
    axes[1].plot(np.log10(golden.best[1]), np.log10(golden.best[0]), "w*", ms=14, mec="k")
    axes[1].set_xlim(extent[:2])
    axes[1].set_ylim(extent[2:])
    axes[1].set_facecolor("0.15")
    axes[1].set_title("golden-grid: one colour per level")
    for ax in axes[:2]:
        ax.set_xlabel("log10 lambda")
        ax.set_ylabel("log10 beta")
    best = run(*golden.best)
    axes[2].imshow(best.x, cmap="gray", vmin=0, vmax=1)
    axes[2].contour(edge_pixels(best.e), levels=[0.5], colors="r", linewidths=0.6)
    axes[2].set_title(f"golden-grid best: {psnr(best.x, x):.2f} dB, "
                      f"J={jaccard(best.e, ref):.2f}")
    axes[2].axis("off")
    fig.tight_layout()
    finish(fig, args)


if __name__ == "__main__":
    main()
