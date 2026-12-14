"""Compare PALM and SL-PAM, with l1 and Ambrosio-Tortorelli edge penalties.

    python examples/compare_schemes.py --save compare.png
"""
from _common import edge_pixels, finish, parser, setup_matplotlib

from pdms import dms, jaccard, psnr, true_edges
from pdms.data import add_noise, synthetic_image

SCHEMES = [("PALM", "l1"), ("SLPAM", "l1"), ("PALM", "AT"), ("SLPAM", "AT")]


def main():
    p = parser(__doc__)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=4.0)
    p.add_argument("--lamb", type=float, default=0.01)
    p.add_argument("--eps", type=float, default=0.2, help="AT epsilon (paper: 0.2)")
    p.add_argument("--it", type=int, default=300)
    args = p.parse_args()
    setup_matplotlib(args)
    import matplotlib.pyplot as plt

    x = synthetic_image(args.size)
    z = add_noise(x, args.noise)
    ref_edges = true_edges(x)

    fig, axes = plt.subplots(2, len(SCHEMES) + 1, figsize=(3.2 * (len(SCHEMES) + 1), 6.6))
    axes[0, 0].imshow(z, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title(f"noisy  {psnr(z, x):.2f} dB")
    axes[1, 0].imshow(edge_pixels(ref_edges), cmap="gray")
    axes[1, 0].set_title("true contours")
    curves = {}
    print(f"{'scheme':12s} {'iters':>5s} {'PSNR':>6s} {'Jaccard':>7s}")
    for k, (algo, norm) in enumerate(SCHEMES, start=1):
        res = dms(z, args.beta, args.lamb, algo=algo, norm=norm, eps=args.eps, max_iter=args.it)
        name = f"{algo}-{norm}"
        curves[name] = res.energies
        score_p, score_j = psnr(res.x, x), jaccard(res.e, ref_edges)
        print(f"{name:12s} {res.iterations:5d} {score_p:6.2f} {score_j:7.3f}")
        axes[0, k].imshow(res.x, cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"{name}  {score_p:.2f} dB")
        axes[1, k].imshow(edge_pixels(res.e), cmap="gray", vmin=0, vmax=1)
        axes[1, k].set_title(f"edges  J={score_j:.2f}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()

    fig2, ax = plt.subplots(figsize=(6, 4))
    for name, en in curves.items():
        ax.semilogy([v - min(min(c) for c in curves.values()) + 1e-6 for v in en], label=name)
    ax.set_xlabel("iteration")
    ax.set_ylabel("objective - best value")
    ax.legend()
    finish(fig, args)
    if args.save:
        args.save = args.save.rsplit(".", 1)[0] + "_energy.png"
    finish(fig2, args)


if __name__ == "__main__":
    main()
