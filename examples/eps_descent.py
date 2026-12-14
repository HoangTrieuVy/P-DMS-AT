"""Ambrosio-Tortorelli eps-descent: contours sharpen as eps decreases.

    python examples/eps_descent.py --save eps.png
"""
from _common import edge_pixels, finish, parser, setup_matplotlib

from pdms import dms, psnr
from pdms.data import add_noise, synthetic_image


def main():
    p = parser(__doc__)
    p.add_argument("--algo", choices=["PALM", "SLPAM"], default="SLPAM")
    p.add_argument("--eps", type=float, default=2.0, help="first epsilon (paper: 2)")
    p.add_argument("--eps_min", type=float, default=0.02, help="last epsilon (paper: 0.02)")
    p.add_argument("--it", type=int, default=40, help="iterations per eps stage")
    args = p.parse_args()
    setup_matplotlib(args)
    import matplotlib.pyplot as plt

    x = synthetic_image(128)
    z = add_noise(x, 0.1)
    res = dms(z, beta=4, lamb=0.01, algo=f"{args.algo}-eps-descent", norm="AT", eps=args.eps,
              eps_min=args.eps_min, max_iter=args.it)
    stages = list(range(0, len(res.eps_values), max(1, len(res.eps_values) // 5)))
    if stages[-1] != len(res.eps_values) - 1:
        stages.append(len(res.eps_values) - 1)

    fig, axes = plt.subplots(2, len(stages), figsize=(2.8 * len(stages), 5.8))
    for col, s in enumerate(stages):
        axes[0, col].imshow(res.stage_x[s], cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(f"eps={res.eps_values[s]:.3f}\n{psnr(res.stage_x[s], x):.2f} dB")
        axes[1, col].imshow(edge_pixels(res.stage_e[s]), cmap="magma", vmin=0, vmax=1)
        print(f"eps={res.eps_values[s]:.4f}  PSNR={psnr(res.stage_x[s], x):.2f}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    finish(fig, args)


if __name__ == "__main__":
    main()
