"""Colour image: one edge map shared by the three channels.

    python examples/color_denoising.py --save color.png
"""
import numpy as np
from _common import edge_pixels, finish, parser, setup_matplotlib

from pdms import dms, psnr
from pdms.data import add_noise, load_test_image


def main():
    p = parser(__doc__)
    p.add_argument("--image", default="10081.jpg", help="file in testset/")
    p.add_argument("--noise", type=float, default=0.08)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--lamb", type=float, default=0.03)
    p.add_argument("--it", type=int, default=300)
    args = p.parse_args()
    setup_matplotlib(args)
    import matplotlib.pyplot as plt

    x = load_test_image(args.image, crop=(60, 140, 200))
    z = add_noise(x, args.noise)
    res = dms(z, args.beta, args.lamb, algo="SLPAM", norm="l1", max_iter=args.it)
    print(f"noisy {psnr(z, x):.2f} dB -> restored {psnr(res.x, x):.2f} dB "
          f"({res.iterations} iterations)")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    panels = [(x, "clean"), (np.clip(z, 0, 1), f"noisy {psnr(z, x):.2f} dB"),
              (np.clip(res.x, 0, 1), f"SL-PAM-l1 {psnr(res.x, x):.2f} dB")]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title)
    axes[3].imshow(edge_pixels(res.e), cmap="gray_r", vmin=0, vmax=1)
    axes[3].set_title("shared contours")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    finish(fig, args)


if __name__ == "__main__":
    main()
