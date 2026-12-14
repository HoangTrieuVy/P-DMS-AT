"""Joint denoising and contour detection with the discrete Mumford-Shah model.

Example:
    python examples/dms_denoiser.py --z notebooks/10081_noisy.jpg --algo SLPAM --b 4 --l 1e-2
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dms_path import load_tools_dms  # noqa: E402

ALGOS = ["PALM", "SLPAM", "PALM-eps-descent", "SLPAM-eps-descent"]
MAT_NOISY_KEYS = ("z", "fNoisy")
MAT_CLEAN_KEYS = ("x", "f")


def parse(argv=None):
    parser = argparse.ArgumentParser(description="Discrete Mumford-Shah functional")
    parser.add_argument("--z", required=True, help="noisy image path (image file or .mat)")
    parser.add_argument("--x", default=None, help="original (clean) image path, used to report PSNR")
    parser.add_argument("--b", type=float, default=10, help="beta")
    parser.add_argument("--l", type=float, default=2e-2, help="lambda")
    parser.add_argument("--edges", choices=["similar", "distinct"], default="similar",
                        help="one edge map for all channels, or one per channel")
    parser.add_argument("--algo", choices=ALGOS, default="SLPAM")
    parser.add_argument("--norm", choices=["l1", "AT"], default="l1")
    parser.add_argument("--eps", type=float, default=0.02, help="epsilon of the AT penalization")
    parser.add_argument("--eps_AT_min", type=float, default=0.02,
                        help="smallest epsilon for the eps-descent algorithms")
    parser.add_argument("--it", type=int, default=300, help="maximum number of iterations")
    parser.add_argument("--color", choices=["grayscale", "color"], default="color")
    parser.add_argument("--save", default=None, help="save the result figure to this path")
    parser.add_argument("--no-show", action="store_true", help="do not open a figure window")
    return parser.parse_args(argv)


def _from_mat(data, keys, path):
    for key in keys:
        if key in data:
            return data[key]
    raise KeyError(f"{path}: none of the variables {keys} found")


def load_image(path, color):
    """Load an image as float in [0, 1]: (H, W) for grayscale, (H, W, 3) for color."""
    img = Image.open(path)
    img = img.convert("L" if color == "grayscale" else "RGB")
    return np.asarray(img, dtype=np.float64) / 255.0


def load_inputs(args):
    """Return (z, x0, A). x0 is None when no clean image is given."""
    if Path(args.z).suffix.lower() == ".mat":
        data = scipy.io.loadmat(args.z)
        z = np.asarray(_from_mat(data, MAT_NOISY_KEYS, args.z), dtype=np.float64)
        x0 = next((np.asarray(data[k], dtype=np.float64) for k in MAT_CLEAN_KEYS if k in data), None)
        A = data.get("A_python", np.ones(z.shape[:2]))
    else:
        z = load_image(args.z, args.color)
        x0 = None
        A = np.ones(z.shape[:2])
    if args.x is not None:
        x0 = load_image(args.x, "grayscale" if z.ndim == 2 else "color")
    if x0 is not None and x0.shape != z.shape:
        raise ValueError(f"clean image shape {x0.shape} does not match noisy image shape {z.shape}")
    return z, x0, A


def contour_map(edges, edge_mode):
    """Edge array to draw: per-channel edges are averaged over the channels."""
    return np.mean(edges, axis=3) if edge_mode == "distinct" else edges


def run(args):
    tools = load_tools_dms()
    print(f"Discrete Mumford-Shah functional using {args.algo}-{args.norm}")
    z, x0, A = load_inputs(args)

    model = tools.DMS(
        norm_type=args.norm,
        edges=args.edges,
        beta=args.b,
        lamb=args.l,
        eps=args.eps,
        stop_criterion=1e-4,
        MaximumIteration=args.it,
        method=args.algo,
        noised_image_input=z,
        optD="OptD",
        dk_SLPAM_factor=1e-4,
        eps_AT_min=args.eps_AT_min,
        A=A,
    )
    edges, x_hat = model.process()[:2]

    title = f"{args.algo}-{args.norm}-Denoised"
    panels = ([("Original", x0, None)] if x0 is not None else []) + [
        ("Noisy", z, x0),
        (title, x_hat, x0),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
    fig.subplots_adjust(wspace=0.1, hspace=0)
    for ax, (name, img, ref) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
        ax.axis("off")
        if ref is not None:
            ax.text(0.5, -0.1, f"PSNR: {tools.PSNR(img, ref):.2f}", size=12, ha="center",
                    transform=ax.transAxes)
    tools.draw_contour(contour_map(edges, args.edges), "", fig=axes[-1])

    if args.save:
        fig.savefig(args.save, bbox_inches="tight", pad_inches=0)
    if not args.no_show:
        plt.show()
    return edges, x_hat


if __name__ == "__main__":
    run(parse())
