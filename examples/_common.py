"""Helpers shared by the pdms examples."""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--save", default=None, help="save the figure to this path")
    p.add_argument("--no-show", action="store_true", help="do not open a figure window")
    return p


def setup_matplotlib(args):
    if args.no_show:
        matplotlib.use("Agg")


def finish(fig, args):
    import matplotlib.pyplot as plt
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print("saved", args.save)
    if not args.no_show:
        plt.show()


def edge_pixels(e):
    """Edges (H, W, 2) to one pixel map: a pixel is on a contour if either edge is."""
    return np.clip(np.maximum(e[:, :, 0], e[:, :, 1]), 0, 1)
