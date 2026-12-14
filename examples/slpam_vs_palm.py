"""Run one DMS scheme on a noisy crop of a BSDS image and show the eps-descent path.

The last figure expects an eps-descent method: ``process()`` then also returns
the image and the edges obtained for each epsilon (outputs 3 and 4).
"""
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dms_path import load_tools_dms  # noqa: E402

tools = load_tools_dms()

SIZE = 300
NOISE_STD = 0.1
METHOD = "SLPAM-eps-descent"  # or "PALM", "SLPAM", "PALM-eps-descent"
NORM_TYPE = "AT"  # or "l1"
EPS = 2
EPS_AT_MIN = 0.002
# Must match the decrease factor used inside tools_dms (eps <- eps / 1.5).
DESCENT_FACTOR = 1.5


def edges_to_pix_contour(cont_edges):
    """Merge horizontal and vertical edges into one pixel map in [0, 1]."""
    return np.clip(cont_edges[:, :, 0] + cont_edges[:, :, 1], 0, 1)


image = Image.open(REPO_ROOT / "testset" / "10081.jpg").convert("L")
image_np = np.asarray(image, dtype=np.float64)[:SIZE, :SIZE] / 255.0
np.random.seed(1)  # legacy seeding kept so the noise matches earlier runs
image_np_noisy = image_np + NOISE_STD * np.random.normal(0, 1, size=image_np.shape)
A = np.ones(image_np_noisy.shape[:2])

time_start = time.time()
model = tools.DMS(beta=3.485, lamb=0.00205, method=METHOD, MaximumIteration=1,
                  noised_image_input=image_np_noisy, norm_type=NORM_TYPE, stop_criterion=1e-4,
                  dk_SLPAM_factor=1e-4, optD="OptD", eps=EPS, eps_AT_min=EPS_AT_MIN, A=A)
out = model.process()
print("time:", time.time() - time_start)
cont = out[0]
print("PSNR:", tools.PSNR(out[1], image_np))

plt.figure()
plt.subplot(321)
plt.imshow(out[1], "gray")
plt.subplot(322)
plt.imshow(image_np_noisy, "gray")
plt.subplot(323)
plt.imshow(edges_to_pix_contour(cont), "gray")
plt.subplot(324)
plt.imshow(edges_to_pix_contour(cont) > EPS_AT_MIN, "gray")
plt.subplot(325)
plt.plot(out[2], label=METHOD)
plt.legend()
plt.show()

if METHOD.endswith("eps-descent"):
    n_eps = min(int(np.ceil(math.log(EPS / EPS_AT_MIN, DESCENT_FACTOR))), len(out[3]))
    plt.figure()
    for i in range(n_eps):
        plt.subplot(3, n_eps, i + 1)
        plt.imshow(out[3][i], "gray")
        plt.subplot(3, n_eps, i + n_eps + 1)
        plt.imshow(edges_to_pix_contour(out[4][i]), "gray")
    plt.show()
