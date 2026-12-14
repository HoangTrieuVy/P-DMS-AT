# Code audit: P-DMS-AT (December 2026)

Scope: everything tracked in this repository. The paper is Le, Pustelnik & Foare,
*Proximal based strategies for solving Discrete Mumford-Shah with Ambrosio-Tortorelli
penalization on edges*, IEEE SPL 29 (2022), 952–956 (open copy: HAL hal-03381093).

> The full text could not be downloaded during this audit. The summary below of the
> paper comes from prior knowledge of it and of the SL-PAM paper it builds on (Foare,
> Pustelnik & Condat, IEEE TIP 2020). Check it against the PDF before you quote it.

## 1. The paper in brief

Objective (as in the README):

    min_{x,e}  1/2 ||A x - z||^2  +  beta ||(1 - e) ⊙ D x||^2  +  lambda h(e)

* `x` is the restored image, `e` the edges, which live on the gradient grid of `D x`
  (horizontal and vertical differences). `e` near 1 means "an edge is here", which
  switches off the smoothing there.
* `h` is either `||e||_1` (the earlier D-MS model) or the discrete Ambrosio–Tortorelli term
  `h(e) = eps ||D e||^2 + 1/(4 eps) ||e||^2`, which makes contours thin and connected
  when `eps` is small.
* Algorithms: **PALM** (proximal gradient steps on both blocks) and **SL-PAM**
  (a proximal gradient step on `x`, and an exact proximal step on `e`). With the AT term
  the `e` step is a quadratic problem, which the code apparently solves in the Fourier
  domain (the notebook calls it "AT-fourier").
* **eps-descent**: run the solver with `eps` divided by a fixed factor at each stage, until
  `eps_AT_min`. The notebook's log shows factor 1.5 (0.5, 0.333, 0.222, ...).
* Convergence: PALM and SL-PAM converge to a critical point under the Kurdyka–Łojasiewicz
  property, provided the step sizes respect the Lipschitz constants. The eps-descent variant
  is a continuation heuristic; there is no convergence proof for the outer loop.
* The problem is non-convex: results depend on the start point, on `beta` and `lambda`,
  and on `eps`. The paper picks `beta` and `lambda` by grid search against the clean image.

## 2. Findings in the code

### Critical

1. **The solver is not in the repository.** All entry points import `tools_dms`
   (and the notebook also `dms`) from `python_dms/lib/`, which was never committed. No
   result of the paper can be reproduced from this repository, and nothing in it ran.
   The paper's figure scripts (`SPL-fig4/5/6`, MATLAB comparison) were also removed from
   the README and are not here.
2. **`notebooks/demo.ipynb` contained unresolved `git stash` conflict markers**, so it was
   not valid JSON and Jupyter could not open it. *Fixed* (kept the "Updated upstream" side).

### Bugs (fixed in this cleanup)

| Where | Problem |
|---|---|
| `dms_denoiser.py` | `PSNR(out[1], x0)` compared the output in [0, 1] with a reference in [0, 255], so the reported PSNR was meaningless. `PSNR(z, x0)` ran on raw uint8 arrays, where subtraction can wrap around. Both images are now floats in [0, 1]. |
| `dms_denoiser.py` | `.jpeg`, `.JPG`, `.bmp`, `.tif` fell through every branch, so `z` was undefined (NameError). `--z` was optional and crashed on `None`. RGBA PNGs gave 4 channels. |
| `dms_denoiser.py` | `.mat` keys did not match the README (`z` documented, `fNoisy` read). A missing `e_exacte` crashed, though it was never used. |
| `dms_denoiser.py` | `--saveresults type=bool` is True for any string, including "False", and it was ignored anyway. Replaced by `--save PATH` and `--no-show`. |
| `dms_denoiser.py` | With `--x`, edge maps for `--edges distinct` were not averaged across channels, as they were without `--x`. |
| `denoiser_IDE.py` | Combo-box indices were off by one: the placeholder was index 0, but the handler treated 1 as "median" and 2 as "DMS". `edges_combo_box` never hid again. |
| `denoiser_IDE.py` | The median branch called the undefined `denoise_method1`. The TV branch used the undefined `image`, `param1` and `denoise_method3`. Both also read the undefined `edges` and `start` later on, so every method other than DMS crashed. The TV option has been removed, since it was never implemented. |
| `denoiser_IDE.py` | Empty beta or lambda fields crashed (`float('')`), although the placeholder promised a "Golden-Grid-Search" default that does not exist. Without an algorithm selected, `mit` was undefined. A failed image load (`cv2.imread` returning `None`) crashed. Saving before denoising crashed. |
| `denoiser_IDE.py` | `QImage` borrowed numpy buffers that were then garbage-collected: a use-after-free that can show garbage or crash. Pixmaps now own a copy. |
| `denoiser_IDE.py`, examples | `sys.path.insert(0, 'python_dms/lib/')` depended on the current folder. The import is now resolved from the file's location by `dms_path.py`, with a clear error if the solver is missing. |
| `slpam_vs_palm.py` | It read `10081.jpg` from the current folder (the file is in `testset/`), and `time` was only defined through a star import. |
| README | Wrong clone URL (`GGS-DMS`), `cd your_repo`, typos in the commands (`SLPAM--norm`, `SLPAMeps-descent`), Windows-only paths, "minimizing the PSNR" (it is maximized), a `--x` hyper-parameter search that does not exist, "default method is PALM" (the script's default is SLPAM). |

### Remaining issues (not fixed: they need the solver or the author's decision)

* **Notebook:** the PALM-eps-descent cell builds `z_crop`/`A_crop` but passes the full `z`.
  The comparison figure draws the PALM contours on `ax2` (the SL-PAM panel) instead of `ax3`.
* **Hidden coupling:** `slpam_vs_palm.py` assumes an eps decrease factor of 1.5 and that
  eps-descent methods return the per-eps outputs `out[3]` and `out[4]`. The GUI assumes the
  shape of `out[0]` (H, W, 2[, C]). None of this is documented, because the solver is missing.
* **Hard-coded settings in the GUI:** `eps=0.2`, `eps_AT_min=0.02`, and 5 to 10 iterations,
  which is far below the 300 used on the command line. The GUI's results will not be
  converged. It also runs the solver on the UI thread, so the window freezes until it finishes.
* **Hyper-parameter search:** the "GGS" (golden grid search) mentioned in the GUI and in the
  old repository name is not implemented anywhere in this repository.
* **No tests, no CI, no pinned environment.** Results also depend on the JPEG decoder:
  `slpam_vs_palm.py` now decodes with Pillow instead of OpenCV, and the two can differ
  by ±1 grey level.

## 3. Risks

| Risk | Severity | Notes / mitigation |
|---|---|---|
| Reproducibility: the core algorithm is missing | **High** | Commit `python_dms/lib` (or vendor it as a package) with a pinned version. Add one script per paper figure, with fixed seeds. |
| Scientific validity of shown PSNRs | **High** (before this fix) | Earlier PSNR printouts from `dms_denoiser.py --x` were computed on mismatched scales. Recompute any numbers taken from it. |
| Licensing | Medium | The first commit switched LICENSE from GPL-3.0 to MIT. The GUI imports PyQt5, which is GPL-3.0 or commercial, so a distributed GUI is covered by the GPL. Either say so (now in the README), or switch to PySide6 (LGPL). Check that every co-author agreed to the MIT relicensing. |
| Vulnerable dependency pin | Medium | `Pillow == 9.2.0` has known CVEs, including arbitrary code execution through `ImageMath.eval` (CVE-2023-50447) and a buffer overflow (CVE-2024-28219), and has no wheels for recent Python. Now `>=10.3.0`. |
| Leaked environment details | Low | `.idea/webServers.xml` exposed an SFTP account name, port tunnel and server path (`/projects/Sirocco/2021_TrieuVy`). Removed and ignored, but it stays in git history. No password was in it. |
| Untrusted inputs | Low | Images go through Pillow/OpenCV (Pillow's decompression-bomb guard is on). `.mat` files go through `scipy.io.loadmat`, which does not run code. No `pickle` or `allow_pickle`. |
| Numerical behaviour | Medium | A non-convex model is sensitive to `beta`, `lambda` and `eps`. Small `eps_AT_min` with few iterations can give unconverged or fragmented contours. There is no stopping report beyond the criterion curve `out[2]`. Consider logging the final criterion and relative change, and warning when `MaximumIteration` is reached. |
| Performance | Low–Medium | The README says SL-PAM with AT is costly. The GUI has no progress feedback or cancel button and freezes on large images. |

## 4. Suggested next steps

1. Commit the solver (`python_dms/lib/tools_dms.py`, `dms.py`), or point to the repository
   that has it.
2. Add a tiny regression test: a synthetic piecewise-constant image, checking the PSNR of each
   algorithm and that the criterion decreases monotonically for PALM and SL-PAM.
3. Add scripts that reproduce figures 4–6 of the paper, with seeds and parameter grids.
4. Run the solver in a `QThread` in the GUI, and expose eps and the iteration count.
