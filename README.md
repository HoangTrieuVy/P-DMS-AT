# P-DMS-AT: denoise an image and find its contours, in one go

Code for the paper

> **Proximal based strategies for solving Discrete Mumford-Shah with Ambrosio-Tortorelli penalization on edges**<br>
> Hoang Trieu Vy Le, Marion Foare, Nelly Pustelnik<br>
> *IEEE Signal Processing Letters*, vol. 29, pp. 952–956, 2022 ·
> [IEEE](https://ieeexplore.ieee.org/abstract/document/9723590) · [PDF (HAL)](https://hal.science/hal-03381093/file/SPL.pdf)

<p align="center">
  <a href="docs/presentation.mp4"><img src="docs/gifs/06_algorithm.gif" width="80%" alt="The algorithm restores a noisy image while yellow contours appear"></a>
  <br>
  <b>▶ <a href="docs/presentation.mp4">Watch the 5-minute video presentation</a></b> (MP4, 17 MB)
</p>

**In one sentence:** from a noisy (and possibly blurred) image, we recover a clean image
**and** its contours at the same time. The contours are placed *between* pixels and
penalised with a discrete version of the Ambrosio–Tortorelli functional, and two
proximal algorithms with convergence guarantees solve the problem.

**Contents:**
[The paper in 8 pictures](#the-paper-in-8-pictures) ·
[Quick start](#quick-start) ·
[Examples](#examples) ·
[What is in this repository](#what-is-in-this-repository) ·
[Rebuild the video](#rebuild-the-video-and-gifs) ·
[Citation](#citation)

---

## The paper in 8 pictures

### 1. The problem

<img src="docs/gifs/01_problem.gif" width="60%" align="right">

We observe **z = Au + n**: the true image *u*, blurred by *A* and corrupted by Gaussian
noise *n*.

Most methods first restore *u*, then extract contours from the result. Here, we estimate the
image *û* **and** its contours *ê* **jointly**.

<br clear="right">

### 2. The model: discrete Mumford–Shah

<img src="docs/gifs/02_model.gif" width="60%" align="right">

$$\min_{u,e}\ \tfrac12\|Au-z\|_2^2+\beta\,\|(1-e)\odot D_0u\|_2^2+\lambda\,R(e)$$

- the first term keeps *u* close to the data;
- the second term smooths *u* everywhere, **except** where *e* = 1 (a contour);
- the third term keeps the contours short.

β and λ balance the three terms.

<br clear="right">

### 3. Contours live between pixels

<img src="docs/gifs/03_edges.gif" width="60%" align="right">

Pixels are the vertices of a grid. Each contour variable *e* sits on an **edge** between
two neighbouring pixels.

*D₀* takes differences between neighbours. Where the image jumps, *e* turns on, and the
smoothing across that edge switches off.

<br clear="right">

### 4. A discrete curl, D₁

<img src="docs/gifs/04_curl.gif" width="60%" align="right">

The grid is treated as a *cell complex* (vertices, edges, faces), following discrete
exterior calculus:

- *D₀ = [H; V]* maps pixels to edges;
- *D₁ = [V, −H]* maps edges to faces: it circulates around each small square.

Since *D₁D₀ = 0*, *D₁e* only sees where contours start, stop or break.

<br clear="right">

### 5. The Ambrosio–Tortorelli penalty on edges

<img src="docs/gifs/05_at_penalty.gif" width="60%" align="right">

$$R_{AT}(e)=\frac{1}{4\varepsilon}\|e\|_2^2+\varepsilon\,\|D_1e\|_2^2$$

- the first term asks for **few** contour edges;
- the second term asks for contours that **do not break**: a straight line costs 2, the
  same edges scattered cost 12.

As ε → 0, the contours become thin.

<br clear="right">

### 6. Two proximal algorithms

<img src="docs/gifs/06_algorithm.gif" width="60%" align="right">

Each iteration alternates between the image *u* and the contours *e*:

- **PALM-AT**: the contour update has a closed form, solved exactly with FFTs. It is fast.
- **SL-PAM-AT**: exact contour step, slightly better results, but it needs a linear
  solve at each iteration. It is slow.

Both converge to a critical point.

<br clear="right">

### 7. Letting ε decrease: 2 ↘ 0.02

<img src="docs/gifs/07_eps_descent.gif" width="60%" align="right">

A large ε gives thick contours that find the discontinuities. Decreasing ε, and warm-starting
each stage from the previous one, then **thins** them.

This mimics the Γ-convergence of Ambrosio–Tortorelli to Mumford–Shah.

<br clear="right">

### 8. Results

<img src="docs/gifs/08_results.gif" width="60%" align="right">

Contour quality, measured by the Jaccard index (higher is better), from Table 2 of the
paper:

| Method | Jaccard |
|---|---|
| T-ROF (restore, then threshold) | 0.530 |
| PALM-ℓ1 / SL-PAM-ℓ1 | 0.869 / 0.876 |
| PALM-AT / SL-PAM-AT, ε = 0.2 | 0.869 / 0.883 |
| **PALM-AT / SL-PAM-AT, ε = 2 ↘ 0.02** | **0.886 / 0.899** |

β and λ are chosen by a *multiresolution Golden-grid search*: a 5×5 grid, zoomed in around
the best point at each level.

<br clear="right">

---

## Quick start

```bash
git clone https://github.com/HoangTrieuVy/P-DMS-AT
cd P-DMS-AT
pip install -r requirements.txt
```

Denoise an image and get its contours in a few lines:

```python
import numpy as np
from pdms import dms, psnr
from pdms.data import synthetic_image, add_noise

clean = synthetic_image(128)             # grayscale image in [0, 1]
noisy = add_noise(clean, 0.1)            # add Gaussian noise, std 0.1

res = dms(noisy, beta=4, lamb=0.01, algo="PALM", norm="AT", eps=0.2)

print(f"PSNR: {psnr(noisy, clean):.1f} dB -> {psnr(res.x, clean):.1f} dB")
image, contours = res.x, res.e           # contours: shape (H, W, 2), horizontal and vertical edges
```

The main options of `dms(...)`:

| Option | Values | Meaning |
|---|---|---|
| `algo` | `"PALM"`, `"SLPAM"`, `"PALM-eps-descent"`, `"SLPAM-eps-descent"` | algorithm; `-eps-descent` lets ε decrease |
| `norm` | `"AT"`, `"l1"` | contour penalty: Ambrosio–Tortorelli, or ℓ1 |
| `beta`, `lamb` | > 0 | smoothness weight β, contour-length weight λ |
| `eps`, `eps_min` | e.g. `2`, `0.02` | ε of AT; with eps-descent, from `eps` down to `eps_min` |
| `max_iter`, `tol` | e.g. `300`, `1e-4` | iterations per stage, and the stopping tolerance |

Colour images (H × W × 3) work too: the three channels share one contour map.

---

## Examples

Each script runs on its own and takes `--save FILE` and `--no-show`. Their outputs are in
[`docs/figures/`](docs/figures).

| Script | What it shows |
|---|---|
| [`examples/compare_schemes.py`](examples/compare_schemes.py) | PALM vs SL-PAM, ℓ1 vs AT, on a synthetic image (PSNR, Jaccard, convergence) |
| [`examples/eps_descent.py`](examples/eps_descent.py) | contours thinning as ε goes from 2 to 0.02 |
| [`examples/parameter_grid.py`](examples/parameter_grid.py) | plain grid search vs Golden-grid search for (β, λ) |
| [`examples/color_denoising.py`](examples/color_denoising.py) | a real colour photo with shared contours |

```bash
python examples/compare_schemes.py
```

![PALM and SL-PAM with l1 and AT penalties](docs/figures/compare_schemes.png)

---

## What is in this repository

```
pdms/                     the method (NumPy)
  solver.py                 D0, D1, PALM / SL-PAM, l1 and AT, eps-descent
  search.py                 grid search and multiresolution Golden-grid search
  data.py                   test images
examples/                 runnable examples (see above)
tests/                    unit tests: python -m pytest tests
visualizations/           Manim scenes behind the video and the GIFs
docs/                     presentation.mp4, GIFs and figures
testset/                  four BSDS500 images
notebooks/demo.ipynb      notebook using the original solver
denoiser_IDE.py           small PyQt5 GUI (median filter or DMS)
AUDIT.md                  code audit and notes on the paper
```

<details>
<summary><b>About <code>pdms/</code> and the original solver</b></summary>

`pdms/` is a compact re-implementation of the paper, written from its equations:
periodic boundaries, `D1 = [V, −H]`, Proposition 1 solved in the Fourier domain and
Proposition 2 by conjugate gradient. It covers denoising (`A` = identity). Two differences
from the paper:
- SL-PAM uses a proximal weight `d = 1` by default (the paper uses `1e-4`, which can stall);
- the live results in the video come from `pdms/`. Only the Table 2 numbers are from the paper.

`examples/dms_denoiser.py`, `examples/slpam_vs_palm.py`, the notebook and the GUI use
the **original** solver library, `tools_dms.py`, which is not in this repository. To use
them, put it in `python_dms/lib/` or set `DMS_LIB` to its folder:

```bash
python examples/dms_denoiser.py --z notebooks/10081_noisy.jpg --algo SLPAM --norm AT --b 4 --l 1e-2 --eps 0.02
```

Options of `dms_denoiser.py`: `--z` noisy image (image file or `.mat` with `z` or `fNoisy`),
`--x` clean image (to report PSNR), `--b` β, `--l` λ, `--algo`, `--norm`, `--eps`,
`--eps_AT_min`, `--it`, `--color grayscale|color`, `--edges similar|distinct`,
`--save PATH`, `--no-show`.

The GUI uses PyQt5, which is GPL-3.0 (or commercial). If you distribute the GUI, its GPL
terms apply, even though this repository is MIT-licensed.
</details>

---

## Rebuild the video and GIFs

The animations are made with [Manim](https://www.manim.community/). Install it, plus
LaTeX and the CMU Serif font (see [`requirements-viz.txt`](requirements-viz.txt)). Then:

```bash
pip install -r requirements-viz.txt
bash visualizations/make_presentation.sh -qh     # -ql for a quick low-quality draft
```

This renders every scene, joins them into `docs/presentation.mp4` and rewrites
`docs/gifs/`. Scenes already rendered are reused; set `FORCE=1` to render them again.

---

## Citation

```bibtex
@article{le2022proximal,
  title   = {Proximal Based Strategies for Solving Discrete {Mumford-Shah} With
             {Ambrosio-Tortorelli} Penalization on Edges},
  author  = {Le, Hoang Trieu Vy and Foare, Marion and Pustelnik, Nelly},
  journal = {IEEE Signal Processing Letters},
  volume  = {29},
  pages   = {952--956},
  year    = {2022},
  doi     = {10.1109/LSP.2022.3155307}
}
```

MIT License, see [LICENSE](LICENSE).
