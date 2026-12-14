# Joint image restoration and contour detection using Discrete Mumford-Shah with Ambrosio-Tortorelli penalization
> **Hoang Trieu Vy Le, [Nelly Pustelnik](https://perso.ens-lyon.fr/nelly.pustelnik/), [Marion Foare](https://perso.ens-lyon.fr/marion.foare/),**
*Proximal based strategies for solving Discrete Mumford-Shah with Ambrosio-Tortorelli penalization on edges,* IEEE Signal Processing Letters, vol. 29, pp. 952- 956, 2022. [Download](https://ieeexplore.ieee.org/abstract/document/9723590)

## <div align="center">Quick start Examples </div>

<details open>
<summary>Install</summary>

Clone the repository and install [requirements.txt](requirements.txt) in a
[**Python>=3.8**](https://www.python.org/) environment:

```bash
git clone https://github.com/HoangTrieuVy/P-DMS-AT
cd P-DMS-AT
pip install -r requirements.txt
```

> **Note:** the solver library (`tools_dms.py`, which defines `DMS`, `PSNR` and `draw_contour`)
> is not included in this repository. Place it in `python_dms/lib/`, or set the `DMS_LIB`
> environment variable to the folder that contains it. Without it the scripts stop with an error.

</details>

<details open>
<summary>Denoisers</summary>
Denoising with discrete Mumford-Shah functional:

$$\min_{x,e} \frac{1}{2} \Vert A x - z \Vert_2^2 + \beta \Vert (1-e)\odot Dx \Vert_2^2 + \lambda h(e)$$
 
 Remarks:
 * Input degraded images can be in a standard image format (.png, .jpeg, ...) or a .mat file, where the noisy image is stored as `z` (or `fNoisy`), and optionally the clean image as `x` (or `f`) and the operator as `A_python`.
 * As an option, the original image can be given with `--x`; the PSNR of the noisy and denoised images is then reported. (Automatic search of $\lambda$ and $\beta$ is not part of this script.)
 * The penalization over the edges variable can be either the $\ell_1$-norm or Ambrosio-Tortorelli penalization.
 * The default method is SL-PAM with $h = \Vert \cdot \Vert_1$.
 * The default parameter for Ambrosio-Tortorelli is  eps = 0.02.
 * SLPAM with Ambrosio-Tortorelli penalization is numerically costly.

```bash
optional arguments:
  -h, --help   show this help message and exit
  --z Z        noisy image path
  --x X        original image path
  --b B        beta
  --l L        lambda
  --algo ALGO  PALM, SLPAM,PALM-eps-descent,SLPAM-eps-descent
  --norm NORM  l1, AT
  --eps EPS    epsilon in the Ambrosio-Tortorelli penalization
  --eps_AT_min EPS    minimum epsilon when using AT eps decreasing to 0 
  --it IT      number of iteration
  --color      'grayscale' or 'color'
  --edges      'similar' or 'distinct' edges for 3 channels color images
  --save PATH  save the result figure
  --no-show    do not open a figure window
 ```
 
```bash
python examples/dms_denoiser.py --z notebooks/10081_noisy.jpg --algo SLPAM --b 4 --l 1e-2

python examples/dms_denoiser.py --z notebooks/10081_noisy.jpg --algo SLPAM --norm AT --b 4 --l 1e-2 --eps 0.02 --eps_AT_min 0.002

python examples/dms_denoiser.py --z notebooks/10081_noisy.jpg --algo SLPAM-eps-descent --norm AT --b 4 --l 3e-3 --eps 0.02 --eps_AT_min 0.002

 ```

</details>

## Reference solver and more examples

`pdms/` is a short NumPy implementation of the paper's model, written for this repository.
It is not the authors' original `tools_dms` library. It follows the paper's discretisation:
- the image is a cell complex, with pixels on vertices and `e` on the edges between them;
- `D0 = [H; V]` maps vertices to edges, and `D1 = [V, -H]` (a discrete curl) maps edges to faces;
- the Ambrosio–Tortorelli penalty is `R_AT(e) = ||e||²/(4ε) + ε||D1 e||²`;
- boundaries are periodic, so the PALM-AT edge update (Proposition 1) is solved exactly
  in the Fourier domain, while SL-PAM-AT (Proposition 2) uses conjugate gradient;
- ε-descent and the multiresolution Golden-grid search (Algorithm 3) are included.

It handles denoising only (`A` = identity). The SL-PAM proximal weight defaults to
`d = 1`; the paper uses `1e-4`, which can stall on noisy starts.

```python
from pdms import dms, psnr
res = dms(z, beta=4, lamb=0.01, algo="SLPAM", norm="AT", eps=0.3)
res.x, res.e, res.energies
```

| Example | Shows |
|---|---|
| `examples/compare_schemes.py` | PALM vs SL-PAM, ℓ1 vs AT, on a synthetic image: PSNR, edge Jaccard, objective decrease |
| `examples/eps_descent.py` | AT contours sharpening as ε decreases |
| `examples/parameter_grid.py` | Plain grid vs multiresolution Golden-grid search of (β, λ) |
| `examples/color_denoising.py` | Colour image with one shared edge map |

Each takes `--save FILE` and `--no-show`. Saved outputs are in `docs/figures/`.
Tests: `python -m pytest tests`.

![schemes](docs/figures/compare_schemes.png)

## Animations

`visualizations/dms_scenes.py` holds [Manim](https://www.manim.community/) scenes in the
3Blue1Brown style (black background, Computer Modern / CMU Serif): the functional term
by term, where edge variables live, SL-PAM iterations, PALM vs SL-PAM, and ε-descent.

| Video | Content |
|---|---|
| [`docs/videos/full_presentation.mp4`](docs/videos/full_presentation.mp4) (5 min 30 s) | Everything in one talk: title, introduction, state of the art (two-step ROF/T-ROF, Mumford–Shah and its approximations), contributions, the discrete AT model, algorithms, experiments, conclusion |
| [`docs/videos/dms_explainer.mp4`](docs/videos/dms_explainer.mp4) (1 min 20 s) | Overview: the model, edges between pixels, SL-PAM at work, PALM vs SL-PAM |
| [`docs/videos/at_discretization.mp4`](docs/videos/at_discretization.mp4) (2 min 52 s) | The paper's discrete AT in detail: the cell complex, `D0` and its incidence matrix, `D1` as a curl with `D1 D0 = 0`, what each AT term rewards, Propositions 1–2 and the Fourier inversion, Algorithms 1–2, ε = 2 ↘ 0.02, Golden-grid search, Table 2 |

<p align="center">
  <img src="docs/gifs/ATCurlD1.gif" width="49%"> <img src="docs/gifs/ATPenalty.gif" width="49%">
  <img src="docs/gifs/Iterations.gif" width="49%"> <img src="docs/gifs/ATEpsDescent.gif" width="49%">
  <img src="docs/gifs/ATCellComplex.gif" width="49%"> <img src="docs/gifs/ATGoldenGrid.gif" width="49%">
</p>

To rebuild the full video and the GIFs (scenes already rendered are reused; set `FORCE=1` to re-render):

```bash
bash visualizations/make_presentation.sh -qh
```

Or render single scenes:

```bash
pip install -r requirements-viz.txt
manim -qh visualizations/dms_scenes.py ModelIntro EdgeGrid Iterations SchemeComparison EpsDescent
manim -qh visualizations/at_discretization.py ATCellComplex ATIncidenceD0 ATCurlD1 ATPenalty \
    ATProximal ATAlgorithms ATEpsDescent ATGoldenGrid ATResults
```

## GUI

`python denoiser_IDE.py` opens a small PyQt5 window to denoise an image with a median filter or DMS.
PyQt5 is licensed GPL-3.0 (or commercial): if you distribute the GUI, its GPL terms apply to it,
even though this repository's code is MIT-licensed.
