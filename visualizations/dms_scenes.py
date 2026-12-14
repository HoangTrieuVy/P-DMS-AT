"""Manim animations of discrete Mumford-Shah denoising (3Blue1Brown style).

Render one scene (720p) from the repository root:

    manim -qm visualizations/dms_scenes.py ModelIntro

Scenes: ModelIntro, EdgeGrid, Iterations, SchemeComparison, EpsDescent.
"""
import sys
from pathlib import Path

import numpy as np
from manim import (BLACK, BLUE, BLUE_C, BLUE_E, DOWN, GREY_B, GREY_D, LEFT, RIGHT, TEAL, UP,
                   WHITE, YELLOW, Axes, Brace, Create, DecimalNumber, FadeIn, FadeOut,
                   ImageMobject, Line, MathTex, ReplacementTransform, Scene, Square, Text,
                   Transform, ValueTracker, VGroup, Write, always_redraw, config)
from manim.constants import RESAMPLING_ALGORITHMS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdms import dms, grad, jaccard, psnr, true_edges  # noqa: E402
from pdms.data import add_noise, synthetic_image  # noqa: E402

config.background_color = BLACK
FONT = "CMU Serif"  # Computer Modern, the font of 3Blue1Brown's videos
DATA_COLOR, SMOOTH_COLOR, EDGE_COLOR = BLUE_C, TEAL, YELLOW
YELLOW_RGB = np.array([255, 255, 0])


def title(text):
    return Text(text, font=FONT, font_size=40).to_edge(UP)


def caption(text, size=28):
    return Text(text, font=FONT, font_size=size, color=GREY_B)


def image_mob(array, height=3.2):
    """Grayscale array in [0, 1] to a pixel-exact ImageMobject."""
    img = ImageMobject((np.clip(array, 0, 1) * 255).astype(np.uint8))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return img.set_height(height)


def edges_overlay(e, height=3.2):
    """Edges (H, W, 2) as a transparent yellow layer."""
    strength = np.clip(np.maximum(e[:, :, 0], e[:, :, 1]), 0, 1)
    rgba = np.zeros(strength.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = YELLOW_RGB
    rgba[..., 3] = (255 * strength).astype(np.uint8)
    img = ImageMobject(rgba)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return img.set_height(height)


def reference_energy(z, norm, n_iter=1500, **kw):
    """Objective value after a long SL-PAM run, used as F* in the plots."""
    return min(dms(z, algo="SLPAM", norm=norm, max_iter=n_iter, tol=0, **kw).energies)


def log_gap_axes(n_iter, lowest, x_length, y_length, top=3):
    """Axes for F_k - F* on a log scale, with the x-axis at the bottom.

    log10 values are shifted by -lowest so that they are all >= 0, and the y labels
    read 10^k. Returns the axes and a function mapping gaps to plotted values.
    """
    axes = Axes(x_range=[0, n_iter, n_iter // 4], y_range=[0, top - lowest, 1],
                x_length=x_length, y_length=y_length, tips=False,
                axis_config={"color": GREY_B, "font_size": 20},
                x_axis_config={"include_numbers": True})
    axes.y_axis.add_labels({v: MathTex(f"10^{{{v + lowest}}}", font_size=24)
                            for v in range(0, top - lowest + 1)})

    def to_plot(gap):
        return np.clip(np.log10(np.maximum(gap, 10.0 ** lowest)) - lowest, 0, top - lowest)

    return axes, to_plot


class ModelIntro(Scene):
    """The functional, term by term, and the two edge penalties."""

    def construct(self):
        heading = title("Discrete Mumford–Shah")
        self.play(Write(heading))

        energy = MathTex(r"\min_{u,\,e}\;", r"\tfrac12\|u-z\|_2^2", "+",
                         r"\beta\,\|(1-e)\odot D_0u\|_2^2", "+", r"\lambda\, R(e)",
                         font_size=48)
        energy[1].set_color(DATA_COLOR)
        energy[3].set_color(SMOOTH_COLOR)
        energy[5].set_color(EDGE_COLOR)
        self.play(Write(energy), run_time=2.5)
        self.wait(0.5)

        labels = [(1, "stay close to the data", DATA_COLOR),
                  (3, "smooth, except across edges", SMOOTH_COLOR),
                  (5, "short contours", EDGE_COLOR)]
        braces = VGroup()
        for k, (idx, text, color) in enumerate(labels):
            brace = Brace(energy[idx], DOWN if k != 1 else UP, color=color)
            label = Text(text, font=FONT, font_size=24, color=color)
            label.next_to(brace, DOWN if k != 1 else UP, buff=0.15)
            braces.add(VGroup(brace, label))
            self.play(FadeIn(brace), Write(label), run_time=1.0)
        self.wait(1.5)

        self.play(FadeOut(braces), energy.animate.shift(1.6 * UP))
        legend = VGroup(
            MathTex(r"u", r"\;:\;\text{restored image}", font_size=36),
            MathTex(r"e", r"\in[0,1]\;:\;\text{edges, between pixels}", font_size=36),
            MathTex(r"D_0", r"\;:\;\text{finite differences}", font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT).next_to(energy, DOWN, buff=0.6)
        legend[1][0].set_color(EDGE_COLOR)
        self.play(FadeIn(legend, shift=0.2 * UP))
        self.wait(1.5)

        l1 = MathTex(r"R(e)=\|e\|_1", font_size=40, color=EDGE_COLOR)
        at = MathTex(r"R_{AT}(e)=\frac{1}{4\varepsilon}\|e\|_2^2+\varepsilon\|D_1e\|_2^2",
                     font_size=40, color=EDGE_COLOR)
        l1_name, at_name = caption("ℓ1 penalty", 26), caption("Ambrosio–Tortorelli", 26)
        pair = VGroup(VGroup(l1_name, l1).arrange(DOWN), VGroup(at_name, at).arrange(DOWN))
        pair.arrange(RIGHT, buff=1.4).to_edge(DOWN, buff=0.7)
        self.play(FadeOut(legend), FadeIn(pair, shift=0.3 * UP))
        self.wait(1)
        thin = caption("thin, connected contours as ε → 0", 24).next_to(pair[1], UP, buff=0.3)
        self.play(Write(thin))
        self.wait(2)


class EdgeGrid(Scene):
    """Edges live on the grid between pixels, where the image jumps."""

    def construct(self):
        self.play(Write(title("Where do edges live?")))
        n, cell = 6, 0.8
        img = np.full((n, n), 0.25)
        img[1:4, 2:5] = 0.85
        img[4:, :2] = 0.55
        pixels = VGroup()
        for i in range(n):
            for j in range(n):
                sq = Square(side_length=cell, stroke_width=1, stroke_color=GREY_D)
                sq.set_fill(WHITE, opacity=img[i, j]).move_to(
                    np.array([(j - (n - 1) / 2) * cell, ((n - 1) / 2 - i) * cell, 0]))
                pixels.add(sq)
        pixels.shift(0.3 * DOWN + 3.0 * LEFT)
        self.play(FadeIn(pixels, lag_ratio=0.02), run_time=1.5)
        note = caption("pixels  u", 28).next_to(pixels, RIGHT, buff=0.6).shift(UP)
        self.play(Write(note))

        def centre(i, j):
            return pixels[i * n + j].get_center()

        jumps = np.abs(grad(img[:, :, None])[:, :, 0, :])
        edges, segments = VGroup(), VGroup()
        for i in range(n):
            for j in range(n):
                for k, (di, dj) in enumerate([(0, 1), (1, 0)]):
                    if i + di >= n or j + dj >= n:
                        continue
                    mid = (centre(i, j) + centre(i + di, j + dj)) / 2
                    half = (np.array([0, cell / 2, 0]) if k == 0 else
                            np.array([cell / 2, 0, 0]))
                    seg = Line(mid - half, mid + half, stroke_width=2, color=BLUE_E)
                    segments.add(seg)
                    if jumps[i, j, k] > 0:
                        edges.add(Line(mid - half, mid + half, stroke_width=7,
                                       color=EDGE_COLOR))
        self.play(Create(segments, lag_ratio=0.01), run_time=1.5)
        note2 = caption("one edge variable  e  per pair\nof neighbouring pixels", 26)
        note2.next_to(note, DOWN, buff=0.5, aligned_edge=LEFT)
        self.play(Write(note2))
        self.wait(0.5)
        self.play(Create(edges, lag_ratio=0.05), run_time=2)
        note3 = MathTex(r"e = 1", r"\text{ where } D_0u \text{ jumps}", font_size=34)
        note3[0].set_color(EDGE_COLOR)
        note3.next_to(note2, DOWN, buff=0.5, aligned_edge=LEFT)
        self.play(Write(note3))
        note4 = MathTex(r"(1-e)\odot D_0u = 0", r"\Rightarrow\text{ no smoothing there}",
                        font_size=34).next_to(note3, DOWN, buff=0.35, aligned_edge=LEFT)
        note4[0].set_color(SMOOTH_COLOR)
        self.play(Write(note4))
        self.wait(2)


class Iterations(Scene):
    """SL-PAM at work: the image is smoothed while contours appear."""

    def construct(self):
        x = synthetic_image(64)
        z = add_noise(x, 0.12, seed=3)
        res = dms(z, beta=4, lamb=0.01, algo="SLPAM", norm="AT", eps=0.3, max_iter=120,
                  tol=0, record_every=4)
        self.play(Write(title("SL-PAM, Ambrosio–Tortorelli")))

        noisy = image_mob(z).to_edge(LEFT, buff=0.8).shift(0.4 * DOWN)
        noisy_label = caption(f"noisy  z   {psnr(z, x):.1f} dB", 24).next_to(noisy, DOWN)
        self.play(FadeIn(noisy), Write(noisy_label))

        current = image_mob(res.history_x[0]).next_to(noisy, RIGHT, buff=0.5)
        overlay = edges_overlay(res.history_e[0]).move_to(current)
        k = ValueTracker(0)
        label = VGroup(caption("iteration", 24),
                       DecimalNumber(0, num_decimal_places=0, font_size=30))
        label.arrange(RIGHT).next_to(current, DOWN)
        label[1].add_updater(lambda m: m.set_value(k.get_value()))
        self.play(FadeIn(current), FadeIn(overlay), FadeIn(label))

        energies = np.array(res.energies)
        f_star = min(reference_energy(z, "AT", beta=4, lamb=0.01, eps=0.3), energies.min())
        axes, to_plot = log_gap_axes(len(energies), -2, x_length=4.2, y_length=3.0)
        gap = to_plot(energies - f_star)
        axes.next_to(current, RIGHT, buff=0.9).align_to(current, UP)
        y_label = MathTex(r"F_k-F^\star", font_size=28).next_to(axes, UP, buff=0.1)
        self.play(Create(axes), Write(y_label))

        def curve():
            n = max(2, int(k.get_value()))
            return axes.plot_line_graph(np.arange(n), gap[:n], add_vertex_dots=False,
                                        line_color=BLUE, stroke_width=3)

        graph = always_redraw(curve)
        self.add(graph)
        step = len(res.energies) // len(res.history_x)
        for idx in range(1, len(res.history_x)):
            new_img = image_mob(res.history_x[idx]).move_to(current)
            new_overlay = edges_overlay(res.history_e[idx]).move_to(current)
            self.play(k.animate.set_value((idx + 1) * step),
                      Transform(current, new_img), Transform(overlay, new_overlay),
                      run_time=0.25 if idx > 3 else 0.6, rate_func=lambda t: t)
        graph.clear_updaters()
        label[1].clear_updaters()
        final = caption(f"restored  {psnr(res.x, x):.1f} dB,  contours in yellow", 24)
        final.next_to(label, DOWN, buff=0.25)
        self.play(Write(final))
        self.wait(2)


class SchemeComparison(Scene):
    """PALM vs SL-PAM, l1 vs AT: objective decrease and final scores."""

    def construct(self):
        self.play(Write(title("PALM vs SL-PAM")))
        x = synthetic_image(96)
        z = add_noise(x, 0.1)
        schemes = [("PALM", "l1", BLUE_C), ("SLPAM", "l1", TEAL),
                   ("PALM", "AT", GREY_B), ("SLPAM", "AT", YELLOW)]
        runs = [(a, n, c, dms(z, 4, 0.01, algo=a, norm=n, eps=0.3, max_iter=200, tol=0))
                for a, n, c in schemes]
        best = {n: min([reference_energy(z, n, beta=4, lamb=0.01, eps=0.3)]
                       + [min(r.energies) for a, nn, c, r in runs if nn == n])
                for n in ("l1", "AT")}

        axes, to_plot = log_gap_axes(200, -2, x_length=6.5, y_length=4.2)
        axes.to_edge(LEFT, buff=1.1).shift(0.4 * DOWN)
        xl = caption("iteration", 22).next_to(axes.x_axis, DOWN, buff=0.45)
        yl = MathTex(r"F_k-F^\star", font_size=30).next_to(axes, UP, buff=0.15)
        self.play(Create(axes), Write(xl), Write(yl))

        rows = VGroup()
        for algo, norm, color, res in runs:
            gap = to_plot(np.array(res.energies) - best[norm])
            graph = axes.plot_line_graph(np.arange(len(gap)), gap, add_vertex_dots=False,
                                         line_color=color, stroke_width=3)
            name = Text(f"{algo}-{norm}", font=FONT, font_size=24, color=color)
            score = Text(f"{psnr(res.x, x):.2f} dB   J = {jaccard(res.e, true_edges(x)):.2f}",
                         font=FONT, font_size=24)
            rows.add(VGroup(name, score).arrange(RIGHT, buff=0.4))
            self.play(Create(graph), run_time=1.5)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(axes, RIGHT, buff=0.6)
        self.play(FadeIn(rows, lag_ratio=0.3), run_time=2)
        note = caption("F* : lowest value found for each penalty\n(1500 SL-PAM iterations)", 20)
        note.next_to(rows, DOWN, buff=0.5, aligned_edge=LEFT)
        self.play(FadeIn(note))
        self.wait(2.5)


class EpsDescent(Scene):
    """As eps shrinks, the AT edge profile sharpens and contours get thin."""

    def construct(self):
        self.play(Write(title("Ambrosio–Tortorelli: letting ε decrease")))
        eps = ValueTracker(2.0)
        axes = Axes(x_range=[-6, 6, 2], y_range=[0, 1.1, 0.5], x_length=5.5, y_length=3,
                    tips=False, axis_config={"color": GREY_B, "include_numbers": True,
                                             "font_size": 20})
        axes.to_edge(LEFT, buff=0.7).shift(0.3 * DOWN)
        profile = always_redraw(lambda: axes.plot(
            lambda t: np.exp(-abs(t) / (2 * eps.get_value())), x_range=[-6, 6, 0.02],
            color=EDGE_COLOR, stroke_width=4))
        formula = MathTex(r"e(t)=e^{-|t|/2\varepsilon}", font_size=32, color=EDGE_COLOR)
        formula.next_to(axes, UP, buff=0.2).shift(0.8 * LEFT)
        eps_label = VGroup(MathTex(r"\varepsilon =", font_size=34),
                           DecimalNumber(2.0, num_decimal_places=2, font_size=34))
        eps_label.arrange(RIGHT).next_to(formula, RIGHT, buff=0.8)
        eps_label[1].add_updater(lambda m: m.set_value(eps.get_value()))
        dist = caption("distance to the contour (pixels)", 20).next_to(axes.x_axis, DOWN,
                                                                         buff=0.35)
        self.play(Create(axes), Write(formula), FadeIn(dist))
        self.add(profile, eps_label)

        x = synthetic_image(64)
        z = add_noise(x, 0.1)
        res = dms(z, beta=4, lamb=0.01, algo="SLPAM-eps-descent", norm="AT", eps=2.0,
                  eps_min=0.1, max_iter=40)
        panel = edges_overlay(res.stage_e[0], height=3.4).to_edge(RIGHT, buff=0.8)
        panel.shift(0.3 * DOWN)
        frame = Square(side_length=3.4, color=GREY_D).move_to(panel)
        score = caption(f"{psnr(res.stage_x[0], x):.2f} dB", 26).next_to(frame, DOWN)
        self.play(FadeIn(panel), Create(frame), Write(score))
        for s in range(1, len(res.eps_values)):
            new_panel = edges_overlay(res.stage_e[s], height=3.4).move_to(panel)
            new_score = caption(f"{psnr(res.stage_x[s], x):.2f} dB", 26).move_to(score)
            self.play(eps.animate.set_value(res.eps_values[s]), Transform(panel, new_panel),
                      ReplacementTransform(score, new_score), run_time=0.9)
            score = new_score
        eps_label[1].clear_updaters()
        done = caption("ε-descent: warm-start each stage from the last", 24)
        done.to_edge(DOWN, buff=0.3)
        self.play(Write(done))
        self.wait(2)
