"""Introduction, state of the art, contributions and conclusion scenes for the full video.

The full presentation interleaves these with the scenes of ``dms_scenes.py`` and
``at_discretization.py``; ``make_presentation.sh`` renders and joins everything.

    manim -qh visualizations/presentation.py TitleCard
"""
import sys
from pathlib import Path

import numpy as np
from manim import (BLUE_C, DOWN, GREY_B, GREY_D, LEFT, RED_C, RIGHT, TEAL, UP, WHITE, YELLOW,
                   Arrow, FadeIn, FadeOut, Group, Line, MathTex, Rectangle, Scene,
                   Text, VGroup, Write, Create, config)
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from dms_scenes import FONT, caption, edges_overlay, image_mob, title  # noqa: E402

from pdms import dms, jaccard, true_edges  # noqa: E402
from pdms.data import add_noise, synthetic_image  # noqa: E402

config.background_color = "#000000"


def rof_denoise(z, mu, n_iter=300):
    """ROF / TV denoising by Chambolle-Pock: min 1/2||u-z||^2 + mu ||D0 u||_{1,2}."""
    from pdms.solver import grad, grad_adjoint
    z3 = z[:, :, None]
    u, ubar = z3.copy(), z3.copy()
    p = np.zeros(z3.shape + (2,))
    tau = sigma = 1 / np.sqrt(8)
    for _ in range(n_iter):
        p = p + sigma * grad(ubar)
        norm = np.maximum(1, np.sqrt(np.sum(p ** 2, axis=-1, keepdims=True)) / mu)
        p = p / norm
        u_old = u
        u = (u - tau * grad_adjoint(p) + tau * z3) / (1 + tau)
        ubar = 2 * u - u_old
    return u[:, :, 0]


def thresholded_edges(u, threshold):
    """Contours deduced afterwards from a restored image: threshold |D0 u|."""
    from pdms.solver import grad
    return (np.abs(grad(u[:, :, None])[:, :, 0, :]) > threshold).astype(float)


def section_card(class_name, number, name, subtitle=""):
    class _Card(Scene):
        def construct(self):
            num = Text(number, font=FONT, font_size=34, color=GREY_B)
            head = Text(name, font=FONT, font_size=60)
            group = VGroup(num, head)
            if subtitle:
                group.add(Text(subtitle, font=FONT, font_size=28, color=GREY_B))
            group.arrange(DOWN, buff=0.35)
            line = Line(LEFT * 3, RIGHT * 3, color=YELLOW, stroke_width=2).next_to(head, DOWN,
                                                                                   buff=0.2)
            if subtitle:
                group[2].next_to(line, DOWN, buff=0.3)
            self.play(FadeIn(num), Write(head), run_time=1.2)
            self.play(Create(line), *([FadeIn(group[2])] if subtitle else []))
            self.wait(1.2)
            self.play(FadeOut(VGroup(group, line)))
    _Card.__name__ = _Card.__qualname__ = class_name
    return _Card


SectionIntro = section_card("SectionIntro", "Part 1", "Introduction", "joint restoration and contour detection")
SectionSota = section_card("SectionSota", "Part 2", "State of the art")
SectionModel = section_card("SectionModel", "Part 3", "Discrete Mumford–Shah with AT on edges",
                            "discretisation with discrete exterior calculus")
SectionAlgo = section_card("SectionAlgo", "Part 4", "Proximal algorithms", "PALM-AT and SL-PAM-AT")
SectionExp = section_card("SectionExp", "Part 5", "Experiments")


class TitleCard(Scene):
    def construct(self):
        t1 = Text("Proximal based strategies for solving", font=FONT, font_size=44)
        t2 = Text("Discrete Mumford–Shah", font=FONT, font_size=56, color=YELLOW)
        t3 = Text("with Ambrosio–Tortorelli penalization on edges", font=FONT, font_size=44)
        heading = VGroup(t1, t2, t3).arrange(DOWN, buff=0.3).shift(0.8 * UP)
        authors = Text("Hoang T. V. Le,  Marion Foare,  Nelly Pustelnik", font=FONT,
                       font_size=30, color=GREY_B)
        venue = Text("IEEE Signal Processing Letters, vol. 29, 2022", font=FONT, font_size=26,
                     color=GREY_B)
        info = VGroup(authors, venue).arrange(DOWN, buff=0.2).next_to(heading, DOWN, buff=0.8)
        self.play(Write(heading), run_time=2.5)
        self.play(FadeIn(info, shift=0.2 * UP))
        self.wait(2)
        self.play(FadeOut(VGroup(heading, info)))


class IntroProblem(Scene):
    """Degradation model z = Au + n, and the goal: estimate u and its contours jointly."""

    def construct(self):
        self.play(Write(title("Image restoration")))
        u = synthetic_image(96)
        au = gaussian_filter(u, 1.1, mode="wrap")
        z = add_noise(au, 0.05, seed=1)
        h = 2.6
        im_u = image_mob(u, h)
        im_au = image_mob(au, h)
        im_z = image_mob(z, h)
        row = Group(im_u, im_au, im_z).arrange(RIGHT, buff=1.2).shift(0.4 * UP)
        labels = VGroup(MathTex("u", font_size=36), MathTex("Au", font_size=36),
                        MathTex("z=Au+n", font_size=36))
        for lab, im in zip(labels, row):
            lab.next_to(im, DOWN)
        arrows = VGroup(Arrow(im_u.get_right(), im_au.get_left(), buff=0.1, color=GREY_B),
                        Arrow(im_au.get_right(), im_z.get_left(), buff=0.1, color=GREY_B))
        blur = caption("blur A", 20).next_to(arrows[0], UP, buff=0.1)
        noise = caption("noise n", 20).next_to(arrows[1], UP, buff=0.1)
        self.play(FadeIn(im_u), Write(labels[0]))
        self.play(Create(arrows[0]), FadeIn(blur), FadeIn(im_au), Write(labels[1]))
        self.play(Create(arrows[1]), FadeIn(noise), FadeIn(im_z), Write(labels[2]))
        model = MathTex(r"z=Au+n,\qquad n\sim\mathcal N(0,\sigma^2 I)", font_size=36)
        model.to_edge(DOWN, buff=1.2)
        self.play(Write(model))
        self.wait(1)
        goal = VGroup(caption("Goal: estimate jointly", 26),
                      MathTex(r"\hat u", font_size=40, color=BLUE_C),
                      caption("and its contours", 26),
                      MathTex(r"\hat e", font_size=40, color=YELLOW)).arrange(RIGHT, buff=0.25)
        goal.next_to(model, DOWN, buff=0.35)
        self.play(FadeIn(goal, shift=0.2 * UP))
        self.wait(1)
        uses = caption("restoration is rarely the end of the chain: medical imaging,\n"
                       "physics experiments … need the contours too", 22)
        uses.to_edge(DOWN, buff=0.15)
        self.play(FadeOut(goal), FadeIn(uses))
        self.wait(2.5)


class SotaTwoStep(Scene):
    """Two-step approaches: restore with a convex prior, then extract the contours."""

    def construct(self):
        self.play(Write(title("Two-step approaches")))
        eq = MathTex(r"\hat u\in\arg\min_u\ \tfrac12\|Au-z\|_2^2+\mu\,P(u)", r"\;\longrightarrow\;",
                     r"\hat e\ \text{from}\ \hat u", font_size=38).shift(2.2 * UP)
        self.play(Write(eq))
        items = VGroup(
            MathTex(r"P(u)=\|D_0u\|_{1,2}", r"\quad\text{ROF / TV (Rudin–Osher–Fatemi)}",
                    font_size=28),
            MathTex(r"\text{TGV, hybrid TV + smooth penalties}", font_size=28),
            MathTex(r"\text{T-ROF: threshold the ROF solution (Cai, Steidl et al.)}",
                    font_size=28),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(eq, DOWN, buff=0.4)
        self.play(FadeIn(items, lag_ratio=0.3), run_time=2)
        good = caption("convex: fast proximal algorithms with guarantees", 22).set_color(TEAL)
        bad = caption("but contours are a by-product of the restoration", 22).set_color(RED_C)
        VGroup(good, bad).arrange(DOWN, buff=0.15).next_to(items, DOWN, buff=0.35)
        self.play(FadeIn(good), FadeIn(bad))
        self.wait(1)

        # small live comparison on a noisy synthetic image
        x = synthetic_image(64)
        z = add_noise(x, 0.1, seed=7)
        ref = true_edges(x)
        u_rof = rof_denoise(z, 0.12)
        e_rof = thresholded_edges(u_rof, 0.1)
        res = dms(z, beta=4, lamb=0.01, algo="PALM", norm="AT", eps=0.2, max_iter=200)
        h = 2.6
        panels = Group(
            Group(image_mob(z, h), caption("noisy", 20)),
            Group(image_mob(u_rof, h), edges_overlay(e_rof, h),
                  caption(f"ROF + threshold (tuned)   J = {jaccard(e_rof, ref):.2f}", 20)),
            Group(image_mob(res.x, h), edges_overlay(res.e, h),
                  caption(f"joint D-MS (PALM-AT)   J = {jaccard(res.e, ref):.2f}", 20)),
        )
        for p in panels:
            if len(p) == 3:
                p[1].move_to(p[0])
            p[-1].next_to(p[0], DOWN, buff=0.12)
        panels.arrange(RIGHT, buff=0.6).to_edge(DOWN, buff=0.6)
        self.play(FadeOut(VGroup(good, bad, items)), eq.animate.scale(0.8).shift(0.3 * UP))
        self.play(FadeIn(panels, lag_ratio=0.3), run_time=2)
        self.wait(3)


class SotaMumfordShah(Scene):
    """Joint models: Mumford-Shah and its approximations."""

    def construct(self):
        self.play(Write(title("Joint models: Mumford–Shah")))
        ms = MathTex(r"\min_{u,K}\ \tfrac12\int_\Omega(Au-z)^2", r"+\beta\int_{\Omega\setminus K}"
                     r"|\nabla u|^2", r"+\lambda\,\mathcal H^1(K)", font_size=38).shift(2.0 * UP)
        ms[1].set_color(TEAL)
        ms[2].set_color(YELLOW)
        self.play(Write(ms))
        sub = caption("Mumford–Shah (1989): a piecewise smooth image u and its contour set K", 22)
        sub.next_to(ms, DOWN, buff=0.2)
        self.play(FadeIn(sub))
        rows = [
            ("Geman–Geman, Blake–Zisserman, Potts", "discrete, non-convex; dynamic programming "
             "(Storath, Weinmann): fast in 1D, weaker guarantees in 2D"),
            ("Ambrosio–Tortorelli (1990)", "smooth edge field, Γ-converges to MS as ε → 0"),
            ("Foare, Lachaud, Talbot (2016)", "AT with discrete calculus: alternating linear "
             "systems, decreasing ε, huge computational time"),
            ("Foare, Pustelnik, Condat (2019)", "D-MS with ℓ1 / BerHu edge penalty and SL-PAM, "
             "convergent, separable"),
        ]
        table = VGroup()
        for name, desc in rows:
            n = Text(name, font=FONT, font_size=22, color=BLUE_C)
            d = Text(desc, font=FONT, font_size=19, color=GREY_B)
            table.add(VGroup(n, d).arrange(DOWN, aligned_edge=LEFT, buff=0.08))
        table.arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(sub, DOWN, buff=0.45)
        table.to_edge(LEFT, buff=0.8)
        for row in table:
            self.play(FadeIn(row, shift=0.15 * RIGHT), run_time=0.9)
            self.wait(0.6)
        self.wait(2)


class Contributions(Scene):
    def construct(self):
        self.play(Write(title("This work")))
        dms_eq = MathTex(r"\min_{u,\,e}\ \tfrac12\|Au-z\|_2^2+\beta\|(1-e)\odot D_0u\|_2^2+"
                         r"\lambda\,R_{AT}(e)", font_size=38).shift(2.0 * UP)
        self.play(Write(dms_eq))
        items = [
            "1.  AT penalization on the edges, discretised with discrete exterior calculus",
            "2.  Two proximal alternating schemes with convergence guarantees:\n"
            "     PALM-AT and SL-PAM-AT",
            "3.  Closed-form proximity operators for the edge update",
            "4.  A multiresolution Golden-grid search for (β, λ), and a thorough\n"
            "     comparison with ℓ1-based D-MS and T-ROF",
        ]
        group = VGroup(*[Text(t, font=FONT, font_size=24) for t in items])
        group.arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(dms_eq, DOWN, buff=0.6)
        for g in group:
            self.play(FadeIn(g, shift=0.15 * RIGHT), run_time=0.8)
            self.wait(0.5)
        self.wait(2)


class Conclusion(Scene):
    def construct(self):
        self.play(Write(title("Conclusion")))
        points = [
            ("Discrete AT on edges", "contours live between pixels; D1 is a discrete curl"),
            ("PALM-AT", "closed-form Fourier edge update: fast"),
            ("SL-PAM-AT", "slightly better, but a costly linear system per iteration"),
            ("ε = 2 ↘ 0.02", "best contours and best restoration in the experiments"),
            ("Golden-grid search", "better (β, λ) than a plain grid at similar cost"),
        ]
        rows = VGroup()
        for head, text in points:
            rows.add(VGroup(Text(head, font=FONT, font_size=26, color=YELLOW),
                            Text(text, font=FONT, font_size=22, color=GREY_B))
                     .arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.35).shift(0.3 * UP)
        for r in rows:
            self.play(FadeIn(r, shift=0.15 * RIGHT), run_time=0.7)
        code = caption("Code, examples and these animations: github.com/HoangTrieuVy/P-DMS-AT", 22)
        code.to_edge(DOWN, buff=0.5)
        frame = Rectangle(width=code.width + 0.4, height=code.height + 0.3, color=GREY_D)
        frame.move_to(code)
        self.play(FadeIn(code), Create(frame))
        self.wait(3)
        self.play(*[FadeOut(m) for m in self.mobjects])
        thanks = Text("Thank you", font=FONT, font_size=60, color=WHITE)
        self.play(Write(thanks))
        self.wait(1.5)
