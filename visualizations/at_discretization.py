"""How the paper discretises the Ambrosio-Tortorelli penalisation (3Blue1Brown style).

Follows Le, Foare & Pustelnik, IEEE SPL 2022: the cell complex of Fig. 1, the operators
D0 = [H; V] and D1 = [V, -H], R_AT (eq. 4), Propositions 1-2, Algorithms 1-3 and Table 2.

    manim -qh visualizations/at_discretization.py ATCellComplex

Scenes, in order: ATCellComplex, ATIncidenceD0, ATCurlD1, ATPenalty, ATProximal,
ATAlgorithms, ATEpsDescent, ATGoldenGrid, ATResults.
"""
import sys
from pathlib import Path

import numpy as np
from manim import (BLUE_C, BLUE_D, DOWN, GREEN_C, GREY_B, GREY_D, GREY_E, LEFT, RED_C,
                   RIGHT, TEAL, UP, WHITE, YELLOW, Arrow, Axes, BarChart,
                   CurvedArrow, DecimalNumber, Dot, FadeIn, FadeOut, Indicate, Line, MathTex,
                   Rectangle, Scene, Square, SurroundingRectangle, Text,
                   Transform, ValueTracker, VGroup, Write, Create, config)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from dms_scenes import (EDGE_COLOR, FONT, SMOOTH_COLOR, caption,  # noqa: E402
                        edges_overlay, image_mob, title)

from pdms import curl, dms, golden_grid_search, jaccard, true_edges  # noqa: E402
from pdms.data import add_noise, synthetic_image  # noqa: E402

config.background_color = "#000000"
FACE_COLOR = GREEN_C
CELL = 1.6  # distance between pixels in the 3x3 complex


# ---------------------------------------------------------------------------
# The 3x3 cell complex of the paper's Fig. 1 (column-major numbering)
# ---------------------------------------------------------------------------
def vertex_index(r, c):
    """s_k with k = 3c + r + 1, as in Fig. 1 (s1, s2, s3 down the first column)."""
    return 3 * c + r + 1


def build_complex(origin=np.zeros(3)):
    """Return vertices, horizontal edges e1..e6, vertical edges e7..e12 and faces f1..f4."""
    def pos(r, c):
        return origin + np.array([(c - 1) * CELL, (1 - r) * CELL, 0])

    verts = {}
    for r in range(3):
        for c in range(3):
            k = vertex_index(r, c)
            dot = Dot(pos(r, c), radius=0.09, color=WHITE)
            lab = MathTex(f"s_{{{k}}}", font_size=26).next_to(dot, UP + LEFT, buff=0.05)
            verts[k] = VGroup(dot, lab)
    edges = {}
    # horizontal edges e1..e6: s(r, c) -> s(r, c+1); e1 = s1->s4, e2 = s2->s5, ...
    for c in range(2):
        for r in range(3):
            j = 3 * c + r + 1
            arr = Arrow(pos(r, c), pos(r, c + 1), buff=0.14, stroke_width=4,
                        max_tip_length_to_length_ratio=0.12, color=BLUE_C)
            lab = MathTex(f"e_{{{j}}}", font_size=24, color=BLUE_C).next_to(arr, UP, buff=0.04)
            edges[j] = VGroup(arr, lab)
    # vertical edges e7..e12: s(r, c) -> s(r+1, c); e7 = s1->s2, e8 = s2->s3, e9 = s4->s5, ...
    for c in range(3):
        for r in range(2):
            j = 6 + 2 * c + r + 1
            arr = Arrow(pos(r, c), pos(r + 1, c), buff=0.14, stroke_width=4,
                        max_tip_length_to_length_ratio=0.12, color=TEAL)
            lab = MathTex(f"e_{{{j}}}", font_size=24, color=TEAL).next_to(arr, LEFT, buff=0.04)
            edges[j] = VGroup(arr, lab)
    faces = {}
    for c in range(2):
        for r in range(2):
            k = 2 * c + r + 1
            centre = (pos(r, c) + pos(r + 1, c + 1)) / 2
            sq = Square(side_length=CELL * 0.62, stroke_width=0, fill_color=FACE_COLOR,
                        fill_opacity=0.25).move_to(centre)
            lab = MathTex(f"f_{{{k}}}", font_size=26, color=FACE_COLOR).move_to(centre)
            faces[k] = VGroup(sq, lab)
    return verts, edges, faces


def incidence_d0():
    """D0 (12 x 9) for the 3x3 complex without boundary conditions, rows e1..e12."""
    d0 = np.zeros((12, 9))
    for c in range(2):
        for r in range(3):
            j = 3 * c + r
            d0[j, vertex_index(r, c) - 1], d0[j, vertex_index(r, c + 1) - 1] = -1, 1
    for c in range(3):
        for r in range(2):
            j = 6 + 2 * c + r
            d0[j, vertex_index(r, c) - 1], d0[j, vertex_index(r + 1, c) - 1] = -1, 1
    return d0


def incidence_d1():
    """D1 (4 x 12) = [V, -H]: (D1 e)_f = (e_bottom - e_top) - (e_right - e_left)."""
    d1 = np.zeros((4, 12))
    for c in range(2):
        for r in range(2):
            f = 2 * c + r
            top, bottom = 3 * c + r, 3 * c + r + 1          # horizontal edges
            left, right = 6 + 2 * c + r, 6 + 2 * (c + 1) + r  # vertical edges
            d1[f, bottom], d1[f, top], d1[f, right], d1[f, left] = 1, -1, -1, 1
    return d1


def matrix_grid(m, cell=0.28):
    """Heat-map of a {-1, 0, 1} matrix: +1 yellow, -1 blue, 0 dark."""
    colors = {1: YELLOW, -1: BLUE_D, 0: GREY_E}
    rows = VGroup()
    for i in range(m.shape[0]):
        row = VGroup(*[Square(side_length=cell, stroke_width=0.6, stroke_color=GREY_D,
                              fill_color=colors[int(v)], fill_opacity=0.9 if v else 0.6)
                       for v in m[i]]).arrange(RIGHT, buff=0)
        rows.add(row)
    return rows.arrange(DOWN, buff=0)


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------
class ATCellComplex(Scene):
    """Pixels on vertices, contours on edges, curl on faces."""

    def construct(self):
        self.play(Write(title("The image as a cell complex")))
        verts, edges, faces = build_complex(origin=np.array([-3.0, -0.4, 0]))
        self.play(FadeIn(VGroup(*verts.values()), lag_ratio=0.1), run_time=1.5)
        t0 = VGroup(MathTex(r"u\in\mathbb{R}^N", font_size=36),
                    caption("pixel values on the vertices (0-cells)", 24)).arrange(DOWN)
        t0.to_edge(RIGHT, buff=0.7).shift(1.6 * UP)
        self.play(Write(t0))
        self.wait(0.5)

        self.play(*[Create(e[0]) for e in edges.values()], run_time=1.5)
        self.play(*[FadeIn(e[1]) for e in edges.values()])
        t1 = VGroup(MathTex(r"e\in\mathbb{R}^{|E|}", font_size=36, color=EDGE_COLOR),
                    caption("contours on the edges between pixels (1-cells)", 24))
        t1.arrange(DOWN).next_to(t0, DOWN, buff=0.5)
        self.play(Write(t1))
        count = MathTex(r"|E| = 2N - N_r - N_c = 18 - 3 - 3 = 12", font_size=30)
        count.next_to(t1, DOWN, buff=0.3)
        self.play(Write(count))
        self.wait(0.5)

        self.play(FadeIn(VGroup(*faces.values()), lag_ratio=0.2))
        t2 = VGroup(MathTex(r"D_1 e\in\mathbb{R}^{|F|}", font_size=36, color=FACE_COLOR),
                    caption("lives on the faces (2-cells)", 24)).arrange(DOWN)
        t2.next_to(count, DOWN, buff=0.45)
        self.play(Write(t2))
        self.wait(1)
        quote = caption("Mumford–Shah's idea: put the contours in-between the pixels,\n"
                        "so that e can truly become a 1D curve", 24)
        quote.to_edge(DOWN, buff=0.3)
        self.play(FadeIn(quote, shift=0.2 * UP))
        self.wait(2.5)


class ATIncidenceD0(Scene):
    """D0 = [H; V]: the oriented vertex-to-edge incidence matrix."""

    def construct(self):
        self.play(Write(title("The gradient  D₀ : vertices → edges")))
        verts, edges, _ = build_complex(origin=np.array([-4.3, -0.5, 0]))
        cx = VGroup(*verts.values(), *edges.values()).scale(0.8)
        self.play(FadeIn(cx))

        e1 = edges[1]
        self.play(Indicate(e1, color=YELLOW, scale_factor=1.15))
        rule = MathTex(r"(D_0u)_{e_1}", "=", r"u_{s_4}", "-", r"u_{s_1}", font_size=36)
        rule.next_to(cx, DOWN, buff=0.4)
        self.play(Write(rule))
        self.wait(0.5)

        d0 = incidence_d0()
        grid = matrix_grid(d0).to_edge(RIGHT, buff=1.4).shift(0.3 * DOWN)
        col_labels = VGroup(*[MathTex(f"s_{{{k}}}", font_size=18).next_to(grid[0][k - 1], UP,
                                                                         buff=0.08)
                              for k in range(1, 10)])
        row_labels = VGroup(*[MathTex(f"e_{{{j}}}", font_size=18).next_to(grid[j - 1], LEFT,
                                                                         buff=0.08)
                              for j in range(1, 13)])
        name = MathTex(r"D_0", font_size=40).next_to(grid, LEFT, buff=0.7)
        self.play(FadeIn(grid, lag_ratio=0.02), FadeIn(col_labels), FadeIn(row_labels),
                  Write(name), run_time=2)
        self.play(Indicate(grid[0], color=YELLOW))
        legend = VGroup(Square(0.2, fill_color=YELLOW, fill_opacity=0.9, stroke_width=0),
                        MathTex("+1", font_size=24),
                        Square(0.2, fill_color=BLUE_D, fill_opacity=0.9, stroke_width=0),
                        MathTex("-1", font_size=24)).arrange(RIGHT, buff=0.15)
        legend.next_to(grid, DOWN, buff=0.25)
        self.play(FadeIn(legend))

        top = SurroundingRectangle(VGroup(*grid[:6]), color=BLUE_C, buff=0.02)
        bottom = SurroundingRectangle(VGroup(*grid[6:]), color=TEAL, buff=0.02)
        hl = MathTex("H", font_size=34, color=BLUE_C).next_to(top, RIGHT)
        vl = MathTex("V", font_size=34, color=TEAL).next_to(bottom, RIGHT)
        self.play(Create(top), Write(hl))
        self.play(Create(bottom), Write(vl))
        block = MathTex(r"D_0=\begin{bmatrix}H\\ V\end{bmatrix},\qquad",
                        r"e=\begin{bmatrix}e_h\\ e_v\end{bmatrix}", font_size=36)
        block[1].set_color(EDGE_COLOR)
        block.next_to(rule, DOWN, buff=0.35)
        self.play(Write(block))
        self.wait(1)
        self.play(FadeOut(rule), block.animate.next_to(cx, DOWN, buff=0.35))
        coupling = MathTex(r"\beta\,\|(1-e)\odot D_0u\|_2^2", font_size=34, color=SMOOTH_COLOR)
        note = caption("e = 1 on an edge switches off the smoothing across it", 22)
        VGroup(coupling, note).arrange(RIGHT, buff=0.4).to_edge(DOWN, buff=0.25)
        self.play(Write(coupling), FadeIn(note))
        self.wait(2.5)


class ATCurlD1(Scene):
    """D1 = [V, -H]: a discrete curl from edges to faces, with D1 D0 = 0."""

    def construct(self):
        self.play(Write(title("The curl  D₁ : edges → faces")))
        verts, edges, faces = build_complex(origin=np.array([-4.0, -0.3, 0]))
        cx = VGroup(*verts.values(), *edges.values(), *faces.values()).scale(0.85)
        self.play(FadeIn(cx))

        # circulation around f1: top e1, right e9, bottom e2, left e7
        f1 = faces[1]
        self.play(Indicate(f1, color=FACE_COLOR))
        loop = CurvedArrow(f1.get_center() + 0.35 * LEFT, f1.get_center() + 0.35 * RIGHT,
                           angle=-4.0, color=FACE_COLOR, stroke_width=3)
        self.play(Create(loop))
        formula = MathTex(r"(D_1e)_{f_1}", "=", r"(e_2-e_1)", "-", r"(e_9-e_7)", font_size=36)
        formula[2].set_color(BLUE_C)
        formula[4].set_color(TEAL)
        formula.to_edge(RIGHT, buff=0.6).shift(1.8 * UP)
        self.play(Write(formula))
        for j in (1, 2):
            self.play(Indicate(edges[j], color=BLUE_C), run_time=0.5)
        for j in (7, 9):
            self.play(Indicate(edges[j], color=TEAL), run_time=0.5)
        expl = VGroup(caption("vertical derivative of horizontal edges", 22).set_color(BLUE_C),
                      caption("minus horizontal derivative of vertical edges", 22)
                      .set_color(TEAL)).arrange(DOWN, aligned_edge=LEFT)
        expl.next_to(formula, DOWN, buff=0.3)
        self.play(FadeIn(expl))
        d1 = MathTex(r"D_1=\begin{bmatrix}V & -H\end{bmatrix}", font_size=40)
        d1.next_to(expl, DOWN, buff=0.4)
        self.play(Write(d1))

        grid = matrix_grid(incidence_d1(), cell=0.3).next_to(d1, DOWN, buff=0.35)
        self.play(FadeIn(grid, lag_ratio=0.05))
        self.wait(1.5)

        self.play(FadeOut(VGroup(expl, grid, loop)), d1.animate.next_to(formula, DOWN, buff=0.4))
        exact = MathTex(r"D_1D_0", "=", r"VH-HV", "=", "0", font_size=40)
        exact.next_to(d1, DOWN, buff=0.5)
        self.play(Write(exact))
        why = caption("H and V commute (periodic boundaries):\nthe curl of a gradient vanishes",
                      22).next_to(exact, DOWN, buff=0.3)
        self.play(FadeIn(why))
        check = MathTex(r"e=D_0u\;\Rightarrow\;\big[(u_5-u_2)-(u_4-u_1)\big]-\big[(u_5-u_4)-(u_2-u_1)\big]=0",
                        font_size=28).to_edge(DOWN, buff=0.4)
        self.play(Write(check))
        self.wait(1)
        msg = caption("so ‖D₁e‖ only sees how contours start, stop and turn", 24)
        msg.next_to(check, UP, buff=0.3)
        self.play(FadeIn(msg))
        self.wait(2.5)


def _contour_configs(n=10):
    """Three edge maps with six contour edges each: straight, broken, scattered."""
    straight = np.zeros((n, n, 2))
    straight[2:8, 4, 0] = 1
    broken = np.zeros((n, n, 2))
    broken[1:4, 4, 0] = 1
    broken[6:9, 4, 0] = 1
    scattered = np.zeros((n, n, 2))
    for r, c in [(1, 1), (3, 6), (5, 2), (7, 7), (8, 3), (2, 8)]:
        scattered[r, c, 0] = 1
    return [("straight", straight), ("broken", broken), ("scattered", scattered)]


class ATPenalty(Scene):
    """R_AT(e) = 1/(4 eps) ||e||^2 + eps ||D1 e||^2, and what each term rewards."""

    def construct(self):
        self.play(Write(title("Ambrosio–Tortorelli on edges")))
        r_at = MathTex(r"R_{AT}(e)", "=", r"\frac{1}{4\varepsilon}\|e\|_2^2", "+",
                       r"\varepsilon\,\|D_1e\|_2^2", font_size=46)
        r_at[2].set_color(EDGE_COLOR)
        r_at[4].set_color(FACE_COLOR)
        r_at.shift(2.0 * UP)
        self.play(Write(r_at))
        b1 = caption("few contour edges", 22).set_color(EDGE_COLOR)
        b1.next_to(r_at[2], DOWN, buff=0.25).align_to(r_at[2], RIGHT).shift(0.3 * LEFT)
        b2 = caption("contours that do not break", 22).set_color(FACE_COLOR)
        b2.next_to(r_at[4], DOWN, buff=0.25).align_to(r_at[4], LEFT).shift(0.3 * RIGHT)
        self.play(FadeIn(b1), FadeIn(b2))
        self.wait(1)

        configs = _contour_configs()
        panels = VGroup()
        for name, e in configs:
            n = e.shape[0]
            cell = 0.24
            grid = VGroup(*[Square(cell, stroke_width=0.5, stroke_color=GREY_D)
                            for _ in range(n * n)]).arrange_in_grid(n, n, buff=0)
            segs = VGroup()
            for r in range(n):
                for c in range(n):
                    if e[r, c, 0] > 0:
                        sq = grid[r * n + c]
                        segs.add(Line(sq.get_corner(UP + RIGHT), sq.get_corner(DOWN + RIGHT),
                                      color=EDGE_COLOR, stroke_width=6))
            cost = int(round(np.sum(curl(e) ** 2)))
            label = caption(name, 22)
            nums = MathTex(rf"\|e\|^2={int(e.sum())},\;\|D_1e\|^2={cost}", font_size=26)
            panels.add(VGroup(VGroup(grid, segs), label, nums).arrange(DOWN, buff=0.15))
        panels.arrange(RIGHT, buff=0.8).shift(1.1 * DOWN)
        for p in panels:
            self.play(FadeIn(p[0]), Write(p[1]), run_time=0.8)
        self.play(*[Write(p[2]) for p in panels])
        self.play(Indicate(panels[0][2], color=FACE_COLOR))
        self.wait(1.5)

        self.play(FadeOut(panels), FadeOut(b1), FadeOut(b2))
        rows = VGroup(
            VGroup(MathTex(r"\varepsilon\ \text{large}", font_size=32),
                   caption("ε‖D₁e‖² dominates: thick, smooth edge fields,\n"
                           "good for locating the discontinuities", 22)),
            VGroup(MathTex(r"\varepsilon\to 0", font_size=32),
                   caption("‖e‖²/(4ε) dominates: e becomes sparse,\ncontours become thin", 22)),
        )
        for row in rows:
            row.arrange(RIGHT, buff=0.5, aligned_edge=UP)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.45).next_to(r_at, DOWN, buff=0.7)
        self.play(FadeIn(rows[0], shift=0.2 * UP))
        self.play(FadeIn(rows[1], shift=0.2 * UP))
        gamma = caption("In the continuous setting, AT Γ-converges to Mumford–Shah\n"
                        "as ε → 0, recovering the length of the contours", 22)
        gamma.to_edge(DOWN, buff=0.4)
        self.play(FadeIn(gamma))
        self.wait(3)


class ATProximal(Scene):
    """Proposition 1 solved per frequency; why Proposition 2 is costly."""

    def construct(self):
        self.play(Write(title("PALM-AT: the edge update in closed form")))
        step = MathTex(r"e^{[k+1]}=\operatorname{prox}_{\frac{\lambda}{d_k}R_{AT}}\!\big(",
                       r"e^{[k]}-\tfrac{\beta}{d_k}\nabla_eS(u^{[k+1]},e^{[k]})", r"\big)",
                       font_size=36).shift(2.3 * UP)
        step[1].set_color(GREY_B)
        self.play(Write(step))
        prop1 = MathTex(r"e^{[k+1]}=\Big(", r"\eta_2\,D_1^{*}D_1", "+", r"\eta_1\,\mathrm{Id}",
                        r"\Big)^{-1}y", font_size=40).next_to(step, DOWN, buff=0.45)
        prop1[1].set_color(FACE_COLOR)
        prop1[3].set_color(EDGE_COLOR)
        etas = MathTex(r"\eta_1=1+\frac{\lambda}{2\varepsilon d_k},\qquad "
                       r"\eta_2=\frac{2\lambda\varepsilon}{d_k}", font_size=32)
        etas.next_to(prop1, DOWN, buff=0.3)
        tag = caption("Proposition 1", 22).next_to(prop1, LEFT, buff=0.4)
        self.play(Write(prop1), FadeIn(tag))
        self.play(Write(etas))
        self.wait(1)

        self.play(FadeOut(step), VGroup(prop1, etas, tag).animate.shift(1.0 * UP))
        periodic = caption("Periodic boundaries (Fig. 2): H and V are circulant,\n"
                           "so the 2D DFT diagonalises them", 24)
        periodic.next_to(etas, DOWN, buff=0.45)
        self.play(FadeIn(periodic))
        symb = MathTex(r"H\mapsto h(\omega)=e^{i\omega_1}-1,\quad V\mapsto v(\omega)=e^{i\omega_2}-1,"
                       r"\quad D_1\mapsto w^{\top}=\begin{bmatrix}v & -h\end{bmatrix}",
                       font_size=30).next_to(periodic, DOWN, buff=0.35)
        self.play(Write(symb))
        rank1 = MathTex(r"D_1^{*}D_1\mapsto \bar w\,w^{\top}\ \ (\text{rank one, } 2\times 2)",
                        font_size=30).next_to(symb, DOWN, buff=0.3)
        self.play(Write(rank1))
        sm = MathTex(r"\hat e=\frac{1}{\eta_1}\Big(\hat y-\frac{\eta_2\,\bar w\,(w^{\top}\hat y)}"
                     r"{\eta_1+\eta_2(|h|^2+|v|^2)}\Big)", font_size=34, color=YELLOW)
        sm.next_to(rank1, DOWN, buff=0.35)
        self.play(Write(sm))
        note = caption("Sherman–Morrison per frequency: the paper's block inversion "
                       "(F, G, M, Q), O(N log N)", 20).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(note))
        self.wait(2.5)

        self.play(*[FadeOut(m) for m in (periodic, symb, rank1, sm, note)])
        heading2 = caption("SL-PAM-AT (Proposition 2)", 26).next_to(etas, DOWN, buff=0.5)
        prop2 = MathTex(r"e^{[k+1]}=\Big(\tfrac{2\lambda\varepsilon}{d_k}D_1^{*}D_1+",
                        r"\tfrac{2\beta}{d_k}\operatorname{diag}\big((D_0u^{[k+1]})^2\big)",
                        r"+\big(\tfrac{\lambda}{2\varepsilon d_k}+1\big)\mathrm{Id}\Big)^{-1}"
                        r"\Big(\tfrac{2\beta}{d_k}(D_0u^{[k+1]})^2+e^{[k]}\Big)",
                        font_size=30).next_to(heading2, DOWN, buff=0.3)
        prop2[1].set_color(RED_C)
        self.play(FadeIn(heading2), Write(prop2))
        box = SurroundingRectangle(prop2[1], color=RED_C, buff=0.06)
        why = caption("varies from pixel to pixel: no longer diagonal in Fourier,\n"
                      "a new linear system at every iteration", 22).set_color(RED_C)
        why.next_to(prop2, DOWN, buff=0.35)
        self.play(Create(box), FadeIn(why))
        cost = caption("paper: 1–10 s per (β, λ) for PALM-AT, 60–840 s for SL-PAM-AT", 22)
        cost.next_to(why, DOWN, buff=0.35)
        self.play(FadeIn(cost))
        self.wait(3)


class ATAlgorithms(Scene):
    """Algorithms 1 and 2 side by side."""

    def construct(self):
        self.play(Write(title("PALM-AT and SL-PAM-AT")))
        coupling = MathTex(r"S(u,e)=\|(1-e)\odot D_0u\|^2", font_size=32).shift(2.5 * UP)
        self.play(Write(coupling))

        def column(name, e_step, d_choice, color):
            head = Text(name, font=FONT, font_size=30, color=color)
            u_step = MathTex(r"u^{[k+1]}=\operatorname{prox}_{\frac{1}{2c_k}\|A\cdot-z\|^2}"
                             r"\big(u^{[k]}-\tfrac{\beta}{c_k}\nabla_uS(u^{[k]},e^{[k]})\big)",
                             font_size=26)
            c_k = MathTex(r"c_k>\beta L_{\nabla_uS}", font_size=26, color=GREY_B)
            e_tex = MathTex(e_step, font_size=26, color=color)
            d_k = MathTex(d_choice, font_size=26, color=GREY_B)
            return VGroup(head, u_step, c_k, e_tex, d_k).arrange(DOWN, buff=0.3)

        palm = column("Algorithm 1: PALM-AT",
                      r"e^{[k+1]}=\operatorname{prox}_{\frac{\lambda}{d_k}R_{AT}}"
                      r"\big(e^{[k]}-\tfrac{\beta}{d_k}\nabla_eS(u^{[k+1]},e^{[k]})\big)",
                      r"d_k>\beta L_{\nabla_eS}", BLUE_C)
        slpam = column("Algorithm 2: SL-PAM-AT",
                       r"e^{[k+1]}=\operatorname{prox}_{\frac{1}{d_k}(\beta S(u^{[k+1]},\cdot)"
                       r"+\lambda R_{AT})}\big(e^{[k]}\big)",
                       r"d_k>0", YELLOW)
        cols = VGroup(palm, slpam).arrange(RIGHT, buff=0.7, aligned_edge=UP)
        cols.next_to(coupling, DOWN, buff=0.5)
        if cols.width > 13:
            cols.scale_to_fit_width(13)
        self.play(FadeIn(palm[0]), FadeIn(slpam[0]))
        self.play(Write(palm[1]), Write(slpam[1]))
        self.play(FadeIn(palm[2]), FadeIn(slpam[2]))
        same = caption("same image step", 22).next_to(cols, DOWN, buff=0.2)
        self.play(FadeIn(same))
        self.wait(0.5)
        self.play(FadeOut(same), Write(palm[3]), Write(slpam[3]))
        self.play(FadeIn(palm[4]), FadeIn(slpam[4]))
        diff = VGroup(caption("linearised coupling, exact Fourier prox", 22).set_color(BLUE_C),
                      caption("exact prox of the coupling: relaxed step size,\n"
                              "but a costly linear system", 22).set_color(YELLOW))
        diff[0].next_to(palm, DOWN, buff=0.35)
        diff[1].next_to(slpam, DOWN, buff=0.35)
        self.play(FadeIn(diff))
        conv = caption("both converge to a critical point (Kurdyka–Łojasiewicz framework)\n"
                       "stop when |Φ[k+1] − Φ[k]| / Φ[k] < ζ = 10⁻⁴", 22)
        conv.to_edge(DOWN, buff=0.25)
        self.play(FadeIn(conv))
        self.wait(3)


class ATEpsDescent(Scene):
    """PALM-AT with eps = 2 decreasing to 0.02, on a synthetic image."""

    def construct(self):
        self.play(Write(title("ε = 2 ↘ 0.02: mimicking Γ-convergence")))
        x = synthetic_image(64)
        z = add_noise(x, 0.1, seed=2)
        ref = true_edges(x)
        res = dms(z, beta=4, lamb=0.01, algo="PALM-eps-descent", norm="AT", eps=2.0,
                  eps_min=0.02, max_iter=40)
        eps_vals = res.eps_values

        noisy = image_mob(z, height=2.5).to_edge(LEFT, buff=0.8).shift(1.2 * UP)
        self.play(FadeIn(noisy), FadeIn(caption("noisy z", 22).next_to(noisy, DOWN)))
        img = image_mob(res.stage_x[0], height=2.5).next_to(noisy, RIGHT, buff=0.4)
        edge_img = edges_overlay(res.stage_e[0], height=2.5).next_to(img, RIGHT, buff=0.4)
        frame = Square(2.5, color=GREY_D).move_to(edge_img)
        self.play(FadeIn(img), FadeIn(edge_img), Create(frame))
        self.add(caption("u*", 22).next_to(img, DOWN), caption("e*", 22).next_to(frame, DOWN))

        axes = Axes(x_range=[0, len(eps_vals) - 1, 2], y_range=[0, 1, 0.25], x_length=6.0,
                    y_length=1.8, tips=False,
                    axis_config={"color": GREY_B, "font_size": 18, "include_numbers": True})
        axes.to_edge(DOWN, buff=0.5).shift(0.8 * RIGHT)
        ylab = caption("Jaccard", 20).next_to(axes, LEFT, buff=0.2)
        xlab = caption("stage (ε divided by 1.5 each time)", 18).next_to(axes, DOWN, buff=0.1)
        self.play(Create(axes), FadeIn(ylab), FadeIn(xlab))
        eps_t = ValueTracker(eps_vals[0])
        eps_lab = VGroup(MathTex(r"\varepsilon=", font_size=34),
                         DecimalNumber(eps_vals[0], num_decimal_places=3, font_size=34))
        eps_lab.arrange(RIGHT).next_to(axes, LEFT, buff=1.2).shift(0.3 * UP)
        eps_lab[1].add_updater(lambda m: m.set_value(eps_t.get_value()))
        self.add(eps_lab)
        scores = [jaccard(e, ref) for e in res.stage_e]
        dots = VGroup(Dot(axes.c2p(0, scores[0]), color=YELLOW, radius=0.05))
        self.add(dots)
        for s in range(1, len(eps_vals)):
            new_img = image_mob(res.stage_x[s], height=2.5).move_to(img)
            new_edges = edges_overlay(res.stage_e[s], height=2.5).move_to(edge_img)
            dot = Dot(axes.c2p(s, scores[s]), color=YELLOW, radius=0.05)
            seg = Line(dots[-1].get_center(), dot.get_center(), color=YELLOW, stroke_width=2)
            self.play(eps_t.animate.set_value(eps_vals[s]), Transform(img, new_img),
                      Transform(edge_img, new_edges), Create(seg), FadeIn(dot), run_time=0.7)
            dots.add(dot)
        eps_lab[1].clear_updaters()
        best = int(np.argmax(scores))
        txt = caption(f"thick edges first, then thin: best J = {scores[best]:.2f} "
                      f"at ε = {eps_vals[best]:.2f}", 22).next_to(frame, RIGHT, buff=0.3)
        if txt.get_right()[0] > 7:
            txt.next_to(frame, UP, buff=0.1).align_to(img, LEFT)
        self.play(FadeIn(txt))
        self.wait(2.5)


class ATGoldenGrid(Scene):
    """Algorithm 3: multiresolution Golden-grid search of (beta, lambda)."""

    def construct(self):
        self.play(Write(title("Multiresolution Golden-grid search")))
        x = synthetic_image(48)
        z = add_noise(x, 0.1, seed=4)
        ref = true_edges(x)
        cache = {}

        def score(b, l):
            key = (round(float(np.log10(b)), 5), round(float(np.log10(l)), 5))
            if key not in cache:
                r = dms(z, b, l, algo="PALM", norm="AT", eps=0.2, max_iter=80)
                cache[key] = jaccard(r.e, ref)
            return cache[key]

        beta_rng, lamb_rng = (0.3, 30.0), (1e-4, 1.0)
        res = golden_grid_search(score, beta_rng, lamb_rng, n_levels=4)
        lb, ll = np.log10(beta_rng), np.log10(lamb_rng)
        all_pts = np.array([(np.log10(b), np.log10(l)) for b, l in
                            [(10 ** k[0], 10 ** k[1]) for k in cache]])
        lo_b = min(lb[0], all_pts[:, 0].min()) - 0.2
        hi_b = max(lb[1], all_pts[:, 0].max()) + 0.2
        lo_l = min(ll[0], all_pts[:, 1].min()) - 0.2
        hi_l = max(ll[1], all_pts[:, 1].max()) + 0.2
        # plot (log10 lambda - lo_l, log10 beta - lo_b) so the axes meet at the corner
        axes = Axes(x_range=[0, hi_l - lo_l, 1], y_range=[0, hi_b - lo_b, 0.5], x_length=6.5,
                    y_length=5.0, tips=False, axis_config={"color": GREY_B, "include_ticks": False})
        axes.to_edge(LEFT, buff=1.0).shift(0.3 * DOWN)
        axes.x_axis.add_labels({k - lo_l: MathTex(str(k), font_size=22)
                                for k in range(int(np.ceil(lo_l)), int(np.floor(hi_l)) + 1)})
        axes.y_axis.add_labels({k / 2 - lo_b: MathTex(f"{k / 2:g}", font_size=22)
                                for k in range(int(np.ceil(2 * lo_b)), int(np.floor(2 * hi_b)) + 1)})

        def pt(log_l, log_b):
            return axes.c2p(log_l - lo_l, log_b - lo_b)
        xl = MathTex(r"\log_{10}\lambda", font_size=28).next_to(axes.x_axis, DOWN, buff=0.35)
        yl = MathTex(r"\log_{10}\beta", font_size=28).next_to(axes.y_axis, UP, buff=0.15)
        self.play(Create(axes), Write(xl), Write(yl))

        steps = VGroup(caption("1. run on a 5 × 5 grid", 22),
                       caption("2. keep the best (β, λ) for the Jaccard index", 22),
                       caption("3. re-centre there, halve the width", 22))
        steps.arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(RIGHT, buff=0.5).shift(UP)
        self.play(FadeIn(steps, lag_ratio=0.3))
        best_lab = None
        colors = [BLUE_C, TEAL, GREEN_C, YELLOW]
        for level, (betas, lambdas, scores) in enumerate(res.levels):
            pts = VGroup()
            for i, b in enumerate(betas):
                for j, l in enumerate(lambdas):
                    s = scores[i, j]
                    pts.add(Dot(pt(np.log10(l), np.log10(b)), radius=0.03 + 0.07 * s,
                                color=colors[level], fill_opacity=0.35 + 0.65 * s))
            corner_lo = pt(np.log10(lambdas[0]), np.log10(betas[0]))
            corner_hi = pt(np.log10(lambdas[-1]), np.log10(betas[-1]))
            rect = Rectangle(width=corner_hi[0] - corner_lo[0], height=corner_hi[1] - corner_lo[1],
                             color=colors[level], stroke_width=2)
            rect.move_to((corner_lo + corner_hi) / 2)
            i, j = np.unravel_index(np.argmax(scores), scores.shape)
            star = Dot(pt(np.log10(lambdas[j]), np.log10(betas[i])), radius=0.09,
                       color=WHITE)
            lab = caption(f"level {level}: best J = {scores[i, j]:.3f}", 22)
            lab.set_color(colors[level])
            lab.next_to(steps, DOWN, buff=0.35 + 0.4 * level).align_to(steps, LEFT)
            self.play(Create(rect), FadeIn(pts, lag_ratio=0.02), run_time=1.2)
            self.play(FadeIn(star), FadeIn(lab), run_time=0.6)
            best_lab = lab
        final = caption(f"(β, λ) = ({res.best[0]:.2g}, {res.best[1]:.2g}),  100 runs", 22)
        final.next_to(best_lab, DOWN, buff=0.45).align_to(steps, LEFT)
        paper = caption("paper, Table 1: better PSNR and Jaccard than a\n"
                        "121-point grid, for a similar number of runs", 20)
        paper.next_to(final, DOWN, buff=0.35).align_to(steps, LEFT)
        self.play(FadeIn(final), FadeIn(paper))
        self.wait(3)


class ATResults(Scene):
    """Jaccard index reported in the paper's Table 2."""

    def construct(self):
        self.play(Write(title("Results reported in the paper (Table 2)")))
        names = ["T-ROF", "PALM ℓ1", "SL-PAM ℓ1", "PALM-AT\nε=0.2", "SL-PAM-AT\nε=0.2",
                 "PALM-AT\nε=2↘0.02", "SL-PAM-AT\nε=2↘0.02"]
        values = [0.530, 0.869, 0.876, 0.869, 0.883, 0.886, 0.899]
        chart = BarChart(values=values, bar_names=[""] * len(values), y_range=[0, 1, 0.2],
                         y_length=3.8, x_length=10.5,
                         bar_colors=[GREY_B, BLUE_C, BLUE_C, TEAL, TEAL, YELLOW, YELLOW],
                         bar_fill_opacity=0.85,
                         y_axis_config={"font_size": 22, "color": GREY_B},
                         x_axis_config={"color": GREY_B})
        chart.shift(0.6 * UP)
        labels = VGroup(*[Text(n, font=FONT, font_size=18, line_spacing=0.8)
                          .next_to(bar, DOWN, buff=0.15) for n, bar in zip(names, chart.bars)])
        labels.shift(DOWN * (labels.get_top()[1] - chart.x_axis.get_bottom()[1] + 0.15))
        nums = VGroup(*[MathTex(f"{v:.3f}", font_size=24).next_to(bar, UP, buff=0.08)
                        for v, bar in zip(values, chart.bars)])
        self.play(Create(chart), FadeIn(labels), run_time=2)
        self.play(FadeIn(nums, lag_ratio=0.15))
        ylab = caption("Jaccard index of e*", 22).next_to(chart.y_axis, UP, buff=0.15)
        self.play(FadeIn(ylab))
        self.play(Indicate(VGroup(chart.bars[-1], nums[-1]), color=YELLOW))
        takeaways = VGroup(
            caption("ε-descent gives the best contours, and also the best PSNR (about 26.1 dB)", 22),
            caption("SL-PAM-AT is slightly better, PALM-AT is far cheaper (1–10 s vs up to 840 s)",
                    22),
        ).arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(takeaways, lag_ratio=0.4))
        self.wait(3.5)
