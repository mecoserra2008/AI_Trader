"""MACROSP manim (Community) scenes. Data come from data/research/macrosp/anim/*.json (macrosp_viz anim).

    .venv/Scripts/python.exe -m ai_trader.research.macrosp_manim       # renders all scenes (720p30) into research/figures/macrosp/

Scenes: UnemploymentMap (state UR month by month 1976..latest, then the 12-month forecast path with an uncertainty legend),
InflationFan (CPI / PCE headline and core YoY lines growing into fan charts), DivisionInflation (CPI by census division
2018..latest then the forecast). Text uses Pango (no LaTeX). Polygons are simplified (25 km) and tiny islands dropped.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, UL, UR, WHITE, Create, DashedLine, FadeIn, FadeOut, Line, Polygon, Rectangle, Scene,
                   Text, ValueTracker, VGroup, VMobject, Write, linear)

ROOT = Path(__file__).resolve().parents[3]
ANIM = ROOT / "data" / "research" / "macrosp" / "anim"
FIG = ROOT / "research" / "figures" / "macrosp"
BG = "#111418"
ORIGIN_SAFE = np.array([0.0, 0.0, 0.0])


@lru_cache(maxsize=8)
def _cmap(name: str):
    import matplotlib
    return matplotlib.colormaps[name]


def _hex(rgba) -> str:
    r, g, b = (int(255 * x) for x in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def colour(v: float, lo: float, hi: float, cmap: str = "YlOrRd") -> str:
    if not np.isfinite(v):
        return "#555555"
    t = min(max((v - lo) / (hi - lo), 0.0), 1.0)
    return _hex(_cmap(cmap)(0.08 + 0.92 * t))


def polys(shapes: list, shift=np.array([0.0, 0.0])) -> VGroup:
    g = VGroup()
    for ring in shapes:
        pts = [np.array([x, y, 0.0]) + np.r_[shift, 0.0] for x, y in ring]
        if len(pts) >= 3:
            g.add(Polygon(*pts, stroke_color=BG, stroke_width=0.6, fill_opacity=1.0))
    return g


def colourbar(lo: float, hi: float, label: str, cmap: str = "YlOrRd", n: int = 10) -> VGroup:
    g = VGroup()
    for i in range(n):
        v = lo + (hi - lo) * (i + 0.5) / n
        g.add(Rectangle(width=0.45, height=0.28, fill_color=colour(v, lo, hi, cmap), fill_opacity=1, stroke_width=0))
    g.arrange(RIGHT, buff=0)
    t0 = Text(f"{lo:g}", font_size=16).next_to(g, DOWN, buff=0.08).align_to(g, LEFT)
    t1 = Text(f"{hi:g}+", font_size=16).next_to(g, DOWN, buff=0.08).align_to(g, RIGHT)
    tl = Text(label, font_size=16).next_to(g, UP, buff=0.08)
    return VGroup(g, t0, t1, tl)


class UnemploymentMap(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = json.loads((ANIM / "unemployment.json").read_text())
        states, months, U = d["states"], d["months"], np.array(d["u"])
        lo, hi = 2.0, 12.0
        groups = {s: polys(d["shapes"][s], np.array([0.0, -0.35])) for s in states}
        m = VGroup(*groups.values()).scale(0.86).shift(RIGHT * 0.75)
        title = Text("US state unemployment rate, 1976 to today, then a 12-month forecast", font_size=26).to_edge(UP, buff=0.25)
        src = Text("BLS LAUS via FRED / ALFRED real-time vintages; forecast: space-time panel (MACROSP)", font_size=14,
                   color="#aaaaaa").to_edge(DOWN, buff=0.15)
        cb = colourbar(lo, hi, "unemployment rate, %").to_corner(UR, buff=0.4).shift(DOWN * 0.5)
        corner = np.array([-6.6, 2.7, 0.0])
        years = sorted({mo[:4] for mo in months})
        # pre-built labels (Pango text is slow: build each once, swap by visibility)
        ylab = {y: Text(y, font_size=34).move_to(corner, aligned_edge=LEFT) for y in years}
        ymed = {y: Text(f"median state {np.median(U[[i for i, mo in enumerate(months) if mo[:4] == y]].mean(0)):.1f}%",
                        font_size=20).move_to(corner + DOWN * 0.55, aligned_edge=LEFT) for y in years}
        paint_ = lambda row, op=1.0: [groups[s].set_fill(colour(row[j], lo, hi), opacity=op) for j, s in enumerate(states)]  # noqa: E731
        paint_(U[0])
        shown = {"y": years[0]}
        # static elements first: manim's Cairo camera redraws every mobject added after the first moving one each frame
        self.add(title, src, cb)
        label, medt = ylab[years[0]].copy(), ymed[years[0]].copy()
        self.play(FadeIn(m), FadeIn(label), FadeIn(medt), run_time=1.5)
        # persistent text mobjects change by become() from pre-built copies (removing mobjects mid-play does not erase them)
        label.add_updater(lambda mob: None)
        medt.add_updater(lambda mob: None)
        n = len(months) if not os.environ.get("MACROSP_ANIM_TEST") else 40
        idx = ValueTracker(0)
        state = {"k": 0}

        def upd(mob, dt_=0):
            k = min(int(idx.get_value()), n - 1)
            if k == state["k"]:
                return
            state["k"] = k
            paint_(U[k])
            y = months[k][:4]
            if y != shown["y"]:
                label.become(ylab[y])
                medt.become(ymed[y])
                shown["y"] = y

        m.add_updater(upd)
        self.play(idx.animate.set_value(n - 0.01), run_time=26 if n > 100 else 3, rate_func=linear)
        m.remove_updater(upd)
        label.become(Text(f"{d['last_month']} (latest)", font_size=34).move_to(corner, aligned_edge=LEFT))
        medt.become(Text(f"median state {np.median(U[n - 1]):.1f}%", font_size=20).move_to(corner + DOWN * 0.55, aligned_edge=LEFT))
        self.wait(1.0)
        # forecast: colours move along the forecast path; opacity falls as the 80% band widens
        fc = d["forecast"]
        H = 12
        F = np.array([fc[str(h)]["u"] for h in range(1, H + 1)])
        band = np.array([fc[str(h)]["band80"] for h in range(1, H + 1)])
        tag = Text("FORECAST", font_size=30, color="#ffcc66").move_to(corner + DOWN * 1.2, aligned_edge=LEFT)
        flab, func = {}, {}
        for h in range(1, H + 1):
            mo = int(d["last_month"][5:]) + h
            yy = int(d["last_month"][:4]) + (mo - 1) // 12
            flab[h] = Text(f"{yy}-{(mo - 1) % 12 + 1:02d}  (+{h}m)", font_size=34, color="#ffcc66").move_to(corner, aligned_edge=LEFT)
            func[h] = Text(f"{fc[str(h)]['model']}: 80% band about ±{band[h - 1]:.2f} pp per state\n"
                           f"median state {np.median(F[h - 1]):.1f}%; faded colour = wider band",
                           font_size=18, color="#ffcc66").move_to(corner + DOWN * 1.8, aligned_edge=LEFT)
        funt = Text(" ", font_size=18).move_to(corner + DOWN * 1.8, aligned_edge=LEFT)
        funt.add_updater(lambda mob: None)
        self.play(FadeIn(tag), FadeOut(medt), run_time=0.6)
        self.add(funt)
        fidx = ValueTracker(0.0)
        cur = {"h": 0}
        base = U[n - 1]

        def fupd(mob, dt_=0):
            x = fidx.get_value()
            h0 = int(np.floor(x))
            w = x - h0
            a_ = base if h0 == 0 else F[h0 - 1]
            b_ = F[min(h0, H - 1)]
            row = (1 - w) * a_ + w * b_
            bw = np.interp(x, np.arange(0, H + 1), np.r_[0.0, band])
            paint_(row, 1.0 - 0.55 * bw / band.max())
            h = min(max(int(np.ceil(x)), 1), H)
            if h != cur["h"]:
                label.become(flab[h])
                funt.become(func[h])
                cur["h"] = h

        m.add_updater(fupd)
        self.play(fidx.animate.set_value(float(H)), run_time=7, rate_func=linear)
        m.remove_updater(fupd)
        self.wait(2.5)


class InflationFan(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = json.loads((ANIM / "national.json").read_text())
        cols = {"CPI": "#e67e22", "CORE_CPI": "#e74c3c", "PCE": "#3498db", "CORE_PCE": "#9b59b6"}
        names = {"CPI": "CPI", "CORE_CPI": "core CPI", "PCE": "PCE", "CORE_PCE": "core PCE"}
        x0, x1, y0, y1 = 2016.0, 2028.0, -1.0, 10.0
        W, H = 11.5, 5.6
        org = np.array([-6.0, -3.0, 0.0])

        def P(t: float, v: float):
            return org + np.array([(t - x0) / (x1 - x0) * W, (v - y0) / (y1 - y0) * H, 0.0])

        def tt(m: str) -> float:
            return int(m[:4]) + (int(m[5:7]) - 0.5) / 12

        axes = VGroup(Line(P(x0, y0), P(x1, y0), stroke_width=1.5), Line(P(x0, y0), P(x0, y1), stroke_width=1.5))
        ticks = VGroup()
        for yr in range(2016, 2029, 2):
            ticks.add(Text(str(yr), font_size=16).next_to(P(yr, y0), DOWN, buff=0.1))
        for v in (0, 2, 4, 6, 8, 10):
            ticks.add(Text(f"{v}%", font_size=16).next_to(P(x0, v), LEFT, buff=0.1))
        target = DashedLine(P(x0, 2), P(x1, 2), stroke_width=1, color="#888888")
        title = Text(f"US inflation, YoY %: history and forecast fan as of {d['as_of']}", font_size=26).to_edge(UP, buff=0.25)
        self.play(Create(axes), FadeIn(ticks), Create(target), Write(title), run_time=1.5)
        lines, legend = [], VGroup()
        for i, (n, s) in enumerate(d["series"].items()):
            pts = [P(tt(m), v) for m, v in s["hist"] if tt(m) >= x0]
            ln = VMobject(stroke_color=cols[n], stroke_width=2.6)
            ln.set_points_as_corners(pts)
            lines.append(ln)
            legend.add(VGroup(Line(ORIGIN_SAFE, ORIGIN_SAFE + RIGHT * 0.4, color=cols[n], stroke_width=4),
                              Text(f"{names[n]} ({s['model']})", font_size=16)).arrange(RIGHT, buff=0.12))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.08).to_corner(UR, buff=0.4).shift(DOWN * 0.6)
        self.play(*[Create(ln) for ln in lines], FadeIn(legend), run_time=8, rate_func=linear)
        fans = VGroup()
        for n, s in d["series"].items():
            fc = s["fc"]
            last = s["hist"][-1]
            for qa, qb, op in (("q10", "q90", 0.22), ("q25", "q75", 0.35)):
                upper = [P(tt(last[0]), last[1])] + [P(tt(r["month"]), r[qb]) for r in fc]
                lower = [P(tt(r["month"]), r[qa]) for r in fc][::-1]
                fans.add(Polygon(*(upper + lower), stroke_width=0, fill_color=cols[n], fill_opacity=op))
            med = VMobject(stroke_color=cols[n], stroke_width=2.6)
            med.set_points_as_corners([P(tt(last[0]), last[1])] + [P(tt(r["month"]), r["point"]) for r in fc])
            fans.add(med)
        note = Text("bands: 50% and 80%, Student-t on each model's own real-time errors since 2000", font_size=15,
                    color="#aaaaaa").to_edge(DOWN, buff=0.15)
        self.play(FadeIn(fans), FadeIn(note), run_time=3)
        self.wait(1)
        # read-out of the 12-month medians
        rows = VGroup(*[Text(f"{names[n]}: {s['fc'][-1]['point']:.1f}% in {s['fc'][-1]['month'][:7]} "
                             f"(80% {s['fc'][-1]['q10']:.1f} to {s['fc'][-1]['q90']:.1f})", font_size=17, color=cols[n])
                        for n, s in d["series"].items()]).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        rows.next_to(legend, DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(FadeIn(rows), run_time=1.5)
        self.wait(3)



class DivisionInflation(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = json.loads((ANIM / "divisions.json").read_text())
        divs, months, Y = d["divs"], d["months"], np.array(d["yoy"])
        lo, hi = 0.0, 9.0
        groups = {dv: polys(d["shapes"][dv], np.array([0.0, -0.2])) for dv in divs}
        m = VGroup(*groups.values()).scale(0.78).shift(RIGHT * 0.7 + DOWN * 0.35)
        title = Text("Headline CPI YoY by census division (BLS, NSA), then the forecast", font_size=26).to_edge(UP, buff=0.25)
        cb = colourbar(lo, hi, "YoY %").to_corner(UR, buff=0.4).shift(DOWN * 0.5)
        label = Text(months[0], font_size=34).to_corner(UL, buff=0.5).shift(DOWN * 0.5)
        vals = VGroup()

        def paint(row, op=1.0):
            for j, dv in enumerate(divs):
                groups[dv].set_fill(colour(row[j], lo, hi), opacity=op)

        def numbers(row, colour_txt=WHITE):
            g = VGroup()
            for j, dv in enumerate(divs):
                g.add(Text(f"{row[j]:.1f}", font_size=18, color=colour_txt).move_to(groups[dv].get_center()))
            return g

        paint(Y[0])
        vals = numbers(Y[0])
        self.add(title, cb)
        self.play(FadeIn(m), FadeIn(label), FadeIn(vals), run_time=1.2)
        # pre-build per-month labels and numbers once (Pango is slow), then one updater-driven play
        labs = [Text(mo, font_size=34).move_to(label) for mo in months]
        label.add_updater(lambda mob: None)
        vals.add_updater(lambda mob: None)
        self.play(FadeOut(vals), run_time=0.3)  # numbers only at the end of history and in the forecast (memory)
        idx = ValueTracker(0)
        st = {"k": 0}

        def upd(mob, dt_=0):
            k = min(int(idx.get_value()), len(months) - 1)
            if k != st["k"]:
                paint(Y[k])
                label.become(labs[k])
                st["k"] = k

        m.add_updater(upd)
        self.play(idx.animate.set_value(len(months) - 0.01), run_time=14, rate_func=linear)
        m.remove_updater(upd)
        vals.become(numbers(Y[len(months) - 1]))
        self.play(FadeIn(vals), run_time=0.4)
        self.wait(0.8)
        tag = Text("FORECAST (national model + shrunk division gap)", font_size=22, color="#ffcc66").next_to(label, DOWN, aligned_edge=LEFT)
        self.play(FadeIn(tag), run_time=0.5)
        hs = sorted(d["forecast"], key=int)
        flabs = [Text(d["forecast"][h]["month"][:7], font_size=34, color="#ffcc66").move_to(label) for h in hs]
        fnums = [numbers(d["forecast"][h]["yoy"], "#ffcc66") for h in hs]
        for i, h in enumerate(hs):
            op = 1.0 - 0.4 * int(h) / 12
            paint(d["forecast"][h]["yoy"], op)
            label.become(flabs[i])
            vals.become(fnums[i])
            self.wait(0.45)
        sd = d["forecast"][hs[-1]]["sd"]
        self.play(FadeIn(Text(f"80% band at the last step: ±{1.2816 * sd:.1f} pp", font_size=20, color="#ffcc66").next_to(tag, DOWN, aligned_edge=LEFT)))
        self.wait(2)


def render(scenes: list[str] | None = None, quality: str = "-qm") -> list[str]:
    """Render scenes (720p30 with -qm) and copy the mp4s into research/figures/macrosp/."""
    scenes = scenes or ["UnemploymentMap", "InflationFan", "DivisionInflation"]
    media = ROOT / "data" / "research" / "macrosp" / "manim_media"
    out = []
    for s in scenes:
        name = {"UnemploymentMap": "anim_unemployment_map", "InflationFan": "anim_inflation_fan", "DivisionInflation": "anim_division_inflation"}[s]
        cmd = [sys.executable, "-m", "manim", "render", quality, "--fps", "30", "--disable_caching", "--media_dir", str(media),
               "-o", name, str(Path(__file__)), s]
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        mp4 = next(media.rglob(f"{name}.mp4"))
        FIG.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mp4, FIG / f"{name}.mp4")
        out.append(str(FIG / f"{name}.mp4"))
        print("rendered", s, flush=True)
    return out


if __name__ == "__main__":
    render(sys.argv[1:] or None)
