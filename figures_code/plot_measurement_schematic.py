"""Figure 1: CAD/Visio-style refrigeration & air-handler schematic for IJR.
(a) Reverse-cycle defrost piping, fin-tube heat exchangers, ISO compressor and
    4-way valve symbols, ducted air handler, 3-thermocouple supply rake, and
    dual-datalogger boundaries (RECORD_x vs RECORD_y).
(b) Synchronized timing diagram contrasting unobserved valve actuation (t_V),
    outdoor thermal-transition proxy (t_T), DOE mode-6 label (t_L), strict
    pre-target history cutoffs (c), and 10-min integration windows.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

OUT = Path(__file__).parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Restrained technical CAD color palette
BLK   = "#111111"
DARK  = "#333333"
GREY  = "#666666"
LGREY = "#CBD5E1"
DUCT  = "#F8FAFC"
HOT   = "#B91C1C"   # deep engineering crimson (high-pressure hot gas)
COLD  = "#1D4ED8"   # deep engineering cobalt (low-pressure cold refrigerant)
FROST = "#DBEAFE"
HEATR = "#9A3412"   # muted copper-brown electric heating coil
HIST  = "#EFF6FF"   # very faint technical slate-blue
TARG  = "#F1F5F9"   # very faint neutral grey

W, H = 540, 326


def draw() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0), aspect="equal")
    ax.axis("off")

    # ---- CAD drawing primitives ---------------------------------------------
    def poly_line(pts, c=BLK, w=0.95, ls="-", z=3, cap="butt"):
        ax.plot(*zip(*pts), lw=w, color=c, ls=ls,
                solid_capstyle=cap, solid_joinstyle="miter", zorder=z)

    def rect(x, y, w, h, fc="white", ec=BLK, lw=0.85, ls="-", hatch=None, z=2):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                      linewidth=lw, linestyle=ls, hatch=hatch, zorder=z)
        ax.add_patch(p)
        return p

    def rrect(x, y, w, h, rad=3.0, fc="white", ec=BLK, lw=0.9, ls="-", z=4):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0,rounding_size={rad}",
                           facecolor=fc, edgecolor=ec, linewidth=lw,
                           linestyle=ls, zorder=z)
        ax.add_patch(p)
        return p

    def txt(x, y, s, sz=7.5, c=BLK, align="center", va="center",
            bold=False, italic=False, rot=0, z=12):
        ax.text(x, y, s, ha=align, va=va, fontsize=sz, color=c,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal",
                rotation=rot, zorder=z)

    def arrow_head(x, y, direction, c=BLK, size=4.6, z=8):
        u = np.array({"r": (1, 0), "l": (-1, 0), "u": (0, -1), "d": (0, 1)}[direction])
        v = np.array([-u[1], u[0]])
        a = np.array([x, y], dtype=float)
        pts = [a + u * size * 0.62,
               a - u * size * 0.45 + v * size * 0.38,
               a - u * size * 0.45 - v * size * 0.38]
        ax.add_patch(Polygon(pts, closed=True, facecolor=c, edgecolor="none", zorder=z))

    def sensor_node(x, y, ec=BLK, r=2.5, fc="white", z=10):
        ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=z))
        ax.add_patch(Circle((x, y), r * 0.42, facecolor=ec, edgecolor="none", zorder=z + 0.5))

    def draw_fintube_coil(x, y, w, h, tube_color, n_passes=6, z=4):
        """Draw realistic fin-tube heat exchanger: vertical parallel fins + serpentine tube."""
        rect(x, y, w, h, fc="white", ec=DARK, lw=0.8, z=z)
        n_fins = 7
        for k in range(1, n_fins):
            fx = x + k * w / n_fins
            poly_line([(fx, y + 0.8), (fx, y + h - 0.8)], c="#B8C4D4", w=0.5, z=z + 0.3)
        pad_y = 5.5
        ys = np.linspace(y + pad_y, y + h - pad_y, n_passes)
        dy = ys[1] - ys[0]
        r_bend = dy / 2.0
        x_left = x + 3.2
        x_right = x + w - 3.2
        for yk in ys:
            poly_line([(x_left, yk), (x_right, yk)], c=tube_color, w=1.15, z=z + 1.0, cap="round")
        for i in range(n_passes - 1):
            ym = 0.5 * (ys[i] + ys[i + 1])
            if i % 2 == 0:
                arc = Arc((x_right, ym), 2 * r_bend, dy, angle=0, theta1=-90, theta2=90,
                          color=tube_color, lw=1.15, zorder=z + 1.0)
            else:
                arc = Arc((x_left, ym), 2 * r_bend, dy, angle=0, theta1=90, theta2=270,
                          color=tube_color, lw=1.15, zorder=z + 1.0)
            ax.add_patch(arc)
        return (x_left, ys[0]), (x_left if (n_passes - 1) % 2 == 0 else x_right, ys[-1])

    def draw_iso_compressor(cx, cy, r=11.5, z=6):
        """Standard ISO 14617 / ASHRAE compressor symbol: circle + converging tangent chords."""
        ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=BLK, lw=1.05, zorder=z))
        ang_in = np.deg2rad(62)
        ang_out = np.deg2rad(22)
        p_tr = (cx + r * np.cos(ang_in), cy - r * np.sin(ang_in))
        p_br = (cx + r * np.cos(ang_in), cy + r * np.sin(ang_in))
        p_tl = (cx - r * np.cos(ang_out), cy - r * np.sin(ang_out))
        p_bl = (cx - r * np.cos(ang_out), cy + r * np.sin(ang_out))
        poly_line([p_tr, p_tl], c=BLK, w=0.85, z=z + 1)
        poly_line([p_br, p_bl], c=BLK, w=0.85, z=z + 1)

    def draw_4way_valve(cx, cy, w=44.0, h=20.0, z=6):
        """Standard HVAC 4-way reversing valve showing internal defrost routing."""
        x0, y0 = cx - w / 2, cy - h / 2
        rrect(x0, y0, w, h, rad=3.5, fc="white", ec=BLK, lw=1.0, z=z)
        p_tl = (cx - 11, y0)
        p_tr = (cx + 11, y0)
        p_bl = (cx - 11, y0 + h)
        p_br = (cx + 11, y0 + h)
        path_hot = MplPath(
            [p_bl, (cx - 5.5, cy + 3), (cx - 5.5, cy - 3), p_tl],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        ax.add_patch(PathPatch(path_hot, facecolor="none", edgecolor=HOT, lw=1.25, zorder=z + 1))
        arrow_head(cx - 7.1, cy - 0.5, "u", HOT, 3.0, z=z + 2)

        path_cold = MplPath(
            [p_tr, (cx + 5.5, cy - 3), (cx + 5.5, cy + 3), p_br],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
        )
        ax.add_patch(PathPatch(path_cold, facecolor="none", edgecolor=COLD, lw=1.25, zorder=z + 1))
        arrow_head(cx + 7.1, cy + 0.5, "d", COLD, 3.0, z=z + 2)

        for px, py, pc in [(p_tl[0], p_tl[1], HOT), (p_bl[0], p_bl[1], HOT),
                           (p_tr[0], p_tr[1], COLD), (p_br[0], p_br[1], COLD)]:
            ax.add_patch(Circle((px, py), 1.3, facecolor=pc, edgecolor="none", zorder=z + 2))
        return p_tl, p_tr, p_bl, p_br

    def draw_eev(cx, cy, z=6):
        """Standard bi-directional electronic expansion valve (EXV) with actuator head."""
        dx, dy = 8.5, 5.2
        ax.add_patch(Polygon([(cx - dx, cy - dy), (cx, cy), (cx - dx, cy + dy)],
                             closed=True, facecolor="white", edgecolor=BLK, lw=0.95, zorder=z))
        ax.add_patch(Polygon([(cx + dx, cy - dy), (cx, cy), (cx + dx, cy + dy)],
                             closed=True, facecolor="white", edgecolor=BLK, lw=0.95, zorder=z))
        poly_line([(cx, cy), (cx, cy - 8.5)], c=BLK, w=0.85, z=z)
        rect(cx - 5.0, cy - 13.0, 10.0, 4.8, fc="white", ec=BLK, lw=0.8, z=z + 1)

    def draw_impeller_fan(cx, cy, r=12.5, z=6):
        """Standard HVAC blower impeller symbol (circle + hub + 4 curved blades)."""
        ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=BLK, lw=1.0, zorder=z))
        for k in range(4):
            a0 = k * np.pi / 2 + np.pi / 8
            a1 = a0 + 0.55
            p0 = (cx + 2.2 * np.cos(a0), cy + 2.2 * np.sin(a0))
            pc = (cx + 0.65 * r * np.cos(a0 + 0.45), cy + 0.65 * r * np.sin(a0 + 0.45))
            p1 = (cx + 0.88 * r * np.cos(a1), cy + 0.88 * r * np.sin(a1))
            p2 = (cx + 0.88 * r * np.cos(a0 - 0.08), cy + 0.88 * r * np.sin(a0 - 0.08))
            blade = MplPath(
                [p0, pc, p1, p2, p0],
                [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY],
            )
            ax.add_patch(PathPatch(blade, facecolor="#E2E8F0", edgecolor=BLK, lw=0.65, zorder=z + 0.6))
        ax.add_patch(Circle((cx, cy), 2.5, facecolor="white", edgecolor=BLK, lw=0.8, zorder=z + 1.2))

    def draw_heater_bank(cx, cy, w=17.0, h=48.0, z=5):
        """Compact duct electric resistance heater bank."""
        x0, y0 = cx - w / 2, cy - h / 2
        rect(x0 + 1, y0, w - 2, 2.5, fc="#CBD5E1", ec=DARK, lw=0.6, z=z)
        rect(x0 + 1, y0 + h - 2.5, w - 2, 2.5, fc="#CBD5E1", ec=DARK, lw=0.6, z=z)
        n_z = 9
        ys = np.linspace(y0 + 3.0, y0 + h - 3.0, n_z)
        pts = [(cx, y0 + 2.5)]
        for i, yk in enumerate(ys):
            px = (x0 + 2.5) if (i % 2 == 0) else (x0 + w - 2.5)
            pts.append((px, yk))
        pts.append((cx, y0 + h - 2.5))
        poly_line(pts, c=HEATR, w=1.1, z=z + 1, cap="round")

    # =========================================================================
    # PANEL (a): REVERSE-CYCLE DEFROST INSTRUMENTATION (y = 0 .. 196)
    # =========================================================================
    txt(6, 10, "(a) Reverse-cycle defrost instrumentation", 8.8, BLK, "left", bold=True)

    # Borderless technical legend along top right
    lx_base = 278
    poly_line([(lx_base, 10), (lx_base + 14, 10)], HOT, 1.35, z=5)
    arrow_head(lx_base + 14.5, 10, "r", HOT, 3.8, z=6)
    txt(lx_base + 19, 10, "Hot ref.", 7.0, DARK, "left")

    poly_line([(lx_base + 57, 10), (lx_base + 71, 10)], COLD, 1.35, z=5)
    arrow_head(lx_base + 71.5, 10, "r", COLD, 3.8, z=6)
    txt(lx_base + 76, 10, "Cold ref.", 7.0, DARK, "left")

    poly_line([(lx_base + 118, 10), (lx_base + 132, 10)], BLK, 0.95, z=5)
    arrow_head(lx_base + 132.5, 10, "r", BLK, 3.8, z=6)
    txt(lx_base + 137, 10, "Airflow", 7.0, DARK, "left")

    sensor_node(lx_base + 178, 10, ec=BLK, r=2.3, z=6)
    txt(lx_base + 184, 10, "Sensor", 7.0, DARK, "left")

    # Clean dashed datalogger boundaries with generous 22 pt gutter for clock-offset mark
    rect(8, 22, 188, 174, fc="none", ec="#888888", lw=0.7, ls=(0, (4, 2.5)), z=0)
    txt(14, 30.5, "Outdoor unit (RECORD_y)", 7.2, GREY, "left", bold=True)

    rect(218, 22, 314, 174, fc="none", ec="#888888", lw=0.7, ls=(0, (4, 2.5)), z=0)
    txt(224, 30.5, "Indoor air handler (RECORD_x)", 7.2, GREY, "left", bold=True)

    # --- OUTDOOR UNIT COMPONENTS ---
    oc_top, oc_bot = draw_fintube_coil(34, 64, 28, 58, HOT, n_passes=6, z=4)
    rect(25.5, 65, 7.0, 56, fc=FROST, ec="#60A5FA", lw=0.65, hatch="////", z=3)
    txt(19.5, 93, "Frost", 6.6, COLD, rot=90)
    # Place label cleanly right of top vertical pipe (oc_top[0] = 37.2)
    txt(42.5, 56.5, "Outdoor coil", 7.1, BLK, "left")

    # EXV (cx=138, cy=48)
    draw_eev(138, 48, z=6)
    txt(138, 62.5, "EXV", 7.0, BLK)

    # 4-way reversing valve (cx=138, cy=130)
    v_tl, v_tr, v_bl, v_br = draw_4way_valve(138, 130, w=44, h=20, z=6)
    txt(112, 129, "4-way\nvalve", 6.6, DARK, "right")
    txt(112, 144.5, "($t_V$ unmetered)", 6.3, GREY, "right", italic=True)

    # ISO compressor (cx=138, cy=171)
    draw_iso_compressor(138, 171, r=11.5, z=6)
    txt(138, 189.5, "Compressor ($P_{\\mathrm{ODU}},\\ f_{\\mathrm{inv}}$)", 6.9, BLK)

    # --- INDOOR AIR HANDLER DUCT & COMPONENTS ---
    duct_pts = [
        (225, 82), (254, 82), (264, 72), (466, 72), (476, 82), (524, 82),
        (524, 126), (476, 126), (466, 136), (264, 136), (254, 126), (225, 126),
    ]
    ax.add_patch(Polygon(duct_pts, closed=True, facecolor=DUCT, edgecolor="none", zorder=1))
    poly_line(duct_pts[:6], c=BLK, w=1.0, z=4)
    poly_line(duct_pts[6:], c=BLK, w=1.0, z=4)

    # Return airflow arrows & return T/RH sensor
    poly_line([(227, 97), (251, 97)], BLK, 0.85, z=5)
    arrow_head(252, 97, "r", BLK, 3.8, z=6)
    poly_line([(227, 111), (251, 111)], BLK, 0.85, z=5)
    arrow_head(252, 111, "r", BLK, 3.8, z=6)
    txt(238, 74, "Return", 7.0, DARK)
    sensor_node(240, 104, ec=BLK, r=2.3, z=9)
    poly_line([(240, 106.5), (240, 146)], GREY, 0.55, z=4)
    txt(240, 154, "$T_{\\mathrm{ret}},\\ \\mathrm{RH}_{\\mathrm{ret}}$", 7.0, BLK)

    # Fin-tube indoor coil (x=271..299, y=76..132)
    ic_top, ic_bot = draw_fintube_coil(271, 76, 28, 56, COLD, n_passes=6, z=4)
    # Place label cleanly right of vertical pipe (ic_top[0] = 274.2)
    txt(279, 55.5, "Indoor", 7.1, BLK, "left")
    txt(279, 64.0, "coil", 7.1, BLK, "left")
    # Indoor refrigerant-line thermocouples (Sites 01–02)
    sensor_node(299, 104, ec=COLD, r=2.4, z=10)
    sensor_node(293, 132, ec=COLD, r=2.4, z=10)
    poly_line([(299, 106.5), (307, 154), (313, 154)], COLD, 0.55, z=4)
    poly_line([(293, 134.5), (307, 154)], COLD, 0.55, z=4)
    txt(316, 154, "$T_{\\mathrm{ref,in,mid}},\\ T_{\\mathrm{ref,in,out}}$ (Sites 01\u201302)", 6.8, COLD, "left")

    # Blower impeller (cx=335, cy=104) — main name on top, variables below!
    poly_line([(304, 104), (317, 104)], BLK, 0.85, z=5)
    arrow_head(318, 104, "r", BLK, 3.8, z=6)
    draw_impeller_fan(335, 104, r=12.5, z=6)
    txt(335, 55.5, "Blower", 7.1, BLK)
    txt(335, 64.5, "($P_F,\\ \\dot{m}$)", 6.6, DARK)

    # Electric resistance heater bank (cx=382, cy=104)
    poly_line([(352, 104), (366, 104)], BLK, 0.85, z=5)
    arrow_head(367, 104, "r", BLK, 3.8, z=6)
    draw_heater_bank(382, 104, w=17, h=48, z=5)
    txt(382, 55.5, "Resistance", 7.1, BLK)
    txt(382, 64.5, "($P_I,\\ a_i$)", 6.6, DARK)

    # Subtle airflow streamlines from heater to thermocouple rake
    for yy in (88, 104, 120):
        poly_line([(397, yy), (417, yy)], GREY, 0.65, ls=(0, (3, 2)), z=4)
        arrow_head(418, yy, "r", GREY, 3.2, z=5)

    # 3-thermocouple vertical rake (x=427)
    poly_line([(427, 76), (427, 132)], "#94A3B8", 0.6, ls="-", z=4)
    for yy, lbl in [(88, "$T_{\\mathrm{sup},1}$"),
                    (104, "$T_{\\mathrm{sup},2}$"),
                    (120, "$T_{\\mathrm{sup},3}$")]:
        sensor_node(427, yy, ec=DARK, r=2.3, z=10)
        poly_line([(429.5, yy), (437, yy)], GREY, 0.5, z=5)
        txt(439.5, yy, lbl, 6.9, BLK, "left")
    txt(438, 55.5, "Probe grid", 7.1, BLK)
    txt(438, 64.5, "(3 thermocouples)", 6.4, DARK)

    # Downstream sheathed RH/T probe (x=492)
    poly_line([(492, 82), (492, 106)], DARK, 1.4, z=6)
    rect(488.5, 76, 7.0, 6.0, fc="#E2E8F0", ec=DARK, lw=0.7, z=7)
    sensor_node(492, 106, ec=DARK, r=2.0, z=9)
    poly_line([(492, 108.5), (492, 146)], GREY, 0.55, z=4)
    txt(492, 154, "$T_{\\mathrm{sup,RH}}$ (RH probe)", 6.8, DARK)

    # Supply outlet arrows
    poly_line([(503, 97), (522, 97)], BLK, 0.85, z=5)
    arrow_head(523, 97, "r", BLK, 3.8, z=6)
    poly_line([(503, 111), (522, 111)], BLK, 0.85, z=5)
    arrow_head(523, 111, "r", BLK, 3.8, z=6)
    txt(510, 74, "Supply", 7.0, DARK)

    # --- REFRIGERANT PIPING CONNECTIONS ---
    # 1. Compressor discharge -> 4-way valve bottom-left (HOT)
    poly_line([(126.5, 171), (114, 171), (114, 152), (v_bl[0], 152), v_bl], HOT, 1.35, z=3)
    arrow_head(114, 161, "u", HOT, 4.2, z=7)

    # 2. 4-way valve top-left -> Outdoor coil bottom header (HOT)
    poly_line([v_tl, (v_tl[0], 116.5), (84, 116.5), (84, oc_bot[1]), oc_bot], HOT, 1.35, z=3)
    arrow_head(106, 116.5, "l", HOT, 4.2, z=7)
    sensor_node(92, 116.5, ec=HOT, r=2.4, z=10)
    poly_line([(92, 114), (92, 97)], HOT, 0.55, z=4)
    txt(92, 90, "$T_{\\mathrm{ref,out}}$", 7.0, HOT, bold=True)

    # 3. Outdoor coil top header -> EXV (HOT)
    poly_line([oc_top, (oc_top[0], 48), (129.5, 48)], HOT, 1.35, z=3)
    arrow_head(90, 48, "r", HOT, 4.2, z=7)

    # 4. EXV -> Indoor coil top header (COLD)
    poly_line([(146.5, 48), (ic_top[0], 48), ic_top], COLD, 1.35, z=3)
    arrow_head(230, 48, "r", COLD, 4.2, z=7)

    # 5. Indoor coil bottom header -> 4-way valve top-right (COLD)
    poly_line([ic_bot, (ic_bot[0], 171), (182, 171), (182, 110), (v_tr[0], 110), v_tr], COLD, 1.35, z=3)
    arrow_head(230, 171, "l", COLD, 4.2, z=7)

    # 6. 4-way valve bottom-right -> Compressor suction (COLD)
    poly_line([v_br, (v_br[0], 152), (164, 152), (164, 171), (149.5, 171)], COLD, 1.35, z=3)
    arrow_head(164, 162, "d", COLD, 4.2, z=7)

    # Clean double-headed clock-offset indicator centered in the 22 pt gutter (x=196..218)
    poly_line([(199, 188), (215, 188)], GREY, 0.7, z=4)
    arrow_head(198.5, 188, "l", GREY, 2.8, z=5)
    arrow_head(215.5, 188, "r", GREY, 2.8, z=5)
    txt(207, 181, "$\\Delta t_{\\mathrm{clk}}$", 6.5, GREY, italic=True)

    # =========================================================================
    # PANEL (b): SYNCHRONIZED TIMING DIAGRAM & INTEGRATION WINDOWS (y = 205..324)
    # =========================================================================
    txt(6, 211, "(b) Defrost timing benchmarks and 10-min integration windows", 8.8, BLK, "left", bold=True)

    # Generously spaced vertical anchors so ALL 3 top labels have crisp whitespace!
    x_left  = 98
    x_right = 524
    x_tV    = 226   # unobserved four-way valve shift
    x_tT    = 274   # outdoor refrigerant-line proxy
    x_tL    = 324   # DOE mode-6 label onset
    x_end   = 416   # mode-6 exit (illustrative)
    w_10m   = 152   # 10-min integration window width
    gap_30  = 11    # >= 30 s strict causal gap

    y_tr_top = 230
    y_tr_bot = 259
    y_ax_bot = 316
    poly_line([(x_tV, y_tr_top - 2), (x_tV, y_ax_bot)], GREY, 0.75, ls=(0, (1.5, 2.0)), z=2)
    poly_line([(x_tT, y_tr_top - 2), (x_tT, y_ax_bot)], HOT,  0.85, ls=(0, (4, 2.0)),   z=2)
    poly_line([(x_tL, y_tr_top - 2), (x_tL, y_ax_bot)], BLK,  0.90, ls="-",             z=2)

    # Clean non-overlapping top labels
    txt(x_tV - 3, y_tr_top - 8, "$t_V$ (unobserved)", 6.7, GREY, "right", italic=True)
    txt(x_tT,     y_tr_top - 8, "$t_T$ (proxy)",      6.8, HOT,  "center", bold=True)
    txt(x_tL + 3, y_tr_top - 8, "$t_L$ (mode 6)",     6.8, BLK,  "left",   bold=True)

    # --- Mini schematic trace strip (y = 230 .. 259) ---
    txt(x_left - 8, 244.5, "Field signals\n(schematic)", 6.9, DARK, "right")
    poly_line([(x_left, y_tr_bot), (x_right, y_tr_bot)], LGREY, 0.6, z=1)
    # Schematic outdoor line temperature curve dropping after t_V, crossing threshold at t_T
    tx = np.array([x_left, x_tV - 8, x_tV, x_tV + 16, x_tT, x_tT + 22, x_tL, x_end - 6, x_end + 20, x_end + 52, x_right - 10])
    ty = np.array([234.5,  234.5,    235,  237.5,     242,  251,       255,  256,       245,        236,        235])
    poly_line(list(zip(tx, ty)), COLD, 1.15, z=5, cap="round")
    txt(x_left + 3, 229.5, "$T_{\\mathrm{ref,out}}$", 6.7, COLD, "left")

    # Schematic DOE mode-6 binary step rising at t_L and falling at t_end
    mx = [x_left, x_tL, x_tL, x_end, x_end, x_right - 10]
    my = [258,    258,  246,  246,   258,   258]
    poly_line(list(zip(mx, my)), DARK, 0.9, ls="--", z=4)
    # Place "Mode 6" cleanly above its own flat plateau (zero overlap with blue curve!)
    txt(0.5 * (x_tL + x_end), 241.0, "Mode 6", 6.6, DARK, "center")

    # --- Track 1: Mode-label reference (y = 268 .. 283) ---
    y1, bh = 268, 15
    txt(x_left - 8, y1 + bh / 2, "Mode-label\nreference", 7.1, BLK, "right", bold=True)
    x_cL = x_tL - gap_30
    rect(x_left + 16, y1, x_cL - (x_left + 16), bh, fc=HIST, ec=COLD, lw=0.8, z=4)
    txt(0.5 * (x_left + 16 + x_cL), y1 + bh / 2, "Causal history ($t \\leq c$)", 6.9, COLD)
    poly_line([(x_cL, y1 + bh / 2), (x_tL, y1 + bh / 2)], GREY, 0.75, ls=":", z=4)
    txt(x_cL - 2, y1 - 3.6, "$c$", 6.8, COLD, "right", italic=True)
    rect(x_tL, y1, w_10m, bh, fc=TARG, ec=BLK, lw=0.9, z=4)
    txt(x_tL + w_10m / 2, y1 + bh / 2, "$Y_L,\\ G_L$  (10-min target)", 7.0, BLK)
    txt(x_tL + w_10m, y1 - 3.6, "$t_L + 600$ s", 6.6, DARK)

    # --- Track 2: Outdoor-proxy reference (y = 293 .. 308) ---
    y2 = 293
    txt(x_left - 8, y2 + bh / 2, "Outdoor-proxy\nreference", 7.1, BLK, "right", bold=True)
    x_cT = x_tT - gap_30
    rect(x_left + 16, y2, x_cT - (x_left + 16), bh, fc=HIST, ec=COLD, lw=0.8, z=4)
    txt(0.5 * (x_left + 16 + x_cT), y2 + bh / 2, "Causal history ($t \\leq c$)", 6.9, COLD)
    poly_line([(x_cT, y2 + bh / 2), (x_tT, y2 + bh / 2)], GREY, 0.75, ls=":", z=4)
    txt(x_cT - 2, y2 - 3.6, "$c$", 6.8, COLD, "right", italic=True)
    rect(x_tT, y2, w_10m, bh, fc="#FEF2F2", ec=HOT, lw=0.9, z=4)
    txt(x_tT + w_10m / 2, y2 + bh / 2, "$Y_T,\\ G_T$  (shifted 10-min target)", 7.0, HOT)
    txt(x_tT + w_10m, y2 - 3.6, "$t_T + 600$ s", 6.6, HOT)

    # Clean engineering time axis along bottom
    poly_line([(x_left, y_ax_bot), (x_right, y_ax_bot)], DARK, 0.85, z=5)
    arrow_head(x_right + 1, y_ax_bot, "r", DARK, 4.0, z=6)
    txt(x_right - 4, y_ax_bot + 7, "Time (30 s grid; gap $t_j - c \\geq 30$ s)", 6.6, GREY, "right")

    fig.savefig(OUT / "Fig1_schematic.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig1_schematic.png", dpi=450, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved Fig1_schematic.{pdf,png}")


if __name__ == "__main__":
    draw()
