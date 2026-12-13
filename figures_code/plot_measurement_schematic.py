"""Figure 1 for IJR manuscript: Classic Visio/TikZ engineering schematic of
(a) reverse-cycle defrost instrumentation, three-thermocouple supply stratification,
    indoor/outdoor refrigerant thermocouples, and dual dataloggers (RECORD_x vs RECORD_y);
(b) timing boundary definitions (unobservable t_V, outdoor thermal proxy t_T,
    DOE mode-6 label t_L, strict zero-overlap cutoff c, and 10-min forecast horizon).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

OUT = Path(__file__).parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLK  = "#000000"
GREY = "#555555"
LGRY = "#F2F4F7"
HOT  = "#C00000"
COLD = "#0055A4"
GRN  = "#1B6E3A"
AMB  = "#B45309"

W, H = 540, 356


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

    def line(pts, c=BLK, w=0.9, ls="-", z=2):
        ax.plot(*zip(*pts), lw=w, color=c, ls=ls,
                solid_capstyle="butt", solid_joinstyle="miter", zorder=z)

    def rect(x, y, w, h, fc="white", ec=BLK, lw=0.85, ls="-", hatch=None, z=1):
        p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                      linewidth=lw, linestyle=ls, hatch=hatch, zorder=z)
        ax.add_patch(p)
        return p

    def txt(x, y, s, sz=7.8, c=BLK, align="center", bold=False, italic=False, **kw):
        ax.text(x, y, s, ha=align, va="center", fontsize=sz, color=c,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal", zorder=10, **kw)

    def disc(x, y, r, fc="white", ec=BLK, lw=0.9, z=5):
        ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))

    def poly(points, fc="white", ec=BLK, w=0.9, z=5):
        ax.add_patch(Polygon(points, closed=True, facecolor=fc, edgecolor=ec, linewidth=w, zorder=z))

    def tip(x, y, d, c=BLK, size=4.8, z=8):
        u = np.array({"r": (1, 0), "l": (-1, 0), "u": (0, -1), "d": (0, 1)}[d])
        v = np.array([-u[1], u[0]])
        a = np.array([x, y])
        poly([a + u * size * 0.58,
              a - u * size * 0.48 + v * size * 0.44,
              a - u * size * 0.48 - v * size * 0.44], fc=c, ec="none", w=0, z=z)

    # =========================================================================
    # PANEL (a): Instrumentation, spatial stratification & dual-logger boundary
    # =========================================================================
    txt(6, 11, "(a) Measurements during reverse-cycle defrost", 9.0, BLK, "left", bold=True)

    # Compact legend
    rect(340, 2, 194, 17, fc="white", ec=BLK, lw=0.6, z=2)
    for lx, lc, ltxt in [(346, HOT, "Hot ref."), (408, COLD, "Cold ref."), (474, BLK, "Airflow")]:
        line([(lx, 10.5), (lx + 13, 10.5)], lc, 1.35 if lc != BLK else 0.95, z=4)
        tip(lx + 14.5, 10.5, "r", lc, 4.0, z=5)
        txt(lx + 19, 10.5, ltxt, 7.2, BLK, "left")

    # Outdoor logger boundary box (RECORD_y)
    rect(8, 25, 198, 212, fc="none", ec=GREY, lw=0.75, ls="--", z=0)
    txt(14, 34, "Outdoor datalogger (RECORD_y)", 7.4, GREY, "left", bold=True)

    # Indoor logger boundary box (RECORD_x)
    rect(214, 25, 320, 212, fc="none", ec=GREY, lw=0.75, ls="--", z=0)
    txt(220, 34, "Indoor datalogger (RECORD_x): potential inter-logger clock offset", 7.4, GREY, "left", bold=True)

    # Refrigerant loop
    # Compressor at (136, 206)
    disc(136, 206, 11, "white", BLK, 1.0, z=6)
    poly([(142, 200), (128, 206), (142, 212)], "white", BLK, 0.8, z=7)
    txt(136, 226, "Compressor ($P_{\\mathrm{ODU}}$, $f_{\\mathrm{inv}}$)", 7.2, BLK)

    # 4-way valve box at (114, 152, 44, 18)
    rect(114, 152, 44, 18, "white", BLK, 0.9, z=5)
    txt(136, 161, "4-way valve", 6.8, BLK)
    txt(54, 166, "(unmetered $t_V$)", 6.8, HOT, italic=True)

    # Outdoor coil at (34, 72, 24, 52)
    rect(34, 72, 24, 52, "white", HOT, 1.0, z=4)
    for k in range(5):
        yk = 78 + k * 9.5
        line([(36, yk), (56, yk)], HOT, 0.75, z=5)
    # Frost strip
    rect(24, 74, 8, 48, "white", COLD, 0.7, hatch="////", z=4)
    txt(73, 62, "Outdoor coil", 7.4, BLK)
    txt(18, 98, "Frost", 6.6, COLD, align="center", rotation=90)

    # Expansion valve at (134, 48)
    poly([(124, 42), (134, 48), (124, 54)], "white", BLK, 0.85, z=6)
    poly([(144, 42), (134, 48), (144, 54)], "white", BLK, 0.85, z=6)
    txt(134, 62, "Expansion", 7.0, BLK)

    # Refrigerant lines
    # Comp -> Valve -> Outdoor coil (HOT)
    line([(125, 206), (92, 206), (92, 161), (114, 161)], HOT, 1.35, z=3)
    tip(92, 183, "u", HOT)
    line([(126, 152), (126, 138), (46, 138), (46, 124)], HOT, 1.35, z=3)
    tip(61, 138, "l", HOT)
    # Outdoor coil -> Expansion (HOT)
    line([(46, 72), (46, 48), (124, 48)], HOT, 1.35, z=3)
    tip(84, 48, "r", HOT)
    # Outdoor refrigerant thermocouple T_ref_outdoor_clg_out on line near valve/coil
    disc(82, 138, 3.0, HOT, BLK, 0.7, z=8)
    txt(98, 128, "$T_{\\mathrm{ref,out}}$ (proxy)", 6.9, HOT, "center", bold=True)

    # Expansion -> Indoor coil (COLD)
    line([(144, 48), (274, 48), (274, 72)], COLD, 1.35, z=3)
    tip(226, 48, "r", COLD)
    # Indoor coil -> Valve -> Comp (COLD)
    line([(274, 124), (274, 161), (158, 161)], COLD, 1.35, z=3)
    tip(216, 161, "l", COLD)
    line([(146, 170), (146, 184), (176, 184), (176, 206), (147, 206)], COLD, 1.35, z=3)
    tip(176, 195, "d", COLD)

    # Indoor air handler duct (x=222..524, y=68..128)
    rect(222, 68, 302, 60, LGRY, BLK, 0.9, z=1)
    # Return arrow & sensor
    line([(226, 98), (254, 98)], BLK, 1.0, z=4)
    tip(255, 98, "r", BLK)
    txt(239, 86, "Return", 7.2, BLK)
    txt(239, 111, "$T_{\\mathrm{ret}}, \\mathrm{RH}_{\\mathrm{ret}}$", 7.0, BLK)

    # Indoor coil inside duct
    rect(262, 74, 24, 48, "white", COLD, 1.0, z=4)
    for k in range(5):
        yk = 79 + k * 9.0
        line([(264, yk), (284, yk)], COLD, 0.75, z=5)
    txt(269, 59, "Indoor coil", 7.2, BLK, "right")
    # Indoor coil thermocouples (Sites 01 & 02)
    disc(274, 98, 2.8, COLD, BLK, 0.7, z=8)
    disc(274, 122, 2.8, COLD, BLK, 0.7, z=8)
    txt(290, 141, "$T_{\\mathrm{ref,mid}}, T_{\\mathrm{ref,out,in}}$ (Sites 01–02)", 6.9, COLD, "left", bold=True)
    line([(287, 139), (276, 124)], COLD, 0.65, ":", z=7)

    # Blower
    disc(316, 98, 12.5, "white", BLK, 0.95, z=5)
    txt(316, 98, "Fan", 7.0, BLK)
    txt(316, 56, "Blower ($P_F, \\dot{m}$)", 6.9, BLK)
    line([(290, 98), (301, 98)], BLK, 0.95, z=4)
    tip(302, 98, "r", BLK)

    # Electric resistance heater strips
    line([(330, 98), (352, 98)], BLK, 0.95, z=4)
    tip(353, 98, "r", BLK)
    pts_zig = [(358, 98), (362, 84), (368, 112), (374, 84), (380, 112), (386, 84), (392, 112), (396, 98)]
    line(pts_zig, AMB, 1.35, z=5)
    txt(382, 56, "Resistance strips ($a_i$)", 6.9, AMB, bold=True)

    # Stratified supply duct arrows & 3 thermocouples + sluggish RH sensor
    line([(400, 82), (434, 82)], COLD, 0.9, "--", z=4)
    line([(400, 98), (434, 98)], AMB, 0.9, "--", z=4)
    line([(400, 114), (434, 114)], HOT, 0.9, "--", z=4)
    txt(418, 137, "Possible stratification", 6.8, AMB, italic=True)

    # Three supply thermocouples (T1, T2, T3)
    for py, pc, lbl in [(80, COLD, "$T_{\\mathrm{sup},1}$"), (98, AMB, "$T_{\\mathrm{sup},2}$"), (116, HOT, "$T_{\\mathrm{sup},3}$")]:
        disc(442, py, 2.7, pc, BLK, 0.7, z=8)
        txt(458, py, lbl, 7.0, BLK, "left")
    txt(462, 52, "3 thermocouples", 7.0, BLK, bold=True)
    txt(462, 61, "(spread 2.15–15.35 K)", 6.4, GREY)

    # Independent sluggish DB_supply_RH sensor downstream
    rect(495, 92, 10, 12, "white", GRN, 0.9, z=6)
    txt(500, 98, "RH", 5.8, GRN, bold=True)
    txt(502, 117, "$T_{\\mathrm{sup,RH}}$", 6.9, GRN, bold=True)
    txt(502, 125, "(lagged)", 6.4, GRN, italic=True)
    line([(509, 98), (522, 98)], BLK, 1.0, z=4)
    tip(523, 98, "r", BLK)


    line([(228,166),(520,166)],GREY,.55)
    txt(231,179,r"Probe correction (kW)     $q_i^{(S)}=q_i+\dot m_i c_{p,i}\,(\bar T_{\mathrm{sup},i}^{(S)}-\bar T_{\mathrm{sup},i})/1000$",8,BLK,"left")
    txt(231,199,r"Energy (kJ)     $E_S=\Delta t\sum_i q_i^{(S)}$       $A_\tau=\Delta t\sum_i\tilde a_{\tau,i}$",8,BLK,"left")
    txt(231,220,r"Masking criterion      $0\leq E_S < A_\tau$",8.5,COLD,"left",bold=True)

    txt(6,256,"(b) Which samples enter the ten-minute target?",9,BLK,"left",bold=True)
    txt(530,256,"Illustrative timing, not to scale",7,GREY,"right",italic=True)
    for y,x,j,label in [(287,286,'L','Mode label'),(327,222,'T','Outdoor proxy')]:
        txt(11,y,label,8,BLK,'left',bold=True)
        rect(89,y-8,x-107,16,'#E5EFF9',COLD,.65)
        txt((71+x)/2,y,'History',7.6,COLD)
        line([(x-18,y),(x,y)],GREY,.75,':')
        txt(x-20,y-14,'$c$',7,COLD)
        rect(x,y-8,220,16,'#E6F2EC',GRN,.65)
        txt(x+110,y,'$Y_'+j+',\\ G_'+j+'$',8,GRN)
        for xx,lab in [(x,'$t_'+j+'$'),(x+220,'$t_'+j+'+600$ s')]:
            line([(xx,y-10),(xx,y+10)],BLK,.7)
            txt(xx,y-15,lab,7.5,BLK)
    txt(89,348,r"Each history ends at $c$, at least one 30 s sample before its target. Valve actuation time is unknown.",7.3,GREY,'left')

    fig.savefig(OUT / "Fig1_schematic.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Fig1_schematic.png", dpi=450, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved Fig1_schematic.{pdf,png}")


if __name__ == "__main__":
    draw()
