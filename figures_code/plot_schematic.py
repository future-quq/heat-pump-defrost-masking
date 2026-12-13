"""Vector schematic for the manuscript only. Dimensions are in printer's points."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as Curve
from matplotlib.transforms import Affine2D

OUT = Path(__file__).parent / "figures"
INK, MUTED, RULE = "#172f43", "#476071", "#b9cbd5"
HOT, COLD, AIR, AUX = "#bd4b2d", "#13689e", "#4c6475", "#087668"
W, H = 520, 367
# Port names are ordered in the direction of flow in defrost. The valve has
# two independent passages. The discharge and suction lines never meet.
ROUTES = [
    ("compressor", "valve_discharge", HOT, [(126,201),(92,201),(92,157),(115,157)]),
    ("valve_discharge", "valve_outdoor", HOT, [(115,157),(126,157),(126,146)]),
    ("valve_outdoor", "outdoor_coil", HOT, [(126,146),(126,137),(46,137),(46,122)]),
    ("outdoor_coil", "expansion", HOT, [(46,72),(46,42),(125,42)]),
    ("expansion", "indoor_coil", COLD, [(147,42),(240,42),(240,72)]),
    ("indoor_coil", "valve_indoor", COLD, [(240,122),(240,157),(157,157)]),
    ("valve_indoor", "valve_suction", COLD, [(157,157),(146,157),(146,168)]),
    ("valve_suction", "compressor", COLD, [(146,168),(146,179),(177,179),(177,201),(146,201)]),
]

def draw():
    mpl.rcParams.update({"font.family":"Arial","mathtext.fontset":"stix",
                         "pdf.fonttype":42, "svg.fonttype":"path", "svg.hashsalt":"defrost1"})
    fig=plt.figure(figsize=(W/72,H/72), facecolor="white")
    ax=fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0), aspect="equal")
    ax.axis("off")

    def line(pts,c=INK,w=.85,ls="-",z=2):
        ax.plot(*zip(*pts),lw=w,color=c,ls=ls,solid_capstyle="round",solid_joinstyle="round",zorder=z)
    def box(x,y,w,h,fc,ec="none",lw=.7,r=0,z=1):
        if r:
            p=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",facecolor=fc,edgecolor=ec,lw=lw,zorder=z)
        else:
            p=Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,zorder=z)
        ax.add_patch(p)
    def txt(x,y,s,sz=8,c=INK,align="center",bold=False,**kw):
        ax.text(x,y,s,ha=align,va="center",fontsize=sz,color=c,
                fontweight='bold' if bold else 'normal',zorder=9,**kw)
    def disc(x,y,r,fc,ec="none",lw=.8,z=4):
        ax.add_patch(Circle((x,y),r,fc=fc,ec=ec,lw=lw,zorder=z))
    def poly(points,c,ec="none",w=.8,z=5):
        ax.add_patch(Polygon(points,closed=True,fc=c,ec=ec,lw=w,zorder=z))
    def tip(x,y,d,c,size=5):
        u=np.array({"r":(1,0),"l":(-1,0),"u":(0,-1),"d":(0,1)}[d])
        v=np.array([-u[1],u[0]])
        a=np.array([x,y])
        poly([a+u*size*.53,a-u*size*.53+v*size*.58,a-u*size*.53-v*size*.58],c,z=7)
    def heading(y,letter,title):
        txt(5,y,letter,10.8,COLD,"left",True)
        txt(24,y,title,10.6,INK,"left",True)

    heading(10,"(a)","Reverse-cycle defrost")
    for x,c,label in [(222,HOT,"High pressure"),(324,COLD,"Low pressure"),(424,AIR,"Airflow")]:
        line([(x,10),(x+18,10)],c,1.55)
        tip(x+12,10,"r",c,4.6)
        txt(x+24,10,label,7.7,MUTED,"left")
    line([(5,21),(515,21)],RULE,.6)

    # The air path represents measurement order schematically. The two
    # temperatures bracket all indoor components, including the blower.
    box(177,68,338,58,"#f2f7fa")
    for y in [68,126]:
        line([(177,y),(515,y)],"#89a6b6",1)
    for x,label in [(194,"Return"),(490,"Supply")]:
        txt(x,82,label,7.8,INK,bold=True)
        txt(x,113,r"$T_{\mathrm{ret}}$" if x<210 else r"$T_{\mathrm{sup}}$",9.8)
    for a,b in [(178,217),(264,302),(348,388),(444,510)]:
        line([(a,97),(b-2,97)],AIR,1.25)
        tip(b-3,97,"r",AIR,5.8)
    for x in (194,490):
        disc(x,97,2.3,"white",AIR,1,z=6)

    # Refrigerant side. Show the expansion device and both valve passages.
    box(115,146,42,22,"#f1f5f7",INK,1,6)
    for _,__,color,coords in ROUTES:
        line(coords,color,1.72,z=3)
    for x,y,d in [(92,178,"u"),(86,137,"l"),(81,42,"r")]:
        tip(x,y,d,HOT)
    for x,y,d in [(184,42,"r"),(240,137,"d"),(198,157,"l"),(161,201,"l")]:
        tip(x,y,d,COLD)
    for x,c in [(125,HOT),(147,COLD)]:
        poly([(x,36),(136,42),(x,48)],"white",c,1.2)
    txt(136,29.7,"Expansion device",7.7,bold=True)
    txt(8,157,"Four-way valve",7.9,INK,"left",True)
    line([(70,157),(84,157)],RULE,.65)
    # Compressor symbol with the smaller discharge end facing left.
    disc(136,201,11.2,"white",INK,1.25)
    for dy in (-1,1):
        line([(126,201+dy*3.7),(144,201+dy*7.3)],INK,1.05,z=6)
    tip(135,201,"l",INK,5.3)
    txt(8,201,"Compressor",7.9,INK,"left",True)
    line([(61,201),(84,201)],RULE,.65)
    txt(9,28.8,"Unmetered refrigerant",7.5,MUTED,"left")
    def coil(x,c,fill):
        box(x-17,72,34,50,fill,c,.8,2)
        for xx in range(x-13,x+15,4):
            line([(xx,74),(xx,120)],"#a6bac5",.53)
        pts=[(x,72),(x,76)]
        for n in range(6):
            dx=13 if n%2==0 else -13
            pts.extend([(x+dx,76+7*n),(x+dx,83+7*n)])
        pts.extend([(x,118),(x,122)])
        line(pts,"white",3.0,z=4)
        line(pts,c,1.45,z=5)
    coil(46,HOT,"#fff1e9")
    coil(240,COLD,"#e5f1fa")
    txt(54,57,"Outdoor coil",8.2,INK,"left",True)
    txt(86,91,"Heat to",7.7,HOT,"left")
    txt(86,102,"frost",7.7,HOT,"left")
    for y in [84,96,108]:
        line([(66,y),(79,y)],HOT,1)
        tip(77,y,"r",HOT,4.3)
    # Three drops of meltwater
    for x,y in [(15,95),(22,106),(13,115)]:
        disc(x,y,2.1,"#78aec7")
        poly([(x-2,y-.6),(x,y-5.6),(x+2,y-.6)],"#78aec7")
    txt(249,57,"Indoor coil",8.2,INK,"left",True)
    txt(325,57,"Blower",8.2,INK,"center",True)
    txt(415,57,"Resistance heater",8.2,INK,"center",True)
    # Curved fan blades and the resistive element share the same air stream.
    disc(325,97,18.3,"white",AIR,1.1)
    blade=Curve([(0,-1),(-5,-8),(-2,-17),(7,-14),(12,-10),(6,-4),(0,-1)],
                [Curve.MOVETO]+[Curve.CURVE4]*6)
    for ang in [0,90,180,270]:
        ax.add_patch(PathPatch(blade,fc="#57768a",lw=0,zorder=5,
                     transform=Affine2D().rotate_deg(ang).translate(325,97)+ax.transData))
    disc(325,97,3.8,INK,"white",.8,z=6)
    for y in [87,107]:
        pts=[(394,y),(398,y)]+[(400+i*4,y+(-1)**i*6) for i in range(9)]+[(434,y),(438,y)]
        line(pts,AUX,1.65)
    for x in (394,438):
        line([(x,87),(x,107)],AUX,1.3)
        disc(x,97,1.7,"white",AUX,.9)
    txt(381,36,"Indoor air handler",8.3,MUTED,bold=True)
    line([(275,36),(331,36)],RULE,.7)
    line([(431,36),(515,36)],RULE,.7)
    txt(269,143,"Sensible delivery",8,INK,"left",True)
    txt(515,143,r"$q_i=\dot m_i\,c_{p,i}\,(T_{\rm sup}-T_{\rm ret})$",10.1,INK,"right")
    txt(269,161,"Estimated heater input",8,AUX,"left",True)
    txt(515,161,r"$a_i=[P_{I,i}-P_{F,i}-P_s]_+$",10.1,AUX,"right")
    line([(269,173),(515,173)],RULE,.55)
    txt(269,186,"For nonnegative defrost energy",8,INK,"left",True)
    txt(515,186,r"$E(\mathcal{D})\geq 0$",9.4,INK,"right")
    txt(269,201,"Resistance masking",7.85,MUTED,"left")
    txt(515,201,r"$R_\tau(\mathcal{D})<0$",9.4,INK,"right")
    txt(269,215,"Brief negative delivery",7.85,MUTED,"left")
    txt(515,215,r"$q_i<0\ \mathrm{for\ some}\ i\in\mathcal{D}$",9.2,INK,"right")

    # Separate the sampling boundary from the calibration protocol.
    heading(239,"(b)","Forecast conditional on defrost onset")
    txt(515,239,"PG-Decomp",8.5,MUTED,"right",True)
    line([(5,250),(515,250)],RULE,.6)
    # History and forecast are separate windows, not a continuous axis.
    box(5,260,206,22,"#e6f1f9")
    box(215,260,300,22,"#e1f3ee")
    txt(108,271,"History   ·   120 samples",8.1,COLD,bold=True)
    txt(365,271,"Forecast   ·   20 steps of 30 s",8.1,AUX,bold=True)
    line([(213,256),(213,287)],INK,1.05)
    txt(5,292,"−60 min",7.7,MUTED,"left")
    txt(205,292,"−30 s",7.7,COLD,"right",True)
    txt(222,292,"0 s",7.7,AUX,"left",True)
    txt(515,292,"+10 min",7.7,MUTED,"right")
    txt(7,313,"Inputs",8.1,INK,"left",True)
    txt(7,327,"Weather, load, operating history",7.8,MUTED,"left")
    txt(7,340,"and equipment ratings",7.8,MUTED,"left")
    line([(149,323),(171,323)],INK,1)
    tip(169,323,"r",INK,4.9)
    txt(184,313,"Air-side synthesis",8.1,INK,"left",True)
    txt(184,329,r"$\hat q_i=b+\hat d_i+\hat f_i+\hat r_i$",10.2,INK,"left")
    txt(184,342,"Baseline, departure, fan and heater",7.5,MUTED,"left")
    line([(329,323),(351,323)],INK,1)
    tip(349,323,"r",INK,4.9)
    txt(364,313,"Energy balance",8.1,INK,"left",True)
    txt(364,329,r"$\hat Y+\hat G-\hat X=B$",10.2,INK,"left")
    txt(364,342,"Delivery, deficit and overshoot",7.5,MUTED,"left")
    line([(5,351),(515,351)],RULE,.55)
    txt(5,360,"Validation",7.8,INK,"left",True)
    txt(56,360,"Leave one site out     /     Across winters     /     Early-site calibration",7.85,MUTED,"left")
    txt(515,360,r"$K=0,\,5,\,10,\,20,\,40,\,80$",8.7,INK,"right")
    OUT.mkdir(exist_ok=True)
    for fmt in ('pdf','svg','png'):
        fig.savefig(OUT/f"Fig0_schematic.{fmt}",dpi=450,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()

