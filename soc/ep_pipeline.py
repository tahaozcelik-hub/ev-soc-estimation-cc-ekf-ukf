"""Graphical overview of the SOC-estimation study (Engineering Perspective submission).

Builds an SVG with isometric 3D symbolic icons, wraps it in HTML and rasterises it with headless Chrome
(device scale factor 4 -> ~600 dpi at 19.05 cm, the two-column text width of the journal template).

Run:  python ep_pipeline.py   ->  figures_ep/fig1_pipeline.png (+ .svg, .html)
"""
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures_ep"
OUT.mkdir(exist_ok=True)
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

W, H = 1122, 572                      # CSS px; x4 -> 4488 px = 7.5 in at ~598 dpi
FONT = "Times New Roman"
INK, INK2, MUTED = "#1d2433", "#4a5263", "#7a8294"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#d55181"
CARD_BG, CARD_EDGE = "#f8fafd", "#d3dae6"

C30, S30 = math.cos(math.radians(30)), math.sin(math.radians(30))


# ------------------------------------------------------------------------------------------- helpers
def shade(hexc, f):
    """f>0 lightens towards white, f<0 darkens towards black."""
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    if f >= 0:
        r, g, b = (round(c + (255 - c) * f) for c in (r, g, b))
    else:
        r, g, b = (round(c * (1 + f)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


class Iso:
    """Isometric projection with an origin (ox, oy) in page px and a scale s."""

    def __init__(self, ox, oy, s=1.0):
        self.ox, self.oy, self.s = ox, oy, s

    def p(self, x, y, z):
        return (self.ox + (x - y) * C30 * self.s, self.oy + (x + y) * S30 * self.s - z * self.s)

    def pts(self, seq):
        return " ".join(f"{u:.2f},{v:.2f}" for u, v in (self.p(*q) for q in seq))


def poly(points, fill, stroke="none", sw=0.6, extra=""):
    return f'<polygon points="{points}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" ' \
           f'stroke-linejoin="round" {extra}/>'


def box(iso, x, y, z, w, d, h, col, stroke=None, sw=0.5):
    """Cuboid: visible faces top, front-left (y+d), front-right (x+w)."""
    st = stroke or shade(col, -0.35)
    top = [(x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)]
    left = [(x, y + d, z), (x + w, y + d, z), (x + w, y + d, z + h), (x, y + d, z + h)]
    right = [(x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h)]
    return "".join([poly(iso.pts(left), shade(col, -0.05), st, sw),
                    poly(iso.pts(right), shade(col, -0.25), st, sw),
                    poly(iso.pts(top), shade(col, 0.32), st, sw)])


def circle3d(iso, c, r, plane="xy", n=60):
    cx, cy, cz = c
    out = []
    for k in range(n):
        t = 2 * math.pi * k / n
        a, b = r * math.cos(t), r * math.sin(t)
        q = {"xy": (cx + a, cy + b, cz), "xz": (cx + a, cy, cz + b), "yz": (cx, cy + a, cz + b)}[plane]
        out.append(iso.p(*q))
    return out


def ptxt(pts):
    return " ".join(f"{u:.2f},{v:.2f}" for u, v in pts)


def cylinder(iso, c, r, h, body_grad, cap_col, stroke):
    """Vertical cylinder standing on z=c[2]."""
    bot = circle3d(iso, c, r)
    top = circle3d(iso, (c[0], c[1], c[2] + h), r)
    xs = [u for u, _ in bot]
    il, ir = xs.index(min(xs)), xs.index(max(xs))
    # front half of the bottom ellipse = points with larger screen y between il and ir
    n = len(bot)
    seg1 = [bot[(il + k) % n] for k in range((ir - il) % n + 1)]
    seg2 = [bot[(ir + k) % n] for k in range((il - ir) % n + 1)]
    front = seg1 if sum(v for _, v in seg1) / len(seg1) > sum(v for _, v in seg2) / len(seg2) else seg2
    if front[0][0] > front[-1][0]:
        front = front[::-1]
    tl, tr = top[il], top[ir]
    side = front + [tr, tl]
    return (f'<polygon points="{ptxt(side)}" fill="url(#{body_grad})" stroke="{stroke}" stroke-width="0.6"/>'
            f'<polygon points="{ptxt(top)}" fill="{cap_col}" stroke="{stroke}" stroke-width="0.6"/>')


def text(x, y, s, size=11, weight="normal", fill=INK, anchor="start", style="normal", extra=""):
    """Minimal markup: a_{b} subscript, a^{b} superscript, *x* italic."""
    import re
    parts = re.split(r"(_\{[^}]*\}|\^\{[^}]*\}|\*[^*]+\*)", s)
    body = ""
    for prt in parts:
        if not prt:
            continue
        if prt.startswith("_{"):
            body += f'<tspan baseline-shift="sub" font-size="{size * 0.72:.1f}">{prt[2:-1]}</tspan>'
        elif prt.startswith("^{"):
            body += f'<tspan baseline-shift="super" font-size="{size * 0.72:.1f}">{prt[2:-1]}</tspan>'
        elif prt.startswith("*"):
            body += f'<tspan font-style="italic">{prt[1:-1]}</tspan>'
        else:
            body += prt.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'font-style="{style}" fill="{fill}" text-anchor="{anchor}" {extra}>{body}</text>')


def pill(x, y, s, col, w=None, size=9.5, txt_col="white"):
    w = w or (len(s) * size * 0.52 + 12)
    return (f'<rect x="{x - w / 2:.1f}" y="{y - 8:.1f}" width="{w:.1f}" height="16" rx="8" fill="{col}"/>'
            + text(x, y + 3.4, s, size, "bold", txt_col, "middle"))


def arrow(path, label=None, lx=0, ly=0, dashed=False, col=INK2):
    dash = 'stroke-dasharray="4 3"' if dashed else ""
    out = f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2" {dash} marker-end="url(#ah)"/>'
    if label:
        out += (f'<rect x="{lx - 26}" y="{ly - 9}" width="52" height="16" rx="4" fill="white" '
                f'stroke="{CARD_EDGE}" stroke-width="0.7"/>' + text(lx, ly + 3.2, label, 9.5, "normal", INK, "middle"))
    return out


# ------------------------------------------------------------------------------------------- layout
M, CW = 14, 184
GAP = (W - 2 * M - 5 * CW) / 4
X = [M + i * (CW + GAP) for i in range(5)]
Y1, H1 = 14, 262
Y2 = Y1 + H1 + 48
H2 = H - Y2 - 14


def card(x, y, w, h, num, title):
    badge = ""
    if num:
        badge = (f'<circle cx="{x + 17}" cy="{y + 17}" r="10" fill="{INK}"/>'
                 + text(x + 17, y + 21, str(num), 11.5, "bold", "white", "middle"))
    tx = x + (33 if num else 12)
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{CARD_BG}" stroke="{CARD_EDGE}" '
            f'stroke-width="1" filter="url(#sh)"/>' + badge + text(tx, y + 21.5, title, 13, "bold", INK))


def caption(x, y, lines, size=10.2, col=INK2, lh=13.2):
    return "".join(text(x, y + k * lh, ln, size, "normal", col) for k, ln in enumerate(lines))


# ------------------------------------------------------------------------------------------- icons
def icon_route(x0, y0):
    """Isometric hill block with a road ribbon and a car-less speed panel."""
    iso = Iso(x0 + 78, y0 + 44, 1.0)
    out = []
    # ground slab
    out.append(box(iso, 0, 0, -8, 120, 64, 8, "#9fbf8f", sw=0.5))
    # hill: extruded elevation profile along x
    prof = [(0, 0), (15, 2), (30, 10), (45, 26), (60, 34), (75, 34), (90, 24), (105, 8), (120, 0)]
    side = [(px, 64, 0) for px, _ in prof[::-1]] + [(px, 64, pz) for px, pz in prof]
    out.append(poly(iso.pts(side), "#6f9a5b", "#4f7a3e", 0.6))
    for (xa, za), (xb, zb) in zip(prof[:-1], prof[1:]):
        face = [(xa, 0, za), (xb, 0, zb), (xb, 64, zb), (xa, 64, za)]
        col = shade("#8fbf6f", 0.15 if zb >= za else -0.12)
        out.append(poly(iso.pts(face), col, "#5b8a47", 0.4))
    # road ribbon on the hill (y = 26..38)
    for (xa, za), (xb, zb) in zip(prof[:-1], prof[1:]):
        rd = [(xa, 26, za + 0.4), (xb, 26, zb + 0.4), (xb, 38, zb + 0.4), (xa, 38, za + 0.4)]
        out.append(poly(iso.pts(rd), "#5a6270", "#3d4450", 0.3))
        ln = [(xa, 31.6, za + 0.6), (xb, 31.6, zb + 0.6), (xb, 32.4, zb + 0.6), (xa, 32.4, za + 0.6)]
        out.append(poly(iso.pts(ln), "#f4f1e8", "none"))
    # elevation marker
    a, b = iso.p(60, 0, 34), iso.p(60, 0, 52)
    out.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{ORANGE}" stroke-width="1.4"/>')
    out.append(f'<path d="M{b[0]:.1f},{b[1]:.1f} l12,4 l-12,4 z" fill="{ORANGE}"/>')
    out.append(text(b[0] + 15, b[1] + 7, "180 m", 9.5, "bold", ORANGE))
    # speed-trace chips
    chips = [("NEDC", BLUE, "M0,14 L6,14 L9,8 L15,8 L18,14 L24,14 L28,4 L36,4 L40,14 L46,14 L52,0 L58,0 L62,14"),
             ("FTP-75", ORANGE, "M0,14 L4,6 L7,10 L10,3 L14,12 L17,5 L21,9 L24,2 L28,13 L32,7 L36,11 L40,4 L45,14 L50,8 L56,12 L62,6"),
             ("Hilly", AQUA, "M0,14 L5,9 L10,9 L14,14 L18,6 L26,5 L30,14 L34,4 L44,3 L48,14 L52,7 L58,8 L62,14")]
    for k, (nm, col, d) in enumerate(chips):
        cx, cy = x0 + 8 + k * 58, y0 + 122
        out.append(f'<rect x="{cx}" y="{cy}" width="54" height="34" rx="5" fill="white" stroke="{CARD_EDGE}"/>')
        out.append(f'<path d="{d}" transform="translate({cx + 4},{cy + 4}) scale(0.74,1)" fill="none" stroke="{col}" '
                   f'stroke-width="1.4" stroke-linejoin="round"/>')
        out.append(text(cx + 27, cy + 30, nm, 9, "bold", INK2, "middle"))
    return "".join(out)


def icon_car(x0, y0):
    iso = Iso(x0 + 64, y0 + 30, 1.0)
    out = []
    # shadow
    sh = [(-6, -4, 0), (128, -4, 0), (128, 60, 0), (-6, 60, 0)]
    out.append(poly(iso.pts(sh), "#000", "none", extra='opacity="0.10"'))
    # battery pack slab (under floor) + label
    out.append(box(iso, 14, 8, 6, 92, 40, 6, YELLOW, sw=0.4))
    # lower body
    out.append(box(iso, 0, 0, 10, 122, 56, 18, BLUE, sw=0.6))
    # cabin (two stacked tapered blocks approximated by boxes)
    out.append(box(iso, 28, 6, 28, 62, 44, 16, BLUE, sw=0.6))
    # windows on cabin left face and right face
    win_l = [(32, 50, 30), (86, 50, 30), (86, 50, 42), (32, 50, 42)]
    out.append(poly(iso.pts(win_l), "#cfe3f8", shade(BLUE, -0.4), 0.5))
    win_r = [(90, 10, 30), (90, 46, 30), (90, 46, 42), (90, 10, 42)]
    out.append(poly(iso.pts(win_r), "#b7d4f2", shade(BLUE, -0.4), 0.5))
    # headlight
    hl = [(122, 8, 18), (122, 16, 18), (122, 16, 23), (122, 8, 23)]
    out.append(poly(iso.pts(hl), "#fff6c9", "#c9a64a", 0.4))
    # wheels on the visible left side (y = 56) as discs in xz plane
    for wx in (26, 96):
        out.append(f'<polygon points="{ptxt(circle3d(iso, (wx, 57, 11), 10, "xz"))}" fill="#2b2f37" stroke="#15171c" stroke-width="0.6"/>')
        out.append(f'<polygon points="{ptxt(circle3d(iso, (wx, 57.5, 11), 4.5, "xz"))}" fill="#aeb4bf"/>')
    # motor (cylinder lying along y, at front axle, small) -> represent with orange disc on right face
    out.append(f'<polygon points="{ptxt(circle3d(iso, (122.5, 28, 14), 6, "yz"))}" fill="{ORANGE}" stroke="{shade(ORANGE, -0.4)}" stroke-width="0.6"/>')
    return "".join(out)


def icon_cell(x0, y0):
    iso = Iso(x0 + 50, y0 + 84, 1.0)
    out = []
    sh = circle3d(iso, (0, 0, 0), 25)
    out.append(f'<polygon points="{ptxt(sh)}" fill="#000" opacity="0.10" transform="translate(5,3)"/>')
    out.append(cylinder(iso, (0, 0, 0), 22, 70, "gcell", "#dfe5ee", "#56607a"))
    out.append(cylinder(iso, (0, 0, 22), 22.4, 28, "gband", shade(BLUE, 0.1), shade(BLUE, -0.4)))
    out.append(cylinder(iso, (0, 0, 70), 8, 5, "gcap", "#f4f6f9", "#56607a"))
    cx, cy = iso.p(0, 0, 34)
    out.append(text(cx, cy + 3, "NMC 5 Ah", 8.6, "bold", "white", "middle"))
    plus = iso.p(0, 0, 76)
    out.append(text(plus[0], plus[1] - 2, "+", 11, "bold", INK2, "middle"))
    # thermometer at the right
    tx, ty = x0 + 112, y0 + 14
    out.append(f'<rect x="{tx}" y="{ty}" width="9" height="50" rx="4.5" fill="white" stroke="{INK2}" stroke-width="1"/>')
    out.append(f'<circle cx="{tx + 4.5}" cy="{ty + 56}" r="8" fill="{ORANGE}" stroke="{INK2}" stroke-width="1"/>')
    out.append(f'<rect x="{tx + 2.5}" y="{ty + 20}" width="4" height="34" fill="{ORANGE}"/>')
    out.append(text(tx + 16, ty + 24, "25 °C", 9.5, "bold", INK2))
    out.append(text(tx + 16, ty + 44, "5 °C", 9.5, "bold", BLUE))
    # model badges below
    out.append(pill(x0 + 92, y0 + 118, "2RC + hysteresis", BLUE, 150, 9.2))
    out.append(pill(x0 + 92, y0 + 139, "R(z, T): Arrhenius law", ORANGE, 150, 9.2))
    return "".join(out)


def icon_sensors(x0, y0):
    import random
    out = []
    random.seed(4)
    for k, (lab, col) in enumerate([("I", BLUE), ("V", ORANGE)]):
        iso = Iso(x0 + 46, y0 + 22 + k * 66, 1.0)
        out.append(box(iso, 0, 0, 0, 46, 30, 20, "#e9edf3", sw=0.5))
        disp = [(5, 4, 20.2), (41, 4, 20.2), (41, 26, 20.2), (5, 26, 20.2)]
        out.append(poly(iso.pts(disp), "#1f2a3a", "#0e141d", 0.5))
        dc = iso.p(23, 15, 20.2)
        out.append(text(dc[0], dc[1] + 4.5, lab, 12, "bold", col, "middle"))
        px, py = x0 + 104, y0 + 34 + k * 66
        d = f"M{px},{py}"
        for j in range(1, 58):
            d += f" L{px + j * 1.15:.1f},{py + 6 * math.sin(j / 6.0 + k) + random.gauss(0, 1.6):.1f}"
        out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.1"/>')
    out.append(text(x0 + 104, y0 + 12, "noise + offset", 9.5, "bold", INK2))
    return "".join(out)


def icon_hppc(x0, y0):
    """A tilted (isometric-plane) plot panel showing a pulse test and a fitted model response."""
    out = []
    # panel transform: map unit plot (0..140, 0..80) onto a sheared plane
    out.append(f'<g transform="translate({x0 + 16},{y0 + 26}) matrix(1,0.18,0,1,0,0)">')
    out.append('<rect x="0" y="0" width="150" height="86" rx="6" fill="white" stroke="#c9d1de"/>')
    out.append('<rect x="0" y="80" width="150" height="10" fill="#000" opacity="0.06"/>')
    # current pulses (bottom) and voltage response (top)
    out.append(f'<path d="M8,74 L28,74 L28,62 L40,62 L40,74 L56,74 L56,82 L66,82 L66,74 L142,74" fill="none" '
               f'stroke="{BLUE}" stroke-width="1.6"/>')
    vref = "M8,22 L28,22 L28,40 C34,44 38,45 40,45 L40,26 C46,23 52,22 56,22 L56,10 C60,9 64,8 66,8 L66,18 C80,21 110,22 142,22"
    out.append(f'<path d="{vref}" fill="none" stroke="{INK}" stroke-width="1.8"/>')
    vfit = "M8,23 L28,23 L28,39 C34,43 38,44 40,44.5 L40,25 C46,23 52,22.5 56,22.5 L56,11 C60,10 64,9 66,9 L66,19 C80,22 110,22.5 142,22.5"
    out.append(f'<path d="{vfit}" fill="none" stroke="{ORANGE}" stroke-width="1.6" stroke-dasharray="4 2.4"/>')
    out.append(text(100, 14, "v (ref.)", 8.5, "bold", INK))
    out.append(text(100, 38, "v (fit)", 8.5, "bold", ORANGE))
    out.append(text(100, 68, "i (pulse)", 8.5, "bold", BLUE))
    out.append('</g>')
    return "".join(out)


def icon_chip(x0, y0):
    iso = Iso(x0 + 92, y0 + 22, 1.0)
    out = []
    sh = [(-4, -4, 0), (84, -4, 0), (84, 84, 0), (-4, 84, 0)]
    out.append(poly(iso.pts(sh), "#000", "none", extra='opacity="0.10"'))
    # pins
    for k in range(6):
        out.append(box(iso, 8 + k * 12, 80, 2, 5, 8, 2, "#c4ccd8", sw=0.3))
        out.append(box(iso, 80, 8 + k * 12, 2, 8, 5, 2, "#c4ccd8", sw=0.3))
    out.append(box(iso, 0, 0, 4, 80, 80, 10, "#2c3442", sw=0.6))
    # die
    out.append(box(iso, 18, 18, 14, 44, 44, 3, BLUE, sw=0.4))
    c = iso.p(40, 40, 17)
    out.append(text(c[0], c[1] + 4, "BMS", 12, "bold", "white", "middle"))
    # method tags
    tags = [("CC", MUTED), ("EKF-1RC", ORANGE), ("EKF-2RC", AQUA), ("UKF-2RC", YELLOW)]
    for k, (nm, col) in enumerate(tags):
        out.append(pill(x0 + 46 + (k % 2) * 92, y0 + 112 + (k // 2) * 21, nm, col, 80, 9))
    return "".join(out)


def icon_eval(x0, y0):
    iso = Iso(x0 + 64, y0 + 56, 1.0)
    out = []
    base = [(0, 0, 0), (120, 0, 0), (120, 40, 0), (0, 40, 0)]
    out.append(poly(iso.pts(base), "#e8edf4", "#c5cedb", 0.6))
    # 3D bars (symbolic RMSE, log-like heights): CC high, filters low
    bars = [(MUTED, 46), (ORANGE, 11), (AQUA, 8), (YELLOW, 9)]
    for k, (col, hgt) in enumerate(bars):
        out.append(box(iso, 10 + k * 28, 12, 0, 16, 16, hgt, col, sw=0.5))
    lab = iso.p(18, 20, 46)
    out.append(text(lab[0], lab[1] - 14, "RMSE per method", 9.5, "bold", INK2, "middle"))
    # scenario chips
    chips = ["S1", "S2", "S3", "S4", "S4K", "S5"]
    for k, nm in enumerate(chips):
        cx = x0 + 214 + (k % 3) * 46
        cy = y0 + 16 + (k // 3) * 24
        out.append(f'<rect x="{cx}" y="{cy}" width="40" height="19" rx="5" fill="white" stroke="{BLUE}" stroke-width="1"/>')
        out.append(text(cx + 20, cy + 13.5, nm, 10, "bold", BLUE, "middle"))
    # Monte Carlo die (isometric cube with pips)
    di = Iso(x0 + 252, y0 + 82, 1.0)
    out.append(box(di, 0, 0, 0, 22, 22, 22, "#fbfbfd", stroke="#7a8294", sw=0.7))
    for (u, v) in ((6, 6), (16, 16), (11, 11)):
        q = di.p(u, v, 22.1)
        out.append(f'<ellipse cx="{q[0]:.1f}" cy="{q[1]:.1f}" rx="2.1" ry="1.3" fill="{INK}"/>')
    for (u, w_) in ((6, 6), (16, 16)):
        q = di.p(22.1, u, w_)
        out.append(f'<circle cx="{q[0]:.1f}" cy="{q[1]:.1f}" r="1.4" fill="{INK}"/>')
    out.append(text(x0 + 286, y0 + 92, "Monte Carlo ×30", 10, "bold", INK2))
    return "".join(out)


def ecm_schematic(x0, y0):
    """2RC equivalent circuit with hysteresis source (clean 2D schematic)."""
    s = 'stroke="#1d2433" stroke-width="1.5" fill="none"'
    out = [f'<g transform="translate({x0},{y0})">']
    yt, yb = 34, 104
    # top wire
    out.append(f'<path d="M30,{yt} L52,{yt}" {s}/>')
    # OCV source (circle) on left vertical branch
    out.append(f'<path d="M30,{yt} L30,{yt + 14}" {s}/><circle cx="30" cy="{yt + 26}" r="12" {s}/>')
    out.append(text(30, yt + 30, "+", 11, "bold", INK, "middle"))
    out.append(f'<path d="M30,{yt + 38} L30,{yt + 46}" {s}/>')
    # hysteresis source (diamond) under OCV
    out.append(f'<path d="M30,{yt + 46} l10,10 l-10,10 l-10,-10 z" {s}/>')
    out.append(f'<path d="M30,{yt + 66} L30,{yb}" {s}/><path d="M30,{yb} L330,{yb}" {s}/>')
    out.append(text(48, yt + 31, "OCV(*z*)", 10.5, "normal", INK))
    out.append(text(48, yt + 61, "*M h*", 10.5, "normal", MAGENTA))
    # R0
    out.append(f'<rect x="52" y="{yt - 6}" width="34" height="12" {s} fill="white"/>')
    out.append(text(69, yt - 11, "*R*_{0}", 10.5, "normal", INK, "middle"))
    # RC blocks
    for k, (lab_r, lab_c, x) in enumerate([("*R*_{1}", "*C*_{1}", 106), ("*R*_{2}", "*C*_{2}", 196)]):
        out.append(f'<path d="M{86 if k == 0 else 176},{yt} L{x},{yt}" {s}/>')
        out.append(f'<path d="M{x},{yt} L{x},{yt - 16} L{x + 70},{yt - 16} L{x + 70},{yt}" {s}/>')
        out.append(f'<path d="M{x},{yt} L{x},{yt + 16} L{x + 70},{yt + 16} L{x + 70},{yt}" {s}/>')
        out.append(f'<rect x="{x + 18}" y="{yt - 22}" width="34" height="12" {s} fill="white"/>')
        out.append(f'<path d="M{x + 31},{yt + 9} L{x + 31},{yt + 23} M{x + 39},{yt + 9} L{x + 39},{yt + 23}" {s}/>')
        out.append(f'<rect x="{x + 31.5}" y="{yt + 10}" width="7" height="12" fill="{CARD_BG}" stroke="none"/>')
        out.append(f'<path d="M{x + 31},{yt + 9} L{x + 31},{yt + 23} M{x + 39},{yt + 9} L{x + 39},{yt + 23}" {s}/>')
        out.append(text(x + 35, yt - 27, lab_r, 10.5, "normal", INK, "middle"))
        out.append(text(x + 35, yt + 36, lab_c, 10.5, "normal", INK, "middle"))
    out.append(f'<path d="M266,{yt} L300,{yt}" {s}/>')
    # terminals
    out.append(f'<circle cx="304" cy="{yt}" r="3.5" fill="white" stroke="{INK}" stroke-width="1.5"/>')
    out.append(f'<circle cx="304" cy="{yb}" r="3.5" fill="white" stroke="{INK}" stroke-width="1.5"/>')
    out.append(f'<path d="M304,{yt + 8} L304,{yb - 8}" stroke="{BLUE}" stroke-width="1.3" marker-end="url(#ahb)"/>')
    out.append(text(312, (yt + yb) / 2 + 4, "*v*", 11, "normal", BLUE))
    out.append(f'<path d="M292,{yt - 6} L280,{yt - 6}" stroke="{ORANGE}" stroke-width="1.3" marker-end="url(#aho)"/>')
    out.append(text(290, yt - 10, "*i*", 11, "normal", ORANGE))
    out.append('</g>')
    return "".join(out)


# ------------------------------------------------------------------------------------------- compose
def build():
    defs = f"""
<defs>
  <filter id="sh" x="-5%" y="-5%" width="110%" height="115%">
    <feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#1d2433" flood-opacity="0.12"/>
  </filter>
  <marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker>
  <marker id="ahb" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker>
  <marker id="aho" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{ORANGE}"/></marker>
  <linearGradient id="gcell" x1="0" x2="1" y1="0" y2="0">
    <stop offset="0" stop-color="#8d96a8"/><stop offset="0.35" stop-color="#f3f5f8"/>
    <stop offset="0.6" stop-color="#c9d0db"/><stop offset="1" stop-color="#6d7689"/></linearGradient>
  <linearGradient id="gband" x1="0" x2="1" y1="0" y2="0">
    <stop offset="0" stop-color="{shade(BLUE, -0.35)}"/><stop offset="0.35" stop-color="{shade(BLUE, 0.25)}"/>
    <stop offset="0.65" stop-color="{BLUE}"/><stop offset="1" stop-color="{shade(BLUE, -0.45)}"/></linearGradient>
  <linearGradient id="gcap" x1="0" x2="1"><stop offset="0" stop-color="#9aa3b4"/><stop offset="0.4" stop-color="#ffffff"/>
    <stop offset="1" stop-color="#8a93a5"/></linearGradient>
</defs>"""
    body = [f'<rect width="{W}" height="{H}" fill="white"/>']
    # row 1
    body.append(card(X[0], Y1, CW, H1, 1, "Driving profiles"))
    body.append(icon_route(X[0], Y1 + 40))
    body.append(caption(X[0] + 12, Y1 + 208, ["NEDC, FTP-75 and a round-trip", "hilly route (max. 9.3 % grade);",
                                               "1 s resolution"]))
    body.append(card(X[1], Y1, CW, H1, 2, "EV powertrain model"))
    body.append(icon_car(X[1], Y1 + 60))
    body.append(caption(X[1] + 12, Y1 + 208, ["Backward-facing C-segment EV", "(1680 kg, IPMSM drive, 96s34p",
                                               "61.8 kWh pack); cell current",
                                               "*i* = *I*_{pack}/34"]))
    body.append(card(X[2], Y1, CW, H1, 3, "Reference Li-ion cell"))
    body.append(icon_cell(X[2], Y1 + 52))
    body.append(caption(X[2] + 12, Y1 + 208, ["Virtual “true” cell, deliberately", "richer than the estimator",
                                               "models (model mismatch)"]))
    body.append(card(X[3], Y1, CW, H1, 4, "Virtual sensors"))
    body.append(icon_sensors(X[3], Y1 + 50))
    body.append(caption(X[3] + 12, Y1 + 208, ["*σ*_{V} = 5 mV, *σ*_{I} = 20 mA;", "current offset 0 or +50 mA",
                                               "(scenario dependent)"]))
    body.append(card(X[4], Y1, CW, H1, 6, "SOC estimators"))
    body.append(icon_chip(X[4], Y1 + 48))
    body.append(caption(X[4] + 12, Y1 + 208, ["Identical tuning (*Q*, *R*) for all", "filters; Δ*t* = 1 s;",
                                               "initial SOC 95 % or 75 %"]))
    # row 2
    w_ecm = 2 * CW + GAP
    body.append(card(X[0], Y2, w_ecm, H2, None, "Equivalent-circuit model structure"))
    body.append(ecm_schematic(X[0] + 62, Y2 + 44))
    body.append(caption(X[0] + 14, Y2 + 186, ["Reference cell: 2RC + one-state hysteresis, *R*(*z*, *T*), capacity *Q*(*T*)",
                                              "Estimators: 1RC or 2RC with constant identified parameters *θ̂*"], 10.2))
    body.append(card(X[2], Y2, CW, H2, 5, "HPPC identification"))
    body.append(icon_hppc(X[2], Y2 + 34))
    body.append(caption(X[2] + 12, Y2 + 186, ["Pulse test on the reference cell;", "nonlinear least squares at",
                                               "25 °C and 5 °C"]))
    w_ev = 2 * CW + GAP
    body.append(card(X[3], Y2, w_ev, H2, 7, "Evaluation"))
    body.append(icon_eval(X[3], Y2 + 40))
    body.append(caption(X[3] + 14, Y2 + 186, ["Error *e* = *ẑ* − *z*: RMSE, MAE, max |*e*|, convergence time, run time per step",
                                              "S1 nominal · S2 initial error · S3 offset · S4/S4K 5 °C · S5 combined"], 10.2))
    # arrows row 1
    ya = Y1 + 120
    labels = ["*v*(*t*), *θ*(*t*)", "*i*(*t*)", "*v*, *i*", "*i*_{m}, *v*_{m}"]
    for k in range(4):
        xa, xb = X[k] + CW + 3, X[k + 1] - 4
        body.append(arrow(f"M{xa},{ya} L{xb},{ya}"))
        body.append(text((xa + xb) / 2, ya - 8, labels[k], 9, "normal", INK2, "middle") if k < 3 else
                    text((xa + xb) / 2, ya - 12, labels[k], 9, "normal", INK2, "middle"))
    # 3 -> 5 (down), 5 -> 6 (gap route), 6 -> 7 (down), ECM -> 3 (dashed)
    xc = X[2] + CW / 2
    body.append(arrow(f"M{xc},{Y1 + H1 + 3} L{xc},{Y2 - 4}"))
    body.append(text(xc - 6, Y1 + H1 + 28, "pulse test", 9.5, "normal", INK2, "end"))
    gy = Y1 + H1 + 24
    x5 = X[2] + CW - 30
    x6 = X[4] + 46
    body.append(arrow(f"M{x5},{Y2 - 2} L{x5},{gy} L{x6},{gy} L{x6},{Y1 + H1 + 4}"))
    body.append(text((x5 + x6) / 2 + 30, gy - 6, "identified parameters *θ̂*", 9.5, "normal", INK2, "middle"))
    x67 = X[4] + CW - 40
    body.append(arrow(f"M{x67},{Y1 + H1 + 3} L{x67},{Y2 - 4}"))
    body.append(text(x67 - 6, Y1 + H1 + 40, "*ẑ*(*t*) vs. *z*(*t*)", 9.5, "normal", INK2, "end"))
    xe = X[1] + CW - 20
    body.append(arrow(f"M{xe},{Y2 - 2} L{xe},{gy} L{X[2] + 30},{gy} L{X[2] + 30},{Y1 + H1 + 4}", dashed=True, col=MUTED))
    body.append(text(xe - 4, gy - 6, "model structure", 9.5, "italic", MUTED, "end"))
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{defs}{"".join(body)}</svg>'
    return svg


def main():
    svg = build()
    (OUT / "fig1_pipeline.svg").write_text(svg, encoding="utf-8")
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>html,body{{margin:0;padding:0;background:#fff}}'
            f'svg{{display:block}}</style></head><body>{svg}</body></html>')
    hp = OUT / "fig1_pipeline.html"
    hp.write_text(html, encoding="utf-8")
    png = OUT / "fig1_pipeline.png"
    subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=4", f"--window-size={W},{H}", f"--screenshot={png}",
                    hp.resolve().as_uri()], check=True, capture_output=True, timeout=120)
    print("written:", png)


if __name__ == "__main__":
    main()
