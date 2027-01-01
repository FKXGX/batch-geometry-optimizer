import re

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

for f, ff in [
    ("s", "Sans-Regular"),
    ("b", "Sans-Bold"),
    ("r", "Serif-Regular"),
    ("h", "Serif-Bold"),
    ("m", "SansMath-Regular"),
]:
    fm.registerFont(TTFont(f, "/usr/share/fonts/truetype/noto/Noto" + ff + ".ttf"))
ink = "#152f42"
slate = "#476073"
teal = "#006966"
orange = "#ad4a24"
fog = "#eff4f6"
blue = "#37529a"


def text(x, y, z, size=10, font="s", color=ink, align="l"):
    z = str(z)
    ww = fm.stringWidth(z, font, size)
    if align == "r":
        x -= ww
    if align == "c":
        x -= ww / 2
    if x < 12 or x + ww > 600:
        print("width", pageid, z)
    c.setFillColor(HexColor(color))
    for segment in re.findall(r"[→≤≥−∇≈⊥√∈∞∑]+|[^→≤≥−∇≈⊥√∈∞∑]+", z):
        f = "m" if segment[0] in "→≤≥−∇≈⊥√∈∞∑" else font
        for char in segment:
            if ord(char) not in fm.getFont(f).face.charWidths:
                print("glyph", char)
        c.setFont(f, size)
        c.drawString(x, y, segment)
        x += fm.stringWidth(segment, f, size)


def line(x, y, x1, y1, color="#cedbe1", width=0.6):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x, y, x1, y1)


def box(x, y, w, h, color=fog):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, fill=1, stroke=0)


def start(n, title):
    global c, tag, pageid, col, study
    study = n
    col = teal
    c = Canvas((n) + ".pdf", pagesize=(612, 792), invariant=1, initialFontName="s")
    c.setTitle(title)
    c.setAuthor("FKXGX")
    tag = "BATCH GEOMETRY    /    03"
    pageid = 0


def page(title, sub=""):
    global y, pageid
    if pageid:
        end()
    pageid += 1
    text(48, 752, tag, 9, "b", col)
    text(564, 752, "OPTIMIZER STUDIES    /    RESEARCH DRAFT", 8, "b", slate, "r")
    line(48, 740, 564, 740, col, 1.3)
    y = 705
    for a in simpleSplit(title, "h", 21, 515):
        text(48, y, a, 21, "h")
        y -= 28
    c.bookmarkPage(str(pageid))
    c.addOutlineEntry(title, str(pageid))
    y += 2
    if sub:
        p(sub, 10.3, "s", slate, 14.8)


def end():
    print(study, pageid, "remaining", round(y - 47))
    if y < 42:
        print("OVERFLOW")
    line(48, 41, 564, 41)
    text(48, 24, "ML     /     " + "03     Filtering and calibration", 8, "b", slate)
    text(564, 24, str(pageid).zfill(2), 9, "b", col, "r")
    c.showPage()


def finish():
    end()
    c.save()


def p(z, size=10.95, font="r", color=ink, leading=None, space=8):
    global y
    for a in simpleSplit(z, font, size, 511):
        text(48, y, a, size, font, color)
        y -= leading or 1.48 * size
    y -= space


def h(z):
    global y
    y -= 4
    text(48, y, z, 12, "b", col)
    y -= 19


def eq(z):
    global y
    ss = [
        v
        for part in re.split(r" {3,}|\n", z)
        for v in simpleSplit(part, "s", 10.3, 488)
    ]
    box(48, y - len(ss) * 16 + 5, 516, len(ss) * 16 + 10)
    box(48, y - len(ss) * 16 + 5, 2, len(ss) * 16 + 10, col)
    for a in ss:
        text(60, y, a, 10.3, "s")
        y -= 16
    y -= 13


def note(z):
    p(z, 9, "s", slate, 12.5)


def table(headers, rows, widths=None, fs=9.25, step=19):
    global y
    widths = widths or [115] + [401 / (len(headers) - 1)] * (len(headers) - 1)
    for i, r in enumerate([headers] + rows):
        if not i or i % 2:
            box(48, y - 5, 516, step, col if not i else fog)
        x = 48
        for j, (z, w) in enumerate(zip(r, widths)):
            f = "b" if not i or j == 0 else "s"
            if fm.stringWidth(str(z), f, fs) > w - 6:
                print("table wide", z, w)
            text(
                x + 5 if j == 0 else x + w - 5,
                y,
                z,
                fs,
                f,
                "#ffffff" if not i else ink,
                "l" if not j else "r",
            )
            x += w
        y -= step
    y -= 6


def chart(series, ticks, xlabels, title):
    global y
    text(48, y, title, 10, "b", ink)
    y -= 21
    x = 50
    for name, _, co in series:
        line(x, y + 3, x + 14, y + 3, co, 2.4)
        text(x + 19, y, name, 8.5, "s", slate)
        x += fm.stringWidth(name, "s", 8.5) + 41
    y -= 19

    def Y(v):
        return y - 130 + 130 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    for t in ticks:
        line(82, Y(t), 551, Y(t))
        text(75, Y(t) - 3, t, 8.4, "s", slate, "r")
    for name, vals, co in series:

        def X(i):
            return 82 + 469 * i / (len(vals) - 1)

        for i in range(len(vals) - 1):
            line(X(i), Y(vals[i]), X(i + 1), Y(vals[i + 1]), co, 1.9)
    for i, label in xlabels:
        text(X(i), y - 146, label, 8.4, "s", slate, "c")
    y -= 168


def fmt(z):
    return f"{z:.2f}"


def interval(z):
    return f"{z[0]:+.2f} [{z[1]:+.2f}, {z[2]:+.2f}]"
