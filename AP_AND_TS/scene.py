"""Illustrated countryside background, drawn as SVG so no image files are needed."""
import base64
import random

# sky top, sky bottom, sun, far hills, field 1, field 2, furrows, leaves, leaves light, ink
PALETTES = {
    "day":    ("#7CC4F5", "#E8F6FF", "#FFD34D", "#8DB7A4", "#A7C957", "#6A994E", "#4F772D", "#2D6A4F", "#40916C", "#26332B"),
    "sunset": ("#4C3A78", "#FDBA74", "#FFB703", "#8D6A8F", "#D4A24C", "#A9713B", "#7F4F24", "#3A5A40", "#588157", "#2B1D16"),
    "night":  ("#040B1A", "#16324F", "#E8EEF7", "#1B3A45", "#1F3D2B", "#152E21", "#0E2117", "#0F2A1D", "#183D2B", "#02070A"),
}


def tree(x, y, s, p):
    leaves = "".join(
        f"<circle cx='{dx}' cy='{dy}' r='{r}' fill='{c}'/>" for dx, dy, r, c in
        [(-34, -95, 34, p[7]), (32, -98, 36, p[7]), (0, -128, 44, p[7]), (-12, -104, 34, p[8]),
         (14, -136, 24, p[8]), (-28, -122, 18, p[8])])
    return (f"<g transform='translate({x} {y}) scale({s})'><path d='M-10 0Q-4 -45 -9 -80H9Q4 -45 10 0Z' "
            f"fill='#6B4226'/><path d='M0 -55L-28 -88M0 -65L26 -92' stroke='#6B4226' stroke-width='6'/>{leaves}</g>")


def farmer(x, y, p):
    """A farmer walking with a wooden plough resting on his shoulder."""
    ink = p[9]
    return f"""<g transform='translate({x} {y})' stroke-linecap='round' stroke-linejoin='round' fill='none'>
<ellipse cx='0' cy='2' rx='55' ry='7' fill='{ink}' opacity='.25'/>
<path d='M-4 -72L-24 -36L-30 0M4 -72L20 -38L30 0' stroke='#8D5A3B' stroke-width='11'/>
<path d='M-17 -80H17L22 -46L4 -54L-20 -44Z' fill='#F8FAFC' stroke='none'/>
<path d='M-14 -130Q2 -138 16 -128L17 -78H-17Z' fill='#C2410C' stroke='none'/>
<circle cx='3' cy='-148' r='14' fill='#8D5A3B' stroke='none'/>
<path d='M-13 -154Q0 -176 20 -156Q8 -161 -13 -154Z' fill='#FFF' stroke='#FFF' stroke-width='7'/>
<path d='M-84 -96L70 -160' stroke='#7C4A21' stroke-width='9'/>
<path d='M70 -160L88 -112L66 -92' stroke='#7C4A21' stroke-width='11'/>
<path d='M66 -92L52 -78' stroke='#475569' stroke-width='9'/>
<path d='M-9 -122L-28 -100L-34 -117M11 -122L26 -102L40 -146' stroke='#8D5A3B' stroke-width='8'/></g>"""


def background(mode):
    p = PALETTES[mode]
    rnd = random.Random(7)
    sky = f"<defs><linearGradient id='s' x2='0' y2='1'><stop stop-color='{p[0]}'/><stop offset='.65' stop-color='{p[1]}'/></linearGradient></defs><rect width='1440' height='900' fill='url(#s)'/>"
    sun = f"<circle cx='1180' cy='210' r='95' fill='{p[2]}' opacity='.18'/><circle cx='1180' cy='210' r='52' fill='{p[2]}'/>"
    if mode == "night":
        air = "".join(f"<circle cx='{rnd.randint(0, 1440)}' cy='{rnd.randint(0, 420)}' r='{rnd.choice([1, 1.5, 2])}' fill='#fff'/>" for _ in range(90))
    else:
        air = "".join(f"<g fill='#fff' opacity='.75'><ellipse cx='{x}' cy='{y}' rx='90' ry='22'/><circle cx='{x - 25}' cy='{y - 14}' r='30'/><circle cx='{x + 25}' cy='{y - 8}' r='24'/></g>" for x, y in [(260, 170), (760, 110), (1010, 300)])
    birds = "".join(
        f"<path transform='translate({x} {y}) scale({s})' d='M-22 -4Q-11 -16 0 0Q11 -16 22 -4Q10 -8 0 6Q-10 -8 -22 -4Z' fill='{p[9]}'/>"
        for x, y, s in [(420, 230, 1.1), (470, 205, .8), (505, 250, .65), (900, 190, .9), (945, 215, .6), (1290, 330, .8)])
    hills = (f"<path fill='{p[3]}' d='M0 560Q180 450 390 540T800 520T1180 500T1440 520V900H0Z'/>"
             f"<path fill='{p[4]}' d='M0 610Q360 560 720 605T1440 590V900H0Z'/>"
             f"<path fill='{p[5]}' d='M0 700Q420 660 860 705T1440 680V900H0Z'/>")
    furrows = "".join(f"<path d='M{720 + i * 22} 700Q{720 + i * 80} 780 {720 + i * 170} 900' stroke='{p[6]}' stroke-width='7' fill='none' opacity='.7'/>" for i in range(-8, 9))
    crops = "".join(f"<path d='M{x} {y}l-4 -12M{x} {y}v-15M{x} {y}l4 -12' stroke='{p[8]}' stroke-width='2'/>" for x, y in ((rnd.randint(0, 1440), rnd.randint(625, 690)) for _ in range(220)))
    trees = "".join(tree(x, y, s, p) for x, y, s in [(310, 740, 1.3), (400, 670, .9), (470, 630, .55), (1375, 720, 1.45), (1270, 650, .8), (1190, 615, .5)])
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 900' preserveAspectRatio='xMidYMax slice'>"
           + sky + sun + air + birds + hills + crops + furrows + trees + farmer(1010, 722, p) + "</svg>")
    return f'url("data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}") center bottom / cover fixed'