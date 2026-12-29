"""Illustrated countryside background, drawn as SVG so no image files are needed."""
import base64
import random

# sky top, sky bottom, sun, far hills, field 1, field 2, furrows, leaves, leaves light, ink
PALETTES = {
    "day":    ("#2F80ED", "#CDEFFF", "#FFD34D", "#6FA8C9", "#9BD64B", "#4FA83D", "#2F7D32", "#1F7A4D", "#5CC46A", "#26332B"),
    "sunset": ("#4C3A78", "#FDBA74", "#FFB703", "#8D6A8F", "#D4A24C", "#A9713B", "#7F4F24", "#3A5A40", "#588157", "#2B1D16"),
    "night":  ("#040B1A", "#16324F", "#E8EEF7", "#1B3A45", "#1F3D2B", "#152E21", "#0E2117", "#0F2A1D", "#183D2B", "#02070A"),
}


def tree(x, y, s, p):
    def blob(color, shapes, dy=0):
        return "".join(f"<circle cx='{cx}' cy='{cy + dy}' r='{r}' fill='{color}'/>" for cx, cy, r in shapes)
    crown = [(-38, -100, 34), (36, -102, 36), (0, -132, 46), (-6, -96, 36)]
    shine = [(-42, -112, 18), (-12, -150, 22), (26, -122, 16)]
    return (f"<g transform='translate({x} {y}) scale({s})'><path d='M-11 0Q-3 -45 -9 -85H9Q4 -45 12 0Z' fill='#7A4A2A'/>"
            f"<g><animateTransform attributeName='transform' type='rotate' values='-1.5;2;-1.5' dur='{3 + s:.1f}s' repeatCount='indefinite'/>"
            f"{blob(p[9], crown, 5)}{blob(p[7], crown)}{blob(p[8], shine)}</g></g>")


def cloud(x, y, s, shade, light):
    """A tall, two-tone cloud of the kind seen in anime skies."""
    puffs = [(-110, 10, 48), (-55, -22, 68), (15, -48, 82), (85, -15, 62), (132, 14, 42)]
    def draw(color, dx, dy, k):
        return "".join(f"<circle cx='{cx + dx}' cy='{cy + dy}' r='{r * k:.0f}' fill='{color}'/>" for cx, cy, r in puffs)
    return (f"<g transform='translate({x} {y}) scale({s})'>{draw(shade, 0, 8, 1)}{draw(light, -5, -3, .9)}"
            f"<rect x='-140' y='18' width='300' height='36' rx='18' fill='{shade}'/></g>")


def bird(start, far, seconds, begin, ink):
    """A flapping bird that shrinks as it flies to the cloud and grows as it returns."""
    up, down = "M-30 -14Q-13 -20 0 0Q13 -20 30 -14Q12 -8 0 7Q-12 -8 -30 -14Z", "M-30 8Q-13 -10 0 0Q13 -10 30 8Q12 2 0 9Q-12 2 -30 8Z"
    loop = f"dur='{seconds}s' begin='{begin}s' repeatCount='indefinite'"
    return (f"<g><animateTransform attributeName='transform' type='translate' values='{start};{far};{start}' {loop}/>"
            f"<g><animateTransform attributeName='transform' type='scale' values='1.6;0.4;1.6' {loop}/>"
            f"<path d='{up}' fill='{ink}'><animate attributeName='d' values='{up};{down};{up}' dur='.7s' repeatCount='indefinite'/></path></g></g>")


def farmer(x, y, p):
    """A farmer walking with a wooden plough resting on his shoulder."""
    ink = p[9]
    return f"""<g transform='translate({x} {y})' stroke-linecap='round' stroke-linejoin='round' fill='none'>
<ellipse cx='0' cy='2' rx='55' ry='7' fill='{ink}' opacity='.25'/>
<g><animateTransform attributeName='transform' type='translate' values='0 0;0 -5;0 0;0 -5;0 0' dur='1.4s' repeatCount='indefinite'/>
<path d='M-4 -72L-24 -36L-30 0M4 -72L20 -38L30 0' stroke='#8D5A3B' stroke-width='11'><animate attributeName='d' dur='1.4s' repeatCount='indefinite' values='M-4 -72L-24 -36L-30 0M4 -72L20 -38L30 0;M-4 -72L-2 -36L-8 0M4 -72L16 -40L2 -10;M-4 -72L16 -38L28 0M4 -72L-20 -36L-28 0;M-4 -72L14 -40L4 -10M4 -72L-2 -36L-6 0;M-4 -72L-24 -36L-30 0M4 -72L20 -38L30 0'/></path>
<path d='M-17 -80H17L22 -46L4 -54L-20 -44Z' fill='#F8FAFC' stroke='none'/>
<path d='M-14 -130Q2 -138 16 -128L17 -78H-17Z' fill='#C2410C' stroke='none'/>
<circle cx='3' cy='-148' r='14' fill='#8D5A3B' stroke='none'/>
<path d='M-13 -154Q0 -176 20 -156Q8 -161 -13 -154Z' fill='#FFF' stroke='#FFF' stroke-width='7'/>
<path d='M-84 -96L70 -160' stroke='#7C4A21' stroke-width='9'/>
<path d='M70 -160L88 -112L66 -92' stroke='#7C4A21' stroke-width='11'/>
<path d='M66 -92L52 -78' stroke='#475569' stroke-width='9'/>
<path d='M-9 -122L-28 -100L-34 -117M11 -122L26 -102L40 -146' stroke='#8D5A3B' stroke-width='8'/></g></g>"""


def background(mode):
    p = PALETTES[mode]
    rnd = random.Random(7)
    shade, light = {"day": ("#BFE0FA", "#FFFFFF"), "sunset": ("#E8849A", "#FFD9B0"), "night": ("#173457", "#27476E")}[mode]
    svg = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 900' preserveAspectRatio='xMidYMax slice'>"
           f"<defs><linearGradient id='s' x2='0' y2='1'><stop stop-color='{p[0]}'/><stop offset='.65' stop-color='{p[1]}'/></linearGradient>"
           f"<radialGradient id='g'><stop offset='.2' stop-color='{p[2]}'/><stop offset='1' stop-color='{p[2]}' stop-opacity='0'/></radialGradient></defs>"
           "<rect width='1440' height='900' fill='url(#s)'/>",
           f"<circle cx='1180' cy='200' r='170' fill='url(#g)'/><circle cx='1180' cy='200' r='48' fill='{p[2]}'/>"]
    if mode == "night":
        svg += [f"<circle cx='{rnd.randint(0, 1440)}' cy='{rnd.randint(0, 420)}' r='{rnd.choice([1, 1.5, 2.5])}' fill='#fff'/>" for _ in range(120)]
    svg += ["<g><animateTransform attributeName='transform' type='translate' values='0 0;45 0;0 0' dur='30s' repeatCount='indefinite'/>"
            + cloud(x, y, s, shade, light) + "</g>" for x, y, s in [(260, 400, 1.3), (1270, 420, 1.1), (700, 130, .6)]]
    svg += [f"<path fill='{p[3]}' d='M0 560L190 430L330 520L520 410L760 560L1000 450L1180 540L1310 470L1440 530V900H0Z'/>",
            f"<path fill='{p[9]}' opacity='.35' d='M0 600Q180 520 390 580T800 560T1180 545T1440 560V900H0Z'/>",
            f"<path fill='{p[4]}' d='M0 610Q360 560 720 605T1440 590V900H0Z'/>",
            f"<path fill='{p[5]}' d='M0 700Q420 660 860 705T1440 680V900H0Z'/>",
            f"<path d='M560 603Q700 640 610 668T420 720' stroke='{shade}' stroke-width='22' fill='none' stroke-linecap='round'/>"]
    svg += [f"<path d='M{720 + i * 22} 700Q{720 + i * 80} 780 {720 + i * 170} 900' stroke='{p[6]}' stroke-width='9' fill='none'/>" for i in range(-8, 9)]
    svg.append("<g><animateTransform attributeName='transform' type='skewX' values='-.7;.7;-.7' dur='3s' repeatCount='indefinite'/>")
    for _ in range(260):
        x, y = rnd.randint(0, 1440), rnd.randint(622, 695)
        svg.append(f"<path d='M{x} {y}q-2 -9 -7 -13M{x} {y}v-17M{x} {y}q2 -9 7 -13' stroke='{p[8]}' stroke-width='2.5' fill='none'/>")
    svg.append("</g>")
    svg += [f"<circle cx='{rnd.randint(0, 1440)}' cy='{rnd.randint(640, 700)}' r='3.5' fill='{rnd.choice(['#FFF', '#FFD34D', '#FF8FAB'])}'/>" for _ in range(70)]
    svg.append("<path d='M560 603Q700 640 610 668T420 720' stroke='#fff' stroke-width='7' fill='none' stroke-linecap='round' stroke-dasharray='18 30'>"
               "<animate attributeName='stroke-dashoffset' values='96;0' dur='1.6s' repeatCount='indefinite'/></path>")
    svg += [f"<path d='M{x} {y}q60 -18 120 0t120 0' stroke='#fff' stroke-width='3' fill='none' stroke-linecap='round' stroke-dasharray='90 400' opacity='.7'>"
            f"<animate attributeName='stroke-dashoffset' values='490;0' dur='{d}s' repeatCount='indefinite'/></path>"
            for x, y, d in [(150, 500, 4), (800, 560, 5), (1100, 620, 3.5)]]
    svg += [tree(x, y, s, p) for x, y, s in [(310, 740, 1.3), (400, 670, .9), (470, 630, .55), (1375, 720, 1.5), (1270, 650, .85), (1190, 615, .5)]]
    # the flock stays to the right of the page panel, beside the cloud
    svg += [bird("1405 440", "1325 405", 9, 0, p[9]), bird("1340 500", "1300 430", 11, -4, p[9]), bird("1430 380", "1345 395", 10, -7, p[9])]
    svg.append(farmer(1010, 722, p) + "</svg>")
    data = base64.b64encode("".join(svg).encode()).decode()
    return f'url("data:image/svg+xml;base64,{data}") center bottom / cover fixed'