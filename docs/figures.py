"""Draws the README figures (docs/*.svg), in a light and a dark version. Run: python docs/figures.py

The waveforms and flags are the engine's real output from web/data.js. The other numbers are the ones in the README tables,
which come from the scripts in bench/. Change them in both places.
"""
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
W = 720
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#5c5c5c", line="#dcdcdc", rest="#b3b3b3", main="#257de0", odd="#ec4647",
                  box="#f6f6f6", ramp=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#a6a6a6", line="#3a3f47", rest="#656b74", main="#338ced", odd="#eb6263",
                 box="#161b22", ramp=["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]),
}


class Svg:
    def __init__(self, theme: dict, height: int, title: str, text: str):
        self.t, self.h, self.title, self.alt, self.out = theme, height, title, text, []

    def text(self, x, y, s, size=15, color="ink", weight=400, anchor="start"):
        fill = self.t.get(color, color)
        self.out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>')

    def rect(self, x, y, w, h, color, r=0, stroke=None, opacity=1):
        extra = f' stroke="{self.t.get(stroke, stroke)}"' if stroke else ""
        extra += f' opacity="{opacity}"' if opacity != 1 else ""
        self.out.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{self.t.get(color, color)}"{extra}/>')

    def bar(self, x, y, w, h, color):
        """A horizontal bar: square at the baseline, rounded at the data end."""
        w, r = max(w, 2), min(4, max(w, 2) / 2)
        self.out.append(f'<path d="M{x:g} {y:g}h{w - r:.2f}q{r} 0 {r} {r}v{h - 2 * r:g}q0 {r} -{r} {r}h-{w - r:.2f}z" fill="{self.t[color]}"/>')

    def line(self, x1, y1, x2, y2, color="line", width=1, arrow=False):
        end = ' marker-end="url(#a)"' if arrow else ""
        self.out.append(f'<path d="M{x1:g} {y1:g}L{x2:g} {y2:g}" stroke="{self.t[color]}" stroke-width="{width}" fill="none"{end}/>')

    def save(self, name: str, theme: str):
        arrow = f'<marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8z" fill="{self.t["soft"]}"/></marker>'
        (HERE / f"{name}-{theme}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" role="img" '
            f'font-family="{FONT}"><title>{escape(self.title)}</title><desc>{escape(self.alt)}</desc><defs>{arrow}</defs>'
            + "".join(self.out) + "</svg>\n", encoding="utf-8")


def stories() -> list[dict]:
    js = (HERE.parent / "web" / "data.js").read_text(encoding="utf-8")
    return json.loads(js[js.index("["):js.rindex("]") + 1])


def clock(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def odd_one_out(t, theme):
    data, x0, x1, top, row = stories(), 8, W - 8, 20, 104
    end = max(s["dur"] for s in data)
    g = Svg(t, top + row * len(data) + 26, "What the engine flagged in four recordings",
            "; ".join(f"{s['lang']}: {s['flags']['0.01'][0][2]} at {clock(s['flags']['0.01'][0][0])}" for s in data))
    px = (x1 - x0) / end
    for i, s in enumerate(data):
        y, mid = top + i * row, top + i * row + 58
        start, stop, name = s["flags"]["0.01"][0]
        g.text(x0, y + 8, s["lang"], 15, weight=600)
        n = int(s["dur"] * px / 5)                                           # one bar per 5 px: 3 px wide, 2 px apart
        step, peak = len(s["env"]) / n, max(s["env"])
        for k in range(n):
            level = max(s["env"][int(k * step):max(int(k * step) + 1, int((k + 1) * step))]) / peak
            sec, h = (k + .5) * s["dur"] / n, max(3, 52 * level)
            g.rect(x0 + k * 5, mid - h / 2, 3, h, "odd" if start <= sec < stop else "rest", 1)
        right = x0 + stop * px
        g.text(right, y + 8, f"{name}, {clock(start)} to {clock(stop)}", 15, weight=600, anchor="end")
        g.line(x0 + start * px, y + 20, right, y + 20, "odd", 3)
    y = top + row * len(data) + 4
    for sec in range(0, 51, 10):
        g.text(min(max(x0 + sec * px, x0), x1), y + 12, clock(sec), 13, "soft", anchor="start" if sec == 0 else "end" if sec == 50 else "middle")
    g.save("odd-one-out", theme)


BEFORE_AFTER = [("Right passage ranked first", "higher is better", 39.0, 71.4, "%"), ("Right passage in the top 5", "higher is better", 65.3, 87.8, "%"),
                ("Wrong words, clean speech", "lower is better", 6.2, 1.0, "%"), ("Wrong words, loud noise", "lower is better", 19.4, 4.6, "%"),
                ("Wait until searchable", "10-minute file, lower is better", 94, 8, " s"), ("One search", "fast mode, lower is better", 119, 15, " ms")]


def before_after(t, theme):
    cols, gap, top, row = 2, 40, 44, 116
    cw = (W - 16 - gap) / cols
    g = Svg(t, top + row * 3 - 10, "Version 1 and this version",
            "; ".join(f"{n}: {a:g}{u} before, {b:g}{u} now" for n, _, a, b, u in BEFORE_AFTER))
    g.rect(8, 6, 14, 14, "rest", 3), g.text(29, 18, "Version 1", 15)
    g.rect(118, 6, 14, 14, "main", 3), g.text(139, 18, "This version", 15)
    for i, (name, note, a, b, unit) in enumerate(BEFORE_AFTER):
        x, y = 8 + (i % cols) * (cw + gap), top + (i // cols) * row
        g.text(x, y + 14, name, 16, weight=600), g.text(x, y + 33, note, 14, "soft")
        full = 100 if unit == "%" and max(a, b) > 50 else max(a, b)          # shares run from 0 to 100, the rest to the larger value
        for k, (v, color) in enumerate(((a, "rest"), (b, "main"))):
            w = (cw - 66) * v / full
            g.bar(x, y + 44 + k * 22, w, 18, color)
            g.text(x + w + 8, y + 58 + k * 22, f"{v:g}{unit}" if unit != "%" else f"{v:.1f}%", 15, weight=600 if k else 400)
    g.save("before-after", theme)


METHODS = [("This engine, 10% limit", 65 + 33, 3), ("This engine, 5% limit", 58 + 30, 1),
           ("Distance to neighbours", 8 + 2, 5), ("Loudness threshold", 8 + 28, 212)]


def anomalies(t, theme):
    left, cw, gap, top, row = 218, 206, 40, 62, 42
    g = Svg(t, top + row * len(METHODS), "Planted anomalies found and false alarms",
            "; ".join(f"{n}: {f} of 120 found, {a} false alarms in an hour of clean audio" for n, f, a in METHODS))
    for k, (title, note) in enumerate((("Found, out of 120", "higher is better"), ("False alarms per hour", "clean audio, lower is better"))):
        x = left + k * (cw + gap)
        g.text(x, 18, title, 16, weight=600), g.text(x, 38, note, 14, "soft")
        g.line(x, top - 8, x, top + row * len(METHODS) - 8)
    for i, (name, found, alarms) in enumerate(METHODS):
        y, color = top + i * row, "main" if i < 2 else "rest"
        g.text(8, y + 15, name, 15)
        for k, (v, full) in enumerate(((found, 120), (alarms, 212))):
            x, w = left + k * (cw + gap), (cw - 40) * v / full
            g.bar(x, y, w, 20, color), g.text(x + max(w, 2) + 8, y + 15, str(v), 15, weight=600)
    g.save("anomalies", theme)


LANGUAGES = [("Hindi", 99, 92, 87), ("Spanish", 97, 96, 94), ("German", 97, 93, 96), ("Romanian", 98, 93, 94), ("Russian", 98, 93, 91),
             ("Arabic", 97, 88, 80), ("Turkish", 94, 85, 89), ("Vietnamese", 97, 83, 82), ("Thai", 95, 78, 85), ("Chinese", 99, 88, 47),
             ("Greek", 95, 74, 68)]


def languages(t, theme):
    left, top, row, heads = 112, 58, 34, ("Same language", "Ask in English", "Find in English")
    cw = (W - 8 - left) / 3
    g = Svg(t, top + row * len(LANGUAGES) + 4, "How often the right passage is in the top 5, in percent",
            "; ".join(f"{n}: {a}, {b}, {c}" for n, a, b, c in LANGUAGES))
    for k, (h, note) in enumerate(zip(heads, ("question and passage", "passage in the language", "question in the language"), strict=True)):
        g.text(left + (k + .5) * cw, 18, h, 16, weight=600, anchor="middle"), g.text(left + (k + .5) * cw, 38, note, 14, "soft", anchor="middle")
    for i, (name, *values) in enumerate(LANGUAGES):
        y = top + i * row
        g.text(8, y + 21, name, 15)
        for k, v in enumerate(values):
            step = min(6, max(0, int((v - 40) / 60 * 7)))                    # 40% and below is the first step, 100% the last
            g.rect(left + k * cw + 1, y + 1, cw - 2, row - 2, t["ramp"][step], 3)
            light = step < 3 if theme == "light" else step > 3               # dark text on light cells
            g.text(left + (k + .5) * cw, y + 22, f"{v}%", 15, "#191919" if light else "#ffffff", 600, "middle")
    g.save("languages", theme)


def how_it_works(t, theme):
    g = Svg(t, 528, "How a recording becomes searchable",
            "A YouTube link or file becomes 16 kHz sound. Three steps read it: what was said, what was heard, and what does not belong. "
            "All results go into one PostgreSQL database, which answers word search, sound search, odd moments and questions.")

    def box(x, y, w, h, title, lines=(), tech="", dot=None):
        g.rect(x + .5, y + .5, w - 1, h - 1, "box", 8, "line")
        cx = x + w / 2
        if dot:
            g.rect(x + 16, y + 17, 12, 12, dot, 3)
        g.text(x + 36 if dot else cx, y + 28, title, 17, weight=600, anchor="start" if dot else "middle")
        for k, s in enumerate(lines):
            g.text(x + 16 if dot else cx, y + 52 + k * 20, s, 15, "ink" if dot else "soft", anchor="start" if dot else "middle")
        for k, s in enumerate(tech.split("|") if tech else ()):
            g.text(x + 16, y + 52 + len(lines) * 20 + 10 + k * 18, s, 13, "soft")
    cw, gap = 226, 13
    xs = [8 + k * (cw + gap) for k in range(3)]
    box(170, 4, 380, 66, "YouTube link or your own file", ("yt-dlp and FFmpeg turn it into 16 kHz sound",))
    for x in xs:
        g.line(360, 70, 360, 88, "soft", 1.5)
        g.line(360, 88, x + cw / 2, 88, "soft", 1.5), g.line(x + cw / 2, 88, x + cw / 2, 108, "soft", 1.5, True)
    box(xs[0], 110, cw, 156, "Said", ("Finds the speech and its", "language, writes down", "each word with its time"), "Silero VAD, Parakeet,|Nemotron, Whisper, E5", "main")
    box(xs[1], 110, cw, 156, "Heard", ("Scores 527 kinds of sound", "every second, even when", "nobody speaks"), "CED audio tagger", "rest")
    box(xs[2], 110, cw, 156, "Odd", ("Marks what is present here", "and absent in the rest of", "the same recording"), "Conformal p-values,|false-alarm (FDR) control", "odd")
    for x in xs:
        g.line(x + cw / 2, 266, x + cw / 2, 284, "soft", 1.5), g.line(x + cw / 2, 284, 360, 284, "soft", 1.5)
    g.line(360, 284, 360, 304, "soft", 1.5, True)
    box(170, 306, 380, 66, "One database", ("PostgreSQL with pgvector",))
    qw = 166
    qs = [8 + k * (qw + 13.3) for k in range(4)]
    g.line(360, 372, 360, 390, "soft", 1.5)
    for x in qs:
        g.line(360, 390, x + qw / 2, 390, "soft", 1.5), g.line(x + qw / 2, 390, x + qw / 2, 410, "soft", 1.5, True)
    for x, title, lines in zip(qs, ("Find words", "Find a sound", "See what’s odd", "Ask anything"),
                               (("Meaning and exact", "words together,", "to the sentence"), ("Describe it:", "“glass breaking”,", "“crowd laughing”"),
                                ("Every flag names", "the sound and how", "sure it is"), ("Answers in your", "language, with the", "moments cited")), strict=True):
        box(x, 412, qw, 112, title, lines)
    g.save("how-it-works", theme)


if __name__ == "__main__":
    for theme, colors in THEMES.items():
        for draw in (odd_one_out, before_after, anomalies, languages, how_it_works):
            draw(colors, theme)
    print(*sorted(p.name for p in HERE.glob("*.svg")), sep="\n")
