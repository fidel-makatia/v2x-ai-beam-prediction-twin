"""Overlays for the P4 photoreal clip: captions, live labels on the hero car / truck / roadside units, a live
signal meter (AI beam vs reactive beam, from the ray-traced powers), and the results card. Dark cinematic panels.

Run:  python 10_video/composite.py            -> out_real/ frames + p4_v2x_beam_prediction.mp4
      python 10_video/composite.py 700 900     -> just those frames (look check)
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V = json.load(open(HERE / "video_data.json"))
SP = json.load(open(HERE / "screen_points.json"))
RA = json.load(open(ROOT / "06_ai/results.json"))
W, H = 1920, 1080
FONT, FONT_B = "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"
INK, SUB = (245, 246, 248), (190, 196, 206)
PANEL, PANEL_A = (12, 15, 22), 200
C = {"ai": (255, 120, 20), "re": (235, 240, 250), "truck": (230, 60, 50), "rsu": (60, 170, 255), "car": (255, 120, 20)}
A0, B0, C0, D0, E0, N = 1, 241, 661, 1141, 1561, 1800
FPSTEP = 3
plt.rcParams.update({"text.color": "#f0f2f5", "axes.labelcolor": "#f0f2f5", "xtick.color": "#d8dce2",
                     "ytick.color": "#d8dce2", "axes.edgecolor": "#8a909a"})


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def fade(f, f0, f1, ramp=12):
    if f < f0 or f > f1:
        return 0.0
    return float(min(1, (f - f0) / ramp + 0.001, (f1 - f) / ramp + 0.001))


def panel(img, xy, wh, a, radius=22, border=None):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    x, y = xy
    d.rounded_rectangle((x, y, x + wh[0], y + wh[1]), radius, fill=(*PANEL, int(PANEL_A * a)),
                        outline=(*border, int(255 * a)) if border else None, width=3 if border else 0)
    img.alpha_composite(ov)


def text(img, xy, s, size, a, color=INK, bold=False, anchor="la"):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(ov).text(xy, s, font=font(size, bold), fill=(*color, int(255 * a)), anchor=anchor)
    img.alpha_composite(ov)


def caption(img, f, f0, f1, title, sub=None):
    a = fade(f, f0, f1)
    if a <= 0:
        return
    ft, fs = font(54, True), font(34)
    w = max(ft.getlength(title), fs.getlength(sub) if sub else 0) + 90
    h = 118 if not sub else 180
    panel(img, (60, 50), (w, h), a)
    text(img, (105, 76), title, 54, a, bold=True)
    if sub:
        text(img, (105, 146), sub, 34, a, SUB)


def label(img, f, key, s, color, a, dx=40, dy=-80):
    p = SP.get(str(f), {}).get(key)
    if p is None or a <= 0:
        return
    x, y = p
    fl = font(32, True)
    w = fl.getlength(s) + 40
    lx, ly = min(max(x + dx, 20), W - w - 20), min(max(y + dy, 250), H - 90)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.line((x, y, lx + (0 if dx > 0 else w), ly + 28), fill=(*color, int(255 * a)), width=3)
    d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(*color, int(255 * a)))
    img.alpha_composite(ov)
    panel(img, (lx, ly), (w, 56), a, radius=16, border=color)
    text(img, (lx + 20, ly + 28), s, 32, a, color, bold=True, anchor="lm")


def meter(img, f, a):
    """Live signal of the hero car with the AI beam vs the reactive beam (ray-traced, 100 ms steps)."""
    if a <= 0:
        return
    st = (f - 1) // FPSTEP
    h = V["hero"]
    x0, y0, w, hh = W - 660, H - 330, 600, 250
    panel(img, (x0, y0), (w, hh), a)
    text(img, (x0 + 30, y0 + 22), "Signal at the car (SNR, dB)", 30, a, bold=True)
    lo, hi = -10, 40
    win = 100
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    gx0, gx1, gy0, gy1 = x0 + 30, x0 + w - 30, y0 + 75, y0 + hh - 25
    for v in (0, 20):
        yy = gy1 - (v - lo) / (hi - lo) * (gy1 - gy0)
        d.line((gx0, yy, gx1, yy), fill=(120, 126, 136, int(120 * a)), width=1)
    for key, col in (("reactive", C["re"]), ("ai", C["ai"])):
        if key == "reactive" and f < C0:
            continue
        pts = []
        for k in range(max(0, st - win), st + 1):
            v = h[key]["snr_db"][k] if k < len(h[key]["snr_db"]) else None
            if v is None:
                if len(pts) > 1:
                    d.line(pts, fill=(*col, int(255 * a)), width=4)
                pts = []
                continue
            xx = gx1 - (st - k) / win * (gx1 - gx0)
            pts.append((xx, gy1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (gy1 - gy0)))
        if len(pts) > 1:
            d.line(pts, fill=(*col, int(255 * a)), width=4)
    img.alpha_composite(ov)
    text(img, (gx0, gy0 - 6), "AI beam", 24, a, C["ai"], bold=True)
    if f >= C0:
        text(img, (gx0 + 130, gy0 - 6), "reactive beam", 24, a, C["re"], bold=True)
    text(img, (gx1, gy1 + 2), "now", 20, a, SUB, anchor="ra")
    text(img, (gx0, gy1 + 2), "-10 s", 20, a, SUB)


def footer(img):
    text(img, (W - 40, H - 30), "Simulation · I-5 San Diego geometry from OpenStreetMap · SUMO traffic · "
         "28 GHz ray tracing with NVIDIA Sionna RT · rendered in Blender Cycles", 22, 0.85, SUB, anchor="rm")


def card_image(fig):
    p = HERE / "_card.png"
    fig.savefig(p, dpi=100, transparent=True)
    plt.close(fig)
    return Image.open(p).convert("RGBA")


def results_card():
    s = V["stats"]
    names = ["Reactive\n(last best beam)", "GPS steering\n(geometry)", "AI, 1 beam", "AI, top-3 beams"]
    keys = ["last_beam", "geometric", "ai_top1", "ai_top3"]
    acc = [s[k]["acc"] for k in keys]
    loss = [s[k]["loss"] for k in keys]
    cols = ["#c9ced6", "#4aa3ff", "#ff7814", "#ffb070"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8))
    y = np.arange(4)
    axs[0].barh(y, acc, color=cols)
    axs[1].barh(y, loss, color=cols)
    for i in range(4):
        axs[0].text(acc[i] + 1, y[i], f"{acc[i]:.0f} %", va="center", fontsize=20, fontweight="bold")
        axs[1].text(loss[i] + 0.05 * max(loss), y[i], f"{loss[i]:.1f} dB", va="center", fontsize=20, fontweight="bold")
    axs[0].set_yticks(y, names, fontsize=19)
    axs[1].set_yticks(y, [""] * 4)
    axs[0].set_xlabel("picks the best beam 100 ms ahead (%)", fontsize=17)
    axs[1].set_xlabel("signal lost vs the best beam (dB, lower is better)", fontsize=17)
    axs[0].set_xlim(0, 115)
    axs[1].set_xlim(0, max(loss) * 1.3)
    for ax in axs:
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=15)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    fig.tight_layout()
    return card_image(fig)


def show_card(img, card, a, title, sub):
    if a <= 0:
        return
    cw, ch = card.size
    pw, ph = cw + 80, ch + 190
    x0, y0 = (W - pw) // 2, (H - ph) // 2 + 10
    panel(img, (x0, y0), (pw, ph), a)
    text(img, (x0 + 50, y0 + 35), title, 48, a, bold=True)
    text(img, (x0 + 50, y0 + 100), sub, 30, a, SUB)
    c = card.copy()
    c.putalpha(c.getchannel("A").point(lambda v: int(v * a)))
    img.alpha_composite(c, (x0 + 40, y0 + 160))


def overlay(img, f, cards):
    s = V["stats"]
    ev = 1 + FPSTEP * V["event_video_step"]
    caption(img, f, 20, B0 - 5, "Interstate 5, downtown San Diego",
            "every car talks to roadside radios at 28 GHz, using beams narrower than a lane")
    for site in V["sites"]:
        label(img, f, f"rsu{site['id']}", "roadside unit", C["rsu"], fade(f, 70, B0 - 5), dx=-40, dy=-90)
    caption(img, f, B0 + 5, C0 - 5, "The beam has to follow the car",
            "at 100 km/h it crosses a beam in a fraction of a second")
    label(img, f, "hero", "connected car", C["car"], fade(f, B0 + 20, C0 - 20), dx=60, dy=-110)
    caption(img, f, C0 + 5, ev - 30, "Today: react after the signal drops",
            "white = keep the last beam that measured best (one report old)")
    label(img, f, "blocker", "truck", C["truck"], fade(f, ev - 150, ev + 120), dx=-60, dy=-120)
    caption(img, f, ev - 25, D0 - 5, "The truck cuts the link. The AI already switched.",
            "orange = beam the AI predicted from the last 1.2 s · same ray-traced radio channel")
    meter(img, f, fade(f, B0 + 30, D0 - 5))
    caption(img, f, D0 + 5, E0 - 5, f"Held-out road segment, {s['blockage_auc']:.2f} blockage-warning AUC",
            "each blue beam: a connected car's best beam, recomputed every 100 ms")
    show_card(img, cards["res"], fade(f, E0 + 5, N + 20), "Result: southern 40 % of the corridor, never trained on",
              f"25 % trucks · model runs in {s['latency_ms']['64']:.1f} ms for 64 cars ({s['latency_ms']['device']}, PyTorch)")
    footer(img)


def main():
    src, out = HERE / "renders_real", HERE / "out_real"
    out.mkdir(exist_ok=True)
    cards = {"res": results_card()}
    only = [int(a) for a in sys.argv[1:] if a.isdigit()]
    for f in only or range(1, N + 1):
        g = f
        while not (src / f"frame_{g:04d}.png").exists() and g > 1:     # rendered with --fstep: hold the last frame
            g -= 1
        img = Image.open(src / f"frame_{g:04d}.png").convert("RGBA")
        if img.size != (W, H):
            img = img.resize((W, H))
        overlay(img, f, cards)
        img.convert("RGB").save(out / f"{f:04d}.png")
    if not only:
        mp4 = HERE / "p4_v2x_beam_prediction.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(out / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)], check=True)
        print("wrote", mp4)


if __name__ == "__main__":
    main()
