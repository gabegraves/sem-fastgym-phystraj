"""Render the two report figures with Pillow and the Lato font family."""

import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plots"
OUT.mkdir(exist_ok=True)
paths = json.loads((ROOT / "example/paths.json").read_text())
master = json.loads((ROOT / "results/cv5_master_summary.json").read_text())


def metric(method, budget):
    return (
        master[method]["regimes"]["open_m2"]["budgets"][str(budget)]["macro40_success"]
        * 100
    )


@lru_cache(None)
def font(size, weight="Regular"):
    return ImageFont.truetype(f"Lato-{weight}.ttf", size)


@lru_cache(None)
def micro(mode, index):
    z, x, y = paths[f"fold0_{mode}"][index - 1]
    return Image.open(
        ROOT / "example" / f"img_Z{20 * z}_X{60 * x}_Y{60 * y}.png"
    ).convert("RGB")


ink = "#112e3b"
dim = "#415866"
green = "#006d65"
orange = "#9c461f"
white = "#ffffff"


def replay():
    im = Image.new("RGB", (1836, 735), white)
    d = ImageDraw.Draw(im)
    for j, (mode, name, col) in enumerate(
        [("jump", "Joint", green), ("full13", "Single axis", orange)]
    ):
        y = 4 + 368 * j
        stop = len(paths[f"fold0_{mode}"])
        d.rectangle((0, y, 12, y + 342), fill=col)
        d.text((40, y + 132), name, col, font(45, "Heavy"), anchor="lm")
        d.text((40, y + 195), f"{stop} frames", dim, font(37), anchor="lm")
        for k, fr in enumerate([1, 3, 4, stop]):
            x = 325 + k * 381
            img = micro(mode, fr)
            im.paste(img.crop((8, 38, 380, 326)), (x, y))
            label = ["Start", "Frame 3", "Frame 4", f"Stop  /  {fr}"][k]
            d.text(
                (x + 186, y + 322),
                label,
                col if k == 3 else ink,
                font(37, "Bold"),
                anchor="mm",
            )
    im.save(OUT / "replay.png")


def bars():
    im = Image.new("RGB", (1836, 650), white)
    d = ImageDraw.Draw(im)
    for j, cap in enumerate([10, 25]):
        x = 444 + 720 * j
        d.text((x, 32), f"{cap} frames", ink, font(48, "Heavy"), anchor="lm")
        for a in [0, 50, 100]:
            xx = x + 6 * a
            d.line([(xx, 88), (xx, 572)], "#c9d6da", 3)
            d.text((xx, 612), str(a) + "%", dim, font(34), anchor="mm")
        for i, (m, label, col) in enumerate(
            [
                ("phys40_v2_jump", "Joint moves", green),
                ("bayes_quad_physics", "Quadratic search", "#496886"),
                ("phys40_v2_full13", "Single axis", orange),
                ("ppo_plain47_oof", "Local PPO", "#756c66"),
                ("pretrained_ppo_all40_ref", "Organizer PPO", "#64557b"),
            ]
        ):
            y = 129 + 98 * i
            if j == 0:
                d.text((0, y), label, ink, font(43, "Bold"), anchor="lm")
                d.text(
                    (0, y + 42),
                    ["PhysTraj", "Joint moves", "PhysTraj", "Single axis", "All volumes, single axis"][i],
                    dim,
                    font(32),
                    anchor="lm",
                )
            val = metric(m, cap)
            end = x + 6 * val
            d.rectangle((x, y - 17, end, y + 40), fill=col)
            label = f"{val:.2f}%"
            face = font(41, "Heavy")
            inside = end - x >= d.textlength(label, font=face) + 32
            d.text(
                (end - 16 if inside else end + 16, y + 10),
                label,
                white if inside else col,
                face,
                anchor="rm" if inside else "lm",
            )
    im.save(OUT / "budgets.png")


if __name__ == "__main__":
    replay()
    bars()
