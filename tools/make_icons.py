"""Build the app icons: a beveled, rounded tile (like modern desktop app icons) with the heart render on it.

usage: python -I make_icons.py <heart render PNG with alpha> <icons output folder>
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops

src, out = sys.argv[1], sys.argv[2]
heart = Image.open(src).convert("RGBA")
heart = heart.crop(heart.getbbox())

def lerp(a, b, t): return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))

def tile(size, rounded=True, margin=0.05, heart_frac=0.70):
    S = size * 4                                     # supersample for smooth edges
    m = int(S * margin) if rounded else 0
    box = (m, m, S - m, S - m); w = S - 2 * m
    rad = int(w * 0.23) if rounded else 0
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle(box, rad, fill=255)

    # vertical gradient: lighter steel-blue at the top, deep navy at the bottom
    top, bot = (47, 84, 150), (9, 17, 38)
    g = np.linspace(0, 1, S)[:, None]
    grad = (np.array(top)[None, None, :] * (1 - g[..., None]) + np.array(bot)[None, None, :] * g[..., None])
    grad = np.repeat(grad, S, axis=1).astype(np.uint8)
    face = Image.fromarray(grad, "RGB").convert("RGBA")

    # soft cyan glow behind the heart
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    r = int(w * 0.34); c = S // 2
    ImageDraw.Draw(glow).ellipse((c - r, c - r + w * 0.03, c + r, c + r + w * 0.03), fill=(56, 189, 248, 110))
    face = Image.alpha_composite(face, glow.filter(ImageFilter.GaussianBlur(w * 0.09)))

    # glossy sheen on the upper half
    sheen = Image.new("L", (S, S), 0)
    ImageDraw.Draw(sheen).ellipse((m - w * 0.25, m - w * 0.75, S - m + w * 0.25, m + w * 0.42), fill=46)
    sheen = sheen.filter(ImageFilter.GaussianBlur(w * 0.04))
    face = Image.alpha_composite(face, Image.merge("RGBA", (Image.new("L", (S, S), 255),) * 3 + (sheen,)))

    if rounded:
        # bevel: light rim along the top edge, dark rim along the bottom edge
        d = max(2, int(w * 0.025))
        top_rim = ImageChops.subtract(mask, ImageChops.offset(mask, 0, d)).filter(ImageFilter.GaussianBlur(d * 0.8))
        bot_rim = ImageChops.subtract(mask, ImageChops.offset(mask, 0, -d)).filter(ImageFilter.GaussianBlur(d * 0.8))
        face = Image.alpha_composite(face, Image.merge("RGBA", (Image.new("L", (S, S), 255),) * 3 + (top_rim.point(lambda v: int(v * 0.55)),)))
        face = Image.alpha_composite(face, Image.merge("RGBA", (Image.new("L", (S, S), 0),) * 3 + (bot_rim.point(lambda v: int(v * 0.6)),)))
        # thin inner edge line for definition
        edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(5))).filter(ImageFilter.GaussianBlur(1.5))
        face = Image.alpha_composite(face, Image.merge("RGBA", (Image.new("L", (S, S), 255),) * 3 + (edge.point(lambda v: int(v * 0.18)),)))

    # the heart, with a soft contact shadow so it sits on the tile
    hw = int(w * heart_frac); hh = int(heart.height * hw / heart.width)
    if hh > w * heart_frac: hh = int(w * heart_frac); hw = int(heart.width * hh / heart.height)
    hp = heart.resize((hw, hh), Image.LANCZOS)
    pos = ((S - hw) // 2, (S - hh) // 2 + int(w * 0.01))
    shadow_a = hp.split()[3].point(lambda v: int(v * 0.55))
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    shadow.paste(Image.new("RGBA", hp.size, (0, 0, 0, 255)), (pos[0], pos[1] + int(w * 0.035)), shadow_a)
    face = Image.alpha_composite(face, shadow.filter(ImageFilter.GaussianBlur(w * 0.03)))
    face.alpha_composite(hp, pos)

    out_img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    if rounded:
        # subtle drop shadow under the whole tile
        ds = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        ds.paste(Image.new("RGBA", (S, S), (0, 0, 0, 150)), (0, int(w * 0.02)), mask)
        out_img = Image.alpha_composite(out_img, ds.filter(ImageFilter.GaussianBlur(w * 0.025)))
        face.putalpha(mask)
    out_img = Image.alpha_composite(out_img, face)
    return out_img.resize((size, size), Image.LANCZOS)

os.makedirs(out, exist_ok=True)
tile(512).save(os.path.join(out, "icon-512.png"))
tile(192).save(os.path.join(out, "icon-192.png"))
tile(64, margin=0.03, heart_frac=0.80).save(os.path.join(out, "favicon-64.png"))
tile(256, margin=0.03, heart_frac=0.80).save(os.path.join(out, "favicon.ico"), sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (256, 256)])
# full-bleed squares for platforms that apply their own mask (Android adaptive icons, iOS)
tile(512, rounded=False, heart_frac=0.62).save(os.path.join(out, "icon-512-maskable.png"))
tile(180, rounded=False, heart_frac=0.72).convert("RGB").save(os.path.join(out, "apple-touch-icon.png"))
print(sorted(os.listdir(out)))
