"""Renders the profile's looping artwork.
Usage: python tools/render.py <Geist variable .ttf> <out dir> [scene ...] [--still]
Needs numpy, scipy and pillow. Every form is a ring of square frames that twists as it goes round.
A square looks the same after a quarter turn, so one quarter turn of twist is a seamless loop."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, pathlib, multiprocessing as mp
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont

BG = np.array([13, 17, 23]) / 255          # GitHub's dark canvas, so the edges disappear
COOL, WARM = np.array([.62, .80, 1.0]), np.array([1.0, .47, .16])
FPS = 20

def rot(ax, a):
    c, s = np.cos(a), np.sin(a); i, j = [(1, 2), (2, 0), (0, 1)][ax]
    m = np.eye(3); m[i, i] = m[j, j] = c; m[i, j] = -s; m[j, i] = s; return m

# ring: centre, tilt (x, y, z), radius, section half-size, frames, quarter turns, direction
SCENES = {
    "hero": dict(size=(1280, 720), centre=(895, 362), zoom=268, frames=140, gain=1.7, light=(1.0, .55, .5),
                 rings=[((0, 0, 0), (1.02, .42, .25), 1.0, .46, 230, 3, 1)],
                 text=[("Aadil Miya", 60, 590, 92, 500, 1.0), ("Full stack developer, Kathmandu", 65, 648, 30, 400, .66)]),
    "hero-mobile": dict(size=(720, 900), centre=(365, 350), zoom=228, frames=140, gain=1.8, light=(.8, .6, .5),
                 rings=[((0, 0, 0), (1.02, .42, .25), 1.0, .46, 200, 3, 1)],
                 text=[("Aadil Miya", 40, 790, 104, 500, 1.0), ("Full stack developer, Kathmandu", 45, 852, 38, 400, .66)]),
    # three linked rings for Dorashop's three repositories, two for Laragram's two
    "dorashop": dict(size=(800, 500), centre=(400, 250), zoom=205, frames=100, gain=1.7, light=(.9, .5, .6),
                 rings=[((-.95, 0, 0), (1.15, .3, 0), .62, .17, 110, 3, 1), ((0, 0, 0), (.25, .5, 0), .62, .17, 110, 3, -1), ((.95, 0, 0), (1.15, -.3, 0), .62, .17, 110, 3, 1)], text=[]),
    "laragram": dict(size=(800, 500), centre=(400, 250), zoom=205, frames=100, gain=1.7, light=(.9, .5, .6),
                 rings=[((-.46, 0, 0), (1.1, .35, 0), .8, .22, 140, 3, 1), ((.46, 0, 0), (.3, .55, 0), .8, .22, 140, 3, -1)], text=[]),
}

def samples(sc, t):
    pts, wts = [], []
    for c, tilt, R, h, n, q, d in sc["rings"]:
        m = rot(0, tilt[0]) @ rot(1, tilt[1]) @ rot(2, tilt[2])
        def place(u, a, b):
            tw = d * (q * u / 4 + t * np.pi / 2)
            r = R + a * np.cos(tw) - b * np.sin(tw); z = a * np.sin(tw) + b * np.cos(tw)
            return np.stack([r * np.cos(u), r * np.sin(u), z], -1).reshape(-1, 3) @ m.T + c
        k = int(sc["zoom"] * h * 2.6); s = (np.arange(k) + .5) / k * 2 - 1
        u = np.arange(n)[:, None] * 2 * np.pi / n
        for a, b in ((s, 1), (s, -1), (1, s), (-1, s)):
            pts.append(place(u, a * h * np.ones_like(s), b * h * np.ones_like(s))); wts.append(np.full(n * k, 1 / 2.6))
        k = int(sc["zoom"] * R * 9); u = np.arange(k) * 2 * np.pi / k     # the four edges running round
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            pts.append(place(u, a * h, b * h)); wts.append(np.full(k, .9))
    return np.concatenate(pts), np.concatenate(wts)

def render(name, t, font):
    sc = SCENES[name]; W, H = sc["size"]; P, w = samples(sc, t)
    persp = 4.2 / (4.2 - P[:, 2])                         # +z faces the camera
    x = sc["centre"][0] + P[:, 0] * persp * sc["zoom"]; y = sc["centre"][1] - P[:, 1] * persp * sc["zoom"]
    z = P[:, 2]; zr = np.abs(z).max()
    key = np.exp(-((P - np.array(sc["light"])) ** 2).sum(1) / .42)
    depth = .2 + .8 * ((z + zr) / (2 * zr)) ** 1.6
    cool, warm = w * depth * .30, w * key * 1.25
    L = 9; coc = np.abs(z - .45 * zr) / (1.45 * zr); f = np.clip(coc, 0, 1) * (L - 1)   # blur layers by defocus
    i0 = np.minimum(f.astype(int), L - 2); fr = f - i0
    pad = 24; w2, h2 = W + 2 * pad, H + 2 * pad
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - xi, y - yi
    ok = (xi >= -pad) & (xi < W + pad - 1) & (yi >= -pad) & (yi < H + pad - 1)
    img = np.zeros((2, h2, w2)); acc = np.zeros((2, L, h2 * w2))
    base = (yi + pad) * w2 + xi + pad
    for c, col in enumerate((cool, warm)):
        for dl, lw in ((0, 1 - fr), (1, fr)):
            for o, bw in ((0, (1-fx)*(1-fy)), (1, fx*(1-fy)), (w2, (1-fx)*fy), (w2+1, fx*fy)):
                acc[c] += np.bincount(((i0 + dl) * h2 * w2 + base + o)[ok], (col * lw * bw)[ok], L * h2 * w2).reshape(L, -1)
        for l in range(L):
            layer = acc[c, l].reshape(h2, w2)
            img[c] += gaussian_filter(layer, .35 + (l / (L - 1)) ** 1.3 * 7.5 * sc["zoom"] / 560, truncate=3)
        img[c] += .10 * gaussian_filter(img[c], 9) + .10 * gaussian_filter(img[c], 34)
    img = img[:, pad:-pad, pad:-pad] * sc["gain"]
    rgb = 1 - np.exp(-(img[0][..., None] * COOL + img[1][..., None] * WARM) * 1.5)
    rgb = BG + (1 - BG) * rgb
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8))
    for s, tx, ty, size, wt, op in sc["text"]:
        ft = ImageFont.truetype(font, size); ft.set_variation_by_axes([wt])
        mask = Image.new("L", im.size); ImageDraw.Draw(mask).text((tx, ty), s, 255, ft, anchor="ls")
        im.paste((240, 244, 250), mask=mask.point(lambda v: int(v * op)))
    return im

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--still"]; font, out = args[0], pathlib.Path(args[1]); names = args[2:] or list(SCENES)
    # each worker needs about 600 MB, hence the cap
    with mp.Pool(min(6, os.cpu_count() or 1)) as pool:
        for n in names:
            if "--still" in sys.argv:
                render(n, 0, font).save(out / f"{n}.png"); continue
            N = SCENES[n]["frames"]
            fr = pool.starmap(render, [(n, i / N, font) for i in range(N)], chunksize=2)
            fr[0].save(out / f"{n}.webp", save_all=True, append_images=fr[1:], duration=1000 // FPS, loop=0, quality=62, method=3)
            fr[0].save(out / f"{n}-still.webp", quality=88)
            print(n, (out / f"{n}.webp").stat().st_size // 1024, "KB", flush=True)
