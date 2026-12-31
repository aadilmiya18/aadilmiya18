"""Renders the profile as one continuous thread sculpture, cut into slices that join edge to edge.
Usage: python tools/scroll.py <Geist .ttf> <out dir> <wide|phone> [slice ...] [--still]
A square tube of threads runs down the page and swells into a cage around each screen. Slices load
separately and cannot stay in step, so all motion fades to nothing at the seams."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, pathlib, functools, multiprocessing as mp
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import render as R

SHOTS = pathlib.Path(__file__).resolve().parent / "shots"
FONT = sys.argv[1] if len(sys.argv) > 1 else ""
EMBER = (1.0, .47, .16)
# slice: (kind, title, sentence, status, light colour the screen throws on the threads)
SLICES = [
 ("hero", "hero"),
 ("work", "work"),
 ("noor", "card", "Noor Al-Quran", "The whole Quran to read and hear, each word lit as it is recited. English and Nepali translations, prayer times, offline reading.", "Nuxt, Laravel, MySQL, Redis", "Live", (1.0, .78, .38)),
 ("himalaya", "card", "Himalaya", "A shared walk through the real Annapurna region at 1:1 scale, built from open map data. Trek with friends, or ride from Kathmandu to Pokhara.", "Three.js, multiplayer", "In development", (1.0, .52, .42)),
 ("droneshow", "card", "Drone Show", "Add a name and a photo, and thousands of drones draw them in the night sky.", "JavaScript", "Live", (.60, .45, 1.0)),
 ("casezero", "card", "CaseZero", "A first-person detective game. Episode one is playable from start to finish.", "Unity, Android", "In development", (1.0, .55, .28)),
 ("guffadi", "card", "Guffadi Imposter", "A Nepali party word game for one shared phone. Works offline.", "Vue PWA", "Live", (1.0, .42, .40)),
 ("vyra", "card", "Echoes of Vyra", "Sci-fi exploration on a moon that hums. Chapter one is playable to its ending.", "Unity, Android", "In development", (.35, 1.0, .85)),
 ("railnation", "card", "RailNation", "Lay track, switch points and keep the trains running.", "Unity, Android", "In development", (.45, .68, 1.0)),
 ("wildfrontier", "card", "WildFrontier", "Wake springs and plant trees to bring a dead island back to life.", "Unity, Android", "In development", (.62, 1.0, .42)),
 ("end", "end"),
]
NAMES = [s[0] for s in SLICES]
WORK = [("Sociair", "Junior full stack developer", "January 2026 to now", "Lead contributor to the website builder's shared package, and builder of nearly all of its Nuxt storefront. Also checkout, split payments, point of sale, attendance and leave."),
        ("Ambition Guru", "Intern, then trainee", "September 2024 to December 2025", "Sole developer of the Sangrila Books website. Also mentor matching, a LiveKit room for talking with AI, and language-learning APIs.")]
LAYOUT = {
 "wide":  dict(W=846, px=1280, seam=423, H=dict(hero=476, work=440, card=440, end=250), swing=172, card=(452, 272), cage=205, thin=26, cy=220),
 "phone": dict(W=390, px=780, seam=318, H=dict(hero=488, work=640, card=565, end=230), swing=-123, card=(318, 196), cage=140, thin=20, cy=178)}

def geometry(mode):
    """Tube centre, half-size, twist and motion envelope for every point down the whole page."""
    L = LAYOUT[mode]; tops, y = [], 0
    for s in SLICES: tops.append(y); y += L["H"][s[1]]
    return L, tops, y

def side(i, mode): return (1 if i % 2 == 0 else -1) if mode == "wide" else 1

def tube(i, mode, yl):
    """yl: positions within slice i. The path is the same curve, value and slope, on both sides of a seam."""
    L = LAYOUT[mode]; kind = SLICES[i][1]; H = L["H"][kind]; s = yl / H
    bump = np.sin(np.pi * np.clip(s, 0, 1)) ** 2; near = np.exp(-((yl - L["cy"]) / (L["cy"] * .56)) ** 4)
    cx = L["seam"] + (side(i, mode) * L["swing"] * bump if kind == "card" else 0)
    if kind == "card" and mode == "phone":
        e = np.clip((yl - L["cy"]) / (H - L["cy"]), 0, 1); u = np.clip(yl / L["cy"], 0, 1); sm = lambda q: q * q * (3 - 2 * q)
        cx = L["seam"] + L["swing"] * np.where(yl < L["cy"], sm(u), 1 - sm(np.clip(e * 1.35, 0, 1)))
    if kind == "work" and mode == "wide": cx = L["seam"] - 26 * bump
    w = L["thin"] + (L["cage"] - L["thin"]) * near * np.clip(bump * 1.6, 0, 1) if kind == "card" else np.full_like(yl, L["thin"], float)
    return cx, w, bump

@functools.lru_cache(4)
def font(size, wt):
    f = ImageFont.truetype(FONT, size); f.set_variation_by_axes([wt]); return f

def tube_samples(i, mode, t):
    """Points of the tube near slice i, including the overhang from its neighbours."""
    L, tops, _ = geometry(mode); K = L["px"] / L["W"]; out = []
    for j in (i - 1, i, i + 1):
        if not 0 <= j < len(SLICES): continue
        H = L["H"][SLICES[j][1]]; n = round(H / 4.2); yl = (np.arange(n) + .5) * H / n
        if j == i - 1: yl = yl[yl > H - 90]
        if j == i + 1: yl = yl[yl < 90]
        def at(yl, a, b):
            cx, w, env = tube(j, mode, yl); yy = tops[j] + yl
            tw = yy * .0105 + env * .5 * np.sin(2 * np.pi * t)
            x = cx + w * (a * np.cos(tw) - b * np.sin(tw)); z = w * (a * np.sin(tw) + b * np.cos(tw))
            fade = np.ones_like(yl)
            if j == 0: fade = np.clip((yl / H - .52) / .42, 0, 1) ** 1.5
            if j == len(SLICES) - 1: fade = np.clip(1 - (yl / H) / .72, 0, 1) ** 1.3
            return np.stack(np.broadcast_arrays(x, tops[j] - tops[i] + yl + z * .30, z, w, fade), -1).reshape(-1, 5)
        _, ws, _ = tube(j, mode, yl); step = np.ceil(ws / L["cage"] * 6).astype(int)      # sample each frame in proportion to its size
        for g in np.unique(step):
            yg, wg = yl[step == g], ws[step == g]; m = int(g / 6 * L["cage"] * K * 2 * 1.25); s = (np.arange(m) + .5) / m * 2 - 1
            Y = np.repeat(yg[:, None], m, 1); dens = np.repeat((wg / (g / 6 * L["cage"]))[:, None], m, 1).ravel() * .64
            for a, b in ((s, 1), (s, -1), (1, s), (-1, s)):
                p = at(Y, np.broadcast_to(a, Y.shape), np.broadcast_to(b, Y.shape)); out.append(np.c_[p, dens])
        yf = np.arange(0, H, .22 / K * 2); yf = yf[(yf > H - 90) if j == i - 1 else (yf < 90) if j == i + 1 else slice(None)]
        for a in (-1, 1):
            for b in (-1, 1): out.append(np.c_[at(yf, np.full_like(yf, a), np.full_like(yf, b)), np.full(len(yf), .34)])
    return np.concatenate(out)

def splat(x, y, w, blur, W, H, sig, levels=5):
    """Adds soft points to an image. Works only on the columns in use, with one pass per colour."""
    pad = 30; h2 = H + 2 * pad; full = np.zeros((h2, W + 2 * pad, w.shape[1]), np.float32)
    ok = (x >= -pad) & (x < W + pad - 1) & (y >= -pad) & (y < H + pad - 1); x, y, w, blur = x[ok], y[ok], w[ok].astype(np.float32), blur[ok]
    if not len(x): return full[pad:-pad, pad:-pad]
    x0 = max(-pad, int(x.min()) - 60); w2 = min(W + pad, int(x.max()) + 62) - x0
    f = np.clip(blur, 0, 1) * (levels - 1); i0 = np.minimum(f.astype(int), levels - 2); fr = (f - i0).astype(np.float32)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = (x - xi).astype(np.float32), (y - yi).astype(np.float32)
    base = (i0 * h2 + yi + pad) * w2 + xi - x0; n = levels * h2 * w2
    idx = np.concatenate([base + dl * h2 * w2 + o for dl in (0, 1) for o in (0, 1, w2, w2 + 1)])
    bw = np.concatenate([lw * b for lw in (1 - fr, fr) for b in ((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy)])
    for c in range(w.shape[1]):
        acc = np.bincount(idx, np.tile(w[:, c], 8) * bw, n).astype(np.float32).reshape(levels, h2, w2)
        im = sum(gaussian_filter(acc[l], .4 + (l / (levels - 1)) ** 1.3 * sig, truncate=3) for l in range(levels))
        sm = gaussian_filter(im[::4, ::4], 26 / 4, truncate=2.5); wide = np.asarray(Image.fromarray(sm).resize((w2, h2), Image.BILINEAR))
        full[:, x0 + pad:x0 + pad + w2, c] = im + .12 * gaussian_filter(im, 7, truncate=2.5) + .10 * wide
    return full[pad:-pad, pad:-pad]

@functools.lru_cache(4)
def card(i, mode):
    """The screen, hung in perspective. Returns premultiplied-free RGBA the size of the slice, plus its glow."""
    L = LAYOUT[mode]; K = L["px"] / L["W"]; q = 2; n = NAMES[i]; W, H = L["px"], round(L["H"]["card"] * K)
    f = SHOTS / f"{n}-close.webp"; f = f if f.exists() else SHOTS / f"{n}.webp"
    im = Image.open(f).convert("RGB"); cw, ch = [round(v * K * q) for v in L["card"]]
    k = max(cw / im.width, ch / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    top = 0 if n in ("droneshow", "guffadi") else (im.height - ch) // 2; im = im.crop(((im.width - cw) // 2, top, (im.width - cw) // 2 + cw, top + ch))
    m = Image.new("L", (cw, ch)); ImageDraw.Draw(m).rounded_rectangle((0, 0, cw - 1, ch - 1), 13 * K * q, 255)
    edge = Image.new("L", (cw, ch)); ImageDraw.Draw(edge).rounded_rectangle((1, 1, cw - 2, ch - 2), 13 * K * q, outline=120, width=round(1.4 * q)); im.paste((255, 255, 255), mask=edge); im.putalpha(m)
    sd = side(i, mode); a = -.26 * sd if mode == "wide" else -.16 * (1 if i % 2 else -1); tilt = .05; F = 1500
    cx = (L["seam"] + sd * L["swing"]) * K; cy = L["cy"] * K; quad = []
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = u * L["card"][0] / 2, v * L["card"][1] / 2; z = x * np.sin(a) + y * tilt; p = F / (F - z); quad.append(((x * np.cos(a) * p) * K + cx, y * p * K + cy))
    A, B = [], []
    for (X, Y), (u, v) in zip([(x * q, y * q) for x, y in quad], ((0, 0), (cw, 0), (cw, ch), (0, ch))):
        A += [[X, Y, 1, 0, 0, 0, -u * X, -u * Y], [0, 0, 0, X, Y, 1, -v * X, -v * Y]]; B += [u, v]
    big = im.transform((W * q, H * q), Image.PERSPECTIVE, np.linalg.solve(np.array(A), np.array(B)), Image.BICUBIC).resize((W, H), Image.LANCZOS)
    return np.asarray(big, float) / 255

def wrap(d, s, f, width):
    out, cur = [], ""
    for w in s.split():
        if d.textlength(f"{cur} {w}".strip(), font=f) > width: out.append(cur); cur = w
        else: cur = f"{cur} {w}".strip()
    return out + [cur]

@functools.lru_cache(4)
def labels(i, mode):
    L = LAYOUT[mode]; K = L["px"] / L["W"]; s = SLICES[i]; W, H = L["px"], round(L["H"][s[1]] * K); im = Image.new("RGBA", (W, H), (236, 241, 248, 0)); d = ImageDraw.Draw(im)
    def put(x, y, t, size, wt, col, width=None, lead=1.45):
        f = font(round(size * K), wt)
        for ln in (wrap(d, t, f, width * K) if width else [t]): d.text((x * K, y * K), ln, col, f, anchor="ls"); y += size * lead
        return y
    hi, mid, em = (240, 244, 250, 255), (172, 184, 199, 255), (245, 168, 108, 255); wide = mode == "wide"
    if s[1] == "hero":
        if wide: put(40, 392, "Aadil Miya", 61, 500, hi); put(43, 430, "Full stack developer, Kathmandu", 20, 400, mid)
        else: put(18, 418, "Aadil Miya", 53, 500, hi); put(20, 452, "Full stack developer, Kathmandu", 19, 400, mid)
    elif s[1] == "work":
        for k, (a, role, when, txt) in enumerate(WORK):
            x, y, w = ((40, 512)[k], 118, 294) if wide else (18, 72 + 300 * k, 262)
            y = put(x, y, a, 37 if wide else 34, 550, hi, lead=.92); y = put(x, y, role, 15.5, 500, em); y = put(x, y, when, 15.5, 400, mid) + 10; put(x, y, txt, 16, 400, (205, 214, 225, 255), w, 1.55)
    elif s[1] == "card":
        _, _, title, txt, stack, status, _ = s
        if wide:
            x = 40 if side(i, mode) > 0 else 590; w = 214 if x == 40 else 226; f = font(round(38 * K), 550); lines = wrap(d, title, f, w * K); tl = wrap(d, txt, font(round(16 * K), 400), w * K)
            y = 220 - (len(lines) * 40 + len(tl) * 24.5 + 62) / 2 + 32; y = put(x, y, title, 38, 550, hi, w, 1.05) - 6; y = put(x, y, txt, 16, 400, (205, 214, 225, 255), w, 1.53) + 10
        else: x = 18; y = put(x, 350, title, 31, 550, hi, lead=1.0); y = put(x, y, txt, 15.5, 400, (205, 214, 225, 255), 268, 1.5) + 6
        y = put(x, y, stack, 14.5, 400, mid); put(x, y, status, 14.5, 550, em)
    a = np.asarray(im, float) / 255; sh = gaussian_filter(np.asarray(im.getchannel("A").filter(ImageFilter.MaxFilter(9)), float) / 255, 9 * K)
    return a, np.clip(sh * 1.5, 0, .86)[..., None]      # letters, and a soft clearing so threads never cross them

def frame(i, mode, t):
    L = LAYOUT[mode]; K = L["px"] / L["W"]; s = SLICES[i]; kind = s[1]; W, H = L["px"], round(L["H"][kind] * K)
    p = tube_samples(i, mode, t); x, y, z, w, fade, d = p.T
    HH = L["H"][kind]; pulse = np.exp(-((y - t * (HH + 160) + 80) / 34) ** 2) * np.sin(np.pi * np.clip(y / HH, 0, 1)) ** 2
    zn = z / np.maximum(w, 1); front = z > 0; base = d * fade * (.55 + .45 * zn) * (.62 if kind != "card" else .5)
    col = base[:, None] * np.array(R.COOL) * .60 + (d * fade * pulse * .9)[:, None] * np.array(EMBER)
    if kind == "card":
        c = L["seam"] + side(i, mode) * L["swing"]; glow = np.exp(-(((x - c) / 235) ** 2 + ((y - L["cy"]) / 135) ** 2) ** 1.5) if mode == "wide" else np.exp(-(((x - c) / 165) ** 2 + ((y - L["cy"]) / 105) ** 2) ** 1.5)
        col += (d * (.45 + .3 * np.abs(zn)) * glow)[:, None] * np.array(s[6]) * 1.05
    blur = np.clip(np.abs(z) / 260 * (1 if kind == "card" else .3), 0, 1); gain = 1.55
    bk = splat(x[~front] * K, y[~front] * K, col[~front], blur[~front], W, H, 6); fr = splat(x[front] * K, y[front] * K, col[front], blur[front], W, H, 6)
    if kind == "hero":
        name = "hero" if mode == "wide" else "hero-mobile"; sc = R.SCENES[name]; P, ww = R.samples(sc, t); k = W / sc["size"][0]; pp = 4.2 / (4.2 - P[:, 2]); zz = P[:, 2]; zr = np.abs(zz).max()
        key = np.exp(-((P - np.array(sc["light"])) ** 2).sum(1) / .42); dp = .2 + .8 * ((zz + zr) / (2 * zr)) ** 1.6
        c = (ww * dp * .30)[:, None] * np.array(R.COOL) + (ww * key * 1.25)[:, None] * np.array(EMBER)
        fr = fr + splat((sc["centre"][0] + P[:, 0] * pp * sc["zoom"]) * k, (sc["centre"][1] - P[:, 1] * pp * sc["zoom"]) * k, c, np.abs(zz - .45 * zr) / (1.45 * zr), W, H, 7.5 * sc["zoom"] * k / 560, 9) * sc["gain"] * 1.5 / gain
    lab, clear = labels(i, mode); tone = lambda v: 1 - np.exp(-v * gain)
    img = R.BG + (1 - R.BG) * tone(bk) * (1 - clear)
    if kind == "card":
        c = card(i, mode); a = c[..., 3:]; halo = gaussian_filter(c[..., 3], 30 * K)[..., None]
        img = img + (1 - img) * halo * np.array(s[6]) * .10 * (1 - clear); img = img * (1 - a) + c[..., :3] * .97 * a
        fr = fr * (1 - .7 * a)                          # keep the screen readable through the front threads
    img = img + (1 - img) * tone(fr) * (1 - clear); img = img * (1 - lab[..., 3:]) + lab[..., :3] * lab[..., 3:]
    return Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype(np.uint8))

if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if v != "--still"]; out, mode, names = pathlib.Path(a[1]), a[2], a[3:] or NAMES; tag = "" if mode == "wide" else "-phone"
    with mp.Pool(min(5, os.cpu_count() or 1)) as pool:
        if "--still" in sys.argv:
            for n, im in zip(names, pool.starmap(frame, [(NAMES.index(n), mode, .12) for n in names])): im.save(out / f"{n}{tag}.png")
            sys.exit()
        for n in names:
            N, ms = (112, 62) if n == "hero" else (60, 83)
            fr = pool.starmap(frame, [(NAMES.index(n), mode, k / N) for k in range(N)], chunksize=2)
            fr[0].save(out / f"{n}{tag}.webp", save_all=True, append_images=fr[1:], duration=ms, loop=0, quality=58, method=4); fr[N // 8].save(out / f"{n}{tag}-still.webp", quality=84)
            print(n + tag, (out / f"{n}{tag}.webp").stat().st_size // 1024, "KB", flush=True)
