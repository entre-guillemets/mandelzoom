#!/usr/bin/env python3
"""
mandelzoom.py - deep-zoom Mandelbrot video renderer (perturbation theory).

Same core idea as Kalles Fraktaler:
  * ONE high-precision reference orbit (mpmath) at the zoom target
  * every pixel is a tiny float64 "delta" from that orbit (numba, multi-core)
  * rebasing (Zhuoran's method) fixes the glitches, so no blur wall

Setup (once):
    pip install numba mpmath numpy pillow
    brew install ffmpeg            # only needed for MP4 output

Workflow:
    0. python mandelzoom.py explore      <- click around, press p to print coordinates
    1. python mandelzoom.py refine --re -0.743643887037151 --im 0.131825904205330 --radius 1e-8
       -> prints an exact boundary point you can zoom into forever without hitting black space
    2. python mandelzoom.py still --re ... --im ... --zoom 1e40 --out test.png
    3. python mandelzoom.py video --re ... --im ... --end-zoom 1e100 --speed 1.6 --out zoom.mp4

For long overnight renders use a folder instead of .mp4 (--out frames): it saves PNG frames and
can be re-run to resume where it stopped. FCP/ffmpeg can assemble the frames afterwards.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from mpmath import mp, mpf, mpc
from numba import njit, prange

BASE_SPAN = 2.8          # vertical span of the view at zoom 1
BAILOUT2 = 65536.0       # |z|^2 bailout (R=256) -> smooth colouring


# Tested endless-spiral targets (~305 digits: good for any zoom this script supports)
PRESETS = {
    1: {"name": "Seahorse spiral",
        "re": "-0.74329189085243020293162432597251075717634855812077658183233045416092834725747859771865325713319743723120153647258830558392964407368976443155547858783671829086112702514563490934757237824477858978701364996668546167708936242970637418277814152756443537256887276505790879087375147204531120415462044629359720574",
        "im": "0.13124055230879760477084590658147814307711415115858400673133394264412244858044638287048095470625287597067705206373202241597026663784113812937276973805766343238257953294434331221637798812448945442982388708600825164664895200410399649201792553820991010700604580436096463893247373216754376336759727159360616829"},
    2: {"name": "Snowflake tree",
        "re": "-0.10109636384562216102578544573862256546380544282625348387693117766078084074047058427482121981051677903340453190855674119397154614426091188235570390768030161575841814343545448230681066640294193782674118916078195264489953969953344668233931266990098175571504252065388669918613443339616006105627753851442596096",
        "im": "0.95628651080914150077109605772997743580983333651052917003431432150052465906571673252697841078733980720434447249264692843667524065674657226562008157197415513138312280548844438105716778702037383950554772793095483119531903851700248779176701131056494620545534858599306150044273974477620459800859739159776038643"},
    3: {"name": "Double spiral",
        "re": "0.25498703751447661056740452318865269766616797285453758972705503421838496696647883190768065052547489222989030197575322825319905432579655546412093813453106642804053164310224096389686506621180528831078485668439510178790708815821757111265501873596196282532623564292613110479369009230638107416352695773196842693",
        "im": "-0.00056797905284610124743195412844918469605635324616311484137235216729618581562474672300531096120240930153024733304156156640079706174718148454060112243293930796466610114511719505427990306579040781873876695228515443771305167583161630211886138387492380773974823314555230138585873388802120167562831089291186394722"},
    4: {"name": "Starburst",
        "re": "-0.77659290202417027165283624652029542431095207741819456497867780237761828332442954863670938117184831108284221628148072228089705942955791988846636869446718086155750899369992763274021335986287426153280417485431654012300643666076012727112495231701125781741409302995880652012670166180874907798165257307227418346",
        "im": "0.13664090727687049077633257416008160650297962618898964087541888597414156755479421811398594690473633873230917577746133202363881657872809851019492226110756152979133064817749637553129732336440757455088677399281188187188029728768510982267589965998715608065726336438292367768609544690635598079364866710927875003"},
}


# --------------------------------------------------------------------------
# Reference orbit (arbitrary precision, computed once per video)
# --------------------------------------------------------------------------
def reference_orbit(re, im, max_iter, digits, ctx=mp):
    ctx.dps = digits
    c = ctx.mpc(ctx.mpf(re), ctx.mpf(im))
    z = ctx.mpc(0)
    zr = np.zeros(max_iter + 2)
    zi = np.zeros(max_iter + 2)
    n = 0
    for n in range(1, max_iter + 1):
        z = z * z + c
        a, b = float(z.real), float(z.imag)
        zr[n], zi[n] = a, b
        if a * a + b * b > 4.0:
            break
    return zr[: n + 1].copy(), zi[: n + 1].copy()


# --------------------------------------------------------------------------
# Perturbation kernel with rebasing
# --------------------------------------------------------------------------
@njit(parallel=True, cache=True, nogil=True)
def render_mu(w, h, scale, Zr, Zi, max_iter, bail2):
    out = np.full((h, w), -1.0)
    nref = Zr.shape[0]
    for y in prange(h):
        for x in range(w):
            dcr = (x - w * 0.5 + 0.5) * scale
            dci = (h * 0.5 - y - 0.5) * scale
            dzr = 0.0
            dzi = 0.0
            idx = 0
            for it in range(max_iter):
                zr = Zr[idx]
                zi = Zi[idx]
                ndr = 2.0 * (zr * dzr - zi * dzi) + dzr * dzr - dzi * dzi + dcr
                ndi = 2.0 * (zr * dzi + zi * dzr) + 2.0 * dzr * dzi + dci
                dzr = ndr
                dzi = ndi
                idx += 1
                fr = Zr[idx] + dzr
                fi = Zi[idx] + dzi
                f2 = fr * fr + fi * fi
                if f2 > bail2:
                    out[y, x] = (it + 2.0) - math.log2(math.log2(f2) * 0.5)
                    break
                if f2 < dzr * dzr + dzi * dzi or idx >= nref - 1:
                    dzr = fr
                    dzi = fi
                    idx = 0
    return out


# --------------------------------------------------------------------------
# Colour
# --------------------------------------------------------------------------
PALETTES = {
    # Classic Wikipedia / Ultra Fractal gradient
    "classic": ["#000764", "#206bcb", "#edffff", "#ffaa00", "#310230"],
    "fire":    ["#000000", "#5a0000", "#ff3c00", "#ffd200", "#fffbe6", "#ff3c00"],
    "ocean":   ["#00051a", "#003a8c", "#0096e6", "#8cf0ff", "#ffffff", "#0096e6"],
    "neon":    ["#000000", "#6600a0", "#0010ff", "#00ffc0", "#ffff00", "#ff0080"],
    "gold":    ["#050200", "#4a2f00", "#c28a00", "#ffd84a", "#fff8d0", "#7a4a00"],
    "dusk":    ["#06000f", "#3b0a5c", "#a0286e", "#f0883c", "#ffeeb0", "#3b0a5c"],
    "ice":     ["#00081a", "#05337a", "#2d8cd6", "#a8e4ff", "#ffffff", "#2d8cd6"],
    "bio":     ["#000000", "#06300c", "#1f8a2a", "#9be84a", "#f4ffb0", "#1f8a2a"],
}


def hex_to_rgb(s):
    s = s.lstrip("#")
    return [int(s[i:i + 2], 16) for i in (0, 2, 4)]


def build_palette(name, custom):
    stops = custom.split(",") if custom else PALETTES[name]
    return np.array([hex_to_rgb(s.strip()) for s in stops], dtype=np.float32)


def colorize(mu, pal, cycle, offset, interior=(0, 0, 0)):
    """mu: (h,w) float; -1 = inside the set (drawn in the interior colour, black by default)."""
    inside = mu < 0
    t = (np.where(inside, 0.0, mu) / cycle + offset) % 1.0
    n = len(pal)
    pos = t * n
    i0 = np.floor(pos).astype(np.int32)
    f = (pos - i0).astype(np.float32)[..., None]
    c = pal[i0 % n] * (1 - f) + pal[(i0 + 1) % n] * f
    c[inside] = np.array(interior, dtype=np.float32)
    return c


def render_frame(args, Zr, Zi, zoom, frame_time, pal):
    s = args.ssaa
    w, h = args.width * s, args.height * s
    scale = BASE_SPAN / (h * zoom)
    decades = math.log10(max(zoom, 1.0))
    iters = int(args.iters_base + args.iters_per_decade * decades)
    iters = min(iters, args.max_iters)
    mu = render_mu(w, h, scale, Zr, Zi, iters, BAILOUT2)
    rgb = colorize(mu, pal, args.cycle, args.drift * frame_time, hex_to_rgb(args.interior))
    if s > 1:
        rgb = rgb.reshape(args.height, s, args.width, s, 3).mean(axis=(1, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8), iters


# --------------------------------------------------------------------------
# Zoom schedule: ease in -> cruise at --speed -> ease out -> hold
# --------------------------------------------------------------------------
def make_schedule(D, rate, ease_in, ease_out, hold):
    d_in, d_out = rate * ease_in / 2, rate * ease_out / 2
    if d_in + d_out > D:
        k = D / (d_in + d_out)
        ease_in, ease_out, d_in, d_out = ease_in * k, ease_out * k, d_in * k, d_out * k
    cruise_d = D - d_in - d_out
    t_cruise = cruise_d / rate
    t_move = ease_in + t_cruise + ease_out

    def L(t):
        if t <= 0:
            return 0.0
        if t < ease_in:
            return rate * t * t / (2 * ease_in)
        if t < ease_in + t_cruise:
            return d_in + rate * (t - ease_in)
        if t < t_move:
            u = t - ease_in - t_cruise
            return d_in + cruise_d + rate * u - rate * u * u / (2 * ease_out)
        return D

    return L, t_move + hold


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def open_ffmpeg(path, w, h, fps, crf):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
           "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def save_png(rgb, path):
    from PIL import Image
    Image.fromarray(rgb, "RGB").save(path)


def digits_for(zoom):
    return int(math.log10(max(zoom, 10.0))) + 30


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_still(args):
    loc = resolve_location(args)
    zoom = float(args.zoom or loc.get("zoom") or "1e10")
    iters = min(int(args.iters_base + args.iters_per_decade * math.log10(max(zoom, 1))), args.max_iters)
    t0 = time.time()
    Zr, Zi = reference_orbit(args.re, args.im, iters, digits_for(zoom))
    print(f"reference orbit: {len(Zr)} points in {time.time() - t0:.1f}s")
    pal = build_palette(args.palette, args.colors)
    t0 = time.time()
    rgb, used = render_frame(args, Zr, Zi, zoom, 0.0, pal)
    print(f"rendered {args.width}x{args.height} @ zoom {zoom:.2e}, {used} iters, {time.time() - t0:.1f}s")
    save_png(rgb, args.out)
    print("saved", args.out)


def cmd_video(args):
    loc = resolve_location(args)
    z0 = float(args.start_zoom or loc.get("zoom") or "1")
    z1 = float(args.end_zoom or loc.get("end-zoom") or "1e100")
    if z1 > 1e290:
        sys.exit("end-zoom above ~1e290 underflows float64; use a smaller value")
    D = math.log(z1 / z0)
    L, total = make_schedule(D, math.log(args.speed), args.ease_in, args.ease_out, args.hold)
    nframes = int(total * args.fps) + 1
    max_it = min(int(args.iters_base + args.iters_per_decade * math.log10(z1)), args.max_iters)

    print(f"{nframes} frames = {total:.1f}s at {args.fps}fps, zoom {z0:g} -> {z1:.2e}")
    t0 = time.time()
    Zr, Zi = reference_orbit(args.re, args.im, max_it, digits_for(z1))
    print(f"reference orbit: {len(Zr)} points (max iters {max_it}) in {time.time() - t0:.1f}s")
    if len(Zr) < 0.3 * max_it:
        print("note: the reference orbit is short (target is far from the set's boundary?). It still "
              "renders correctly, but `refine` can give you a better target.")

    pal = build_palette(args.palette, args.colors)
    use_ffmpeg = args.out.lower().endswith(".mp4") and shutil.which("ffmpeg")
    if use_ffmpeg:
        ff = open_ffmpeg(args.out, args.width, args.height, args.fps, args.crf)
    else:
        os.makedirs(args.out, exist_ok=True)
        print(f"writing PNG frames to {args.out}/ (no ffmpeg or non-.mp4 output)")

    start = time.time()
    for i in range(nframes):
        t = i / args.fps
        zoom = z0 * math.exp(L(t))
        rgb, used = render_frame(args, Zr, Zi, zoom, t, pal)
        if use_ffmpeg:
            ff.stdin.write(rgb.tobytes())
        else:
            p = os.path.join(args.out, f"frame_{i:06d}.png")
            if not os.path.exists(p):
                save_png(rgb, p)
        el = time.time() - start
        eta = el / (i + 1) * (nframes - i - 1)
        print(f"\rframe {i + 1}/{nframes} zoom {zoom:.2e} iters {used} ETA {eta / 60:.1f} min   ",
              end="", flush=True)
    print()
    if use_ffmpeg:
        ff.stdin.close()
        ff.wait()
    else:
        print(f"assemble with:\n  ffmpeg -r {args.fps} -i {args.out}/frame_%06d.png "
              f"-c:v libx264 -crf {args.crf} -pix_fmt yuv420p zoom.mp4")
    print("done:", args.out)


def _newton_pair(c0, k, p, dps, tol_exp, r, max_steps=40):
    """Solve z_{k+p}(c) = z_k(c) near c0 at `dps` digits. Returns (c, |multiplier|) or None."""
    mp.dps = dps
    c0 = mpc(c0)
    m = k + p
    c = c0
    prev = None
    for _ in range(max_steps):
        z = mpc(0)
        dz = mpc(0)
        zk = dk = None
        lam = mpc(1)
        for j in range(m):
            if j == k:
                zk, dk = z, dz
            if j >= k:
                lam *= 2 * z
            dz = 2 * z * dz + 1
            z = z * z + c
        gp = dz - dk
        if gp == 0:
            return None
        step = (z - zk) / gp
        c = c - step
        sa = abs(step)
        if abs(c - c0) > 4 * r:
            return None
        if sa < mpf(10) ** (-tol_exp):
            return c, float(abs(lam))
        if prev is not None and sa > prev * 4:       # diverging
            return None
        prev = sa
    return None


def find_target(re, im, radius, digits=320, max_period=3000, kind="misiurewicz", time_limit=20.0):
    """Return dict(re, im, k, p, lam, dist) for a Misiurewicz point (or nucleus) near (re, im),
    or None. Uses the global mpmath context."""
    r = mpf(radius)
    mp.dps = digits
    c0 = mpc(mpf(re), mpf(im))
    N = max_period
    z = mpc(0)
    Z = np.zeros(N + 1, dtype=np.complex128)
    n_eff = N
    for n in range(1, N + 1):
        z = z * z + c0
        Z[n] = complex(z)
        if abs(z) > 2:
            n_eff = n
            break
    Z = Z[: n_eff + 1]
    best = 1e300
    cands = []
    for m in range(2, len(Z)):
        d = np.abs(Z[m] - Z[:m])
        k = int(d.argmin())
        if d[k] < best:
            best = d[k]
            cands.append((k, m - k))
    want_nucleus = kind == "nucleus"
    t_start = time.time()
    for k, p in cands:
        if time.time() - t_start > time_limit:
            break
        if want_nucleus != (k == 0):
            continue
        # cheap low-precision Newton first, then polish at full precision
        res = _newton_pair(c0, k, p, 40, 30, r)
        if res is None:
            continue
        c_lo, lam = res
        if want_nucleus != (lam < 1):
            continue
        mp.dps = digits
        res = _newton_pair(c_lo, k, p, digits, digits - 10, r * 4)
        if res is None:
            continue
        c, lam = res
        mp.dps = digits
        return {"re": mp.nstr(c.real, digits - 15), "im": mp.nstr(c.imag, digits - 15),
                "k": k, "p": p, "lam": lam, "dist": float(abs(c - c0))}
    return None


def write_location(path, re, im, zoom, end_zoom=None):
    with open(path, "w") as fh:
        fh.write(f"--re {re}\n--im {im}\nzoom {zoom:.6e}\n")
        if end_zoom:
            fh.write(f"end-zoom {end_zoom:.3e}\n")


def read_location(path):
    """Parse a location file written by the explorer / refine --save."""
    out = {}
    for line in open(path):
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("--re", "--im", "zoom", "end-zoom"):
            out[parts[0]] = parts[1]
    if "--re" not in out or "--im" not in out:
        sys.exit(f"{path} does not contain --re and --im lines")
    return out


def resolve_location(args):
    """Fill args.re / args.im from --loc FILE or --preset N. Returns the loc dict (or {})."""
    loc = {}
    if getattr(args, "loc", None):
        loc = read_location(args.loc)
    elif getattr(args, "preset", None):
        pr = PRESETS.get(int(args.preset))
        if not pr:
            sys.exit(f"--preset must be one of {sorted(PRESETS)}")
        loc = {"--re": pr["re"], "--im": pr["im"]}
    if loc:
        args.re, args.im = loc["--re"], loc["--im"]
    if not args.re or not args.im:
        sys.exit("give a location: --loc location.txt (saved from the explorer), --preset 1-4, or --re/--im")
    return loc


def cmd_refine(args):
    """Snap a coordinate to a nearby Misiurewicz point (or minibrot nucleus).

    A Misiurewicz point sits ON the boundary and the picture around it is
    self-similar, so zooming toward it gives endless spirals, never black.
    (A nucleus is the centre of a minibrot, so deep zooms into it go black.)"""
    res = find_target(args.re, args.im, args.radius, args.digits, args.max_period, args.kind)
    if res is None:
        sys.exit("nothing found nearby; try a larger --radius (about the half-height of the view you "
                 "were looking at), or a point nearer the boundary")
    print(f"{args.kind}: preperiod {res['k']}, period {res['p']}, |multiplier| {res['lam']:.3g}, "
          f"{res['dist']:.2e} from the input")
    print(f"--re {res['re']}")
    print(f"--im {res['im']}")
    if args.save:
        write_location(args.save, res["re"], res["im"], 1.0)
        print("saved to", args.save, "(use it with --loc)")


# --------------------------------------------------------------------------
# Interactive explorer
# --------------------------------------------------------------------------
class View:
    """Centre kept in arbitrary precision; zoom is a plain float."""

    def __init__(self, re="-0.5", im="0", zoom=1.0):
        self.zoom = float(zoom)
        self._prec()
        self.cre, self.cim = mpf(re), mpf(im)

    def _prec(self):
        mp.dps = max(50, digits_for(self.zoom * 1e6))

    def offset(self, px, py, w, h):
        sc = BASE_SPAN / (h * self.zoom)
        return (px - w / 2) * sc, (h / 2 - py) * sc

    def move(self, dx, dy):
        self._prec()
        self.cre += mpf(dx)
        self.cim += mpf(dy)

    def zoom_by(self, f, px=None, py=None, w=1, h=1, recenter=False):
        """f>1 zooms in. recenter=True puts the clicked point in the middle,
        otherwise the point under the cursor stays put (wheel behaviour)."""
        dx = dy = 0.0
        if px is not None:
            dx, dy = self.offset(px, py, w, h)      # measured at the OLD zoom
        f = max(0.5 / self.zoom, min(f, 1e290 / self.zoom))
        self.zoom *= f
        self._prec()
        if px is not None:
            k = 1.0 if recenter else 1.0 - 1.0 / f
            self.cre += mpf(dx) * k
            self.cim += mpf(dy) * k

    def report(self):
        self._prec()
        d = digits_for(self.zoom) + 10
        re, im = mp.nstr(self.cre, d), mp.nstr(self.cim, d)
        half = BASE_SPAN / (2 * self.zoom)
        return re, im, half


class Viewer:
    """Pure logic (no Tk): shows the last rendered image, and animates a smooth
    zoom/pan transform of it toward whatever view was requested while the real
    frame renders in the background."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.base = None
        self.bz = 1.0
        self.bre = self.bim = None
        self.cur = (0.0, W / 2, H / 2)      # (log zoom ratio, region centre x, y) in base pixels
        self.anim = None

    def _sc(self):
        return BASE_SPAN / (self.H * self.bz)

    def rel(self, z, cre, cim):
        sc = self._sc()
        return (math.log(z / self.bz),
                self.W / 2 + float(cre - self.bre) / sc,
                self.H / 2 - float(cim - self.bim) / sc)

    def view_at(self, p):
        lf, rx, ry = p
        z = self.bz * math.exp(lf)
        mp.dps = max(50, digits_for(z * 1e6))
        sc = self._sc()
        return z, self.bre + mpf((rx - self.W / 2) * sc), self.bim - mpf((ry - self.H / 2) * sc)

    def params(self, now):
        a = self.anim
        if a is None:
            return self.cur
        u = (now - a["t0"]) / a["dur"] if a["dur"] > 0 else 1.0
        if u >= 1.0:
            self.cur, self.anim = a["to"], None
            return self.cur
        e = u * u * (3 - 2 * u)
        return tuple(f + (t - f) * e for f, t in zip(a["frm"], a["to"]))

    def animating(self):
        return self.anim is not None

    def retarget(self, z, cre, cim, now, dur):
        if self.base is None:
            return
        frm = self.params(now)
        self.anim = {"frm": frm, "to": self.rel(z, cre, cim), "t0": now, "dur": dur}

    def set_base(self, img, z, cre, cim, now):
        vd = vt = None
        remaining = 0.0
        if self.base is not None:
            vd = self.view_at(self.params(now))
            if self.anim:
                vt = self.view_at(self.anim["to"])
                remaining = self.anim["t0"] + self.anim["dur"] - now
        self.base, self.bz, self.bre, self.bim = img, z, cre, cim
        if vd is None:
            self.cur, self.anim = (0.0, self.W / 2, self.H / 2), None
        elif vt is not None and remaining > 0:
            self.anim = {"frm": self.rel(*vd), "to": self.rel(*vt), "t0": now, "dur": remaining}
        else:
            self.anim, self.cur = None, self.rel(*vd)

    def resize(self, W, H):
        from PIL import Image
        self.W, self.H = W, H
        if self.base is not None:
            self.base = self.base.resize((W, H), Image.BILINEAR)
        self.cur, self.anim = (0.0, W / 2, H / 2), None

    def frame(self, now):
        from PIL import Image
        lf, rx, ry = self.params(now)
        if abs(lf) < 1e-9 and abs(rx - self.W / 2) < 1e-6 and abs(ry - self.H / 2) < 1e-6:
            return self.base
        a = math.exp(-lf)
        return self.base.transform((self.W, self.H), Image.AFFINE,
                                   (a, 0, rx - self.W / 2 * a, 0, a, ry - self.H / 2 * a),
                                   resample=Image.BILINEAR)


def cmd_explore(args):
    import queue
    import threading
    import tkinter as tk
    from PIL import Image, ImageTk
    from mpmath import ctx_mp

    names = sorted(PALETTES)
    st = {"pal": names.index(args.palette), "iter_mult": 1.0, "mu": None, "gen": 0, "fs": False,
          "title": "", "iters": 0}
    view = View(zoom=1.0)

    root = tk.Tk()
    root.title("mandelzoom explorer")
    root.geometry(f"{args.width}x{args.height}")
    canvas = tk.Canvas(root, highlightthickness=0, bg="black")
    canvas.pack(fill="both", expand=True)
    root.update_idletasks()
    sz = {"W": max(canvas.winfo_width(), 200), "H": max(canvas.winfo_height(), 120)}
    viewer = Viewer(sz["W"], sz["H"])
    item = canvas.create_image(0, 0, anchor="nw")
    ref = {}
    results = queue.Queue()
    cv = threading.Condition()
    pending = {"job": None}

    # ---- background renderer -------------------------------------------------
    def worker():
        ctx = ctx_mp.MPContext()                  # its own precision settings, no clashes with the UI
        while True:
            with cv:
                while pending["job"] is None:
                    cv.wait()
                job, pending["job"] = pending["job"], None
            gen, re_s, im_s, zoom, iters, wi, hi = job
            Zr, Zi = reference_orbit(re_s, im_s, iters, digits_for(zoom), ctx)
            for f in (4, 1):                       # quick coarse pass, then full detail
                if pending["job"] is not None:     # a newer request arrived: drop this one
                    break
                w, h = wi // f, hi // f
                mu = render_mu(w, h, BASE_SPAN / (h * zoom), Zr, Zi, iters, BAILOUT2)
                results.put((gen, mu, f))

    threading.Thread(target=worker, daemon=True).start()

    # ---- helpers -------------------------------------------------------------
    def iters_now():
        d = math.log10(max(view.zoom, 1.0))
        n = int((args.iters_base + args.iters_per_decade * d) * st["iter_mult"])
        return max(100, min(n, args.max_iters))

    def palette():
        custom = args.colors if st["pal"] == names.index(args.palette) else None
        return build_palette(names[st["pal"]], custom)

    def to_image(mu):
        rgb = np.clip(colorize(mu, palette(), args.cycle, 0.0, hex_to_rgb(args.interior)), 0, 255).astype(np.uint8)
        im = Image.fromarray(rgb, "RGB")
        if im.size != (sz["W"], sz["H"]):
            im = im.resize((sz["W"], sz["H"]), Image.BILINEAR)
        return im

    def request(dur=0.35):
        st["gen"] += 1
        st["iters"] = iters_now()
        view._prec()
        d = digits_for(view.zoom) + 10
        W, H = sz["W"], sz["H"]
        wi = max(8, min(W, args.max_render_width) // 4 * 4)
        hi = max(8, int(round(wi * H / W)) // 4 * 4)
        job = (st["gen"], mp.nstr(view.cre, d), mp.nstr(view.cim, d), view.zoom, st["iters"], wi, hi)
        with cv:
            pending["job"] = job
            cv.notify()
        viewer.retarget(view.zoom, view.cre, view.cim, time.perf_counter(), dur)

    # ---- presets / saving a target for the video ------------------------------
    def goto_preset(i):
        pr = PRESETS[i]
        mp.dps = 330
        view.zoom = 1e4
        view.cre, view.cim = mpf(pr["re"]), mpf(pr["im"])
        view._prec()
        request(0.0)

    def save_for_video():
        root.title("finding the nearest endless-spiral target...")
        root.update()
        re, im, half = view.report()
        res = find_target(re, im, half, 320, 3000, time_limit=15)
        view._prec()
        if res:
            re2, im2, end_zoom = res["re"], res["im"], 1e100
            note = (f"snapped to an endless-spiral target {res['dist'] / half:.2f} view-heights away; "
                    f"the video can go to 1e100 and beyond")
        else:
            re2, im2 = re, im
            end_zoom = min(1e100, view.zoom * 1e4)
            note = ("no endless-spiral target close enough, so this saves your exact view. Detail may "
                    f"thin out as the video goes deeper, so the end zoom is limited to {end_zoom:.0e}. "
                    "The presets (keys 1-4) never run out of detail")
        write_location("location.txt", re2, im2, view.zoom, end_zoom)
        print("\n--- saved location.txt ---")
        print(note)
        print("Make the video with:")
        print("  python mandelzoom.py video --loc location.txt --ssaa 2 --out zoom.mp4")
        print("(it starts at your current zoom; add --start-zoom 1 to start from the whole set)")
        state["fine"] = True
        st["title"] = ""

    menubar = tk.Menu(root)
    pm = tk.Menu(menubar, tearoff=0)
    for i, pr in sorted(PRESETS.items()):
        pm.add_command(label=f"{i}   {pr['name']}", command=lambda i=i: goto_preset(i))
    menubar.add_cascade(label="Presets", menu=pm)
    am = tk.Menu(menubar, tearoff=0)
    am.add_command(label="Save this spot for the video   (v)", command=save_for_video)
    am.add_command(label="Reset view   (r)", command=lambda: (view.__init__(zoom=1.0), request(0.5)))
    menubar.add_cascade(label="Spot", menu=am)
    root.config(menu=menubar)

    # ---- main loop -----------------------------------------------------------
    state = {"dirty": False, "fine": True}

    def tick():
        now = time.perf_counter()
        try:
            while True:
                gen, mu, f = results.get_nowait()
                if gen != st["gen"]:
                    continue
                st["mu"] = mu
                state["fine"] = (f == 1)
                viewer.set_base(to_image(mu), view.zoom, view.cre, view.cim, now)
                state["dirty"] = True
        except queue.Empty:
            pass
        if viewer.base is not None and (state["dirty"] or viewer.animating()):
            img = viewer.frame(now)
            ref["tk"] = ImageTk.PhotoImage(img)
            canvas.itemconfig(item, image=ref["tk"])
            state["dirty"] = False
        title = (f"zoom {view.zoom:.3e}   iters {st['iters']}   {names[st['pal']]}"
                 f"{'' if state['fine'] else '   (refining...)'}   |  drag box / click zoom in, "
                 f"right-click out, wheel, arrows, 1-4 presets, v save for video, f fullscreen, q quit")
        if title != st["title"]:
            st["title"] = title
            root.title(title)
        root.after(15, tick)

    # ---- mouse ---------------------------------------------------------------
    drag = {"x0": None, "y0": None, "id": None}

    def box(e):
        W, H = sz["W"], sz["H"]
        w = max(abs(e.x - drag["x0"]), 1)
        h = w * H / W
        sx = 1 if e.x >= drag["x0"] else -1
        sy = 1 if e.y >= drag["y0"] else -1
        return drag["x0"], drag["y0"], drag["x0"] + sx * w, drag["y0"] + sy * h, w

    def on_press(e):
        drag.update(x0=e.x, y0=e.y, id=None)

    def on_drag(e):
        if drag["x0"] is None:
            return
        x0, y0, x1, y1, _ = box(e)
        if drag["id"]:
            canvas.delete(drag["id"])
        drag["id"] = canvas.create_rectangle(x0, y0, x1, y1, outline="white", width=2)

    def on_release(e):
        if drag["x0"] is None:
            return
        x0, y0, x1, y1, w = box(e)
        if drag["id"]:
            canvas.delete(drag["id"])
        drag.update(x0=None, y0=None, id=None)
        W, H = sz["W"], sz["H"]
        if w < 8:
            view.zoom_by(2.0, e.x, e.y, W, H, recenter=True)
        else:
            view.zoom_by(W / w, (x0 + x1) / 2, (y0 + y1) / 2, W, H, recenter=True)
        request()

    def on_right(e):
        view.zoom_by(0.5)
        request()

    def on_wheel(e):
        up = (e.delta > 0) if e.delta else (e.num == 4)
        view.zoom_by(1.3 if up else 1 / 1.3, e.x, e.y, sz["W"], sz["H"])
        request(0.18)

    # ---- keyboard ------------------------------------------------------------
    def on_key(e):
        k = e.keysym
        W, H = sz["W"], sz["H"]
        sc = BASE_SPAN / (H * view.zoom)
        if k in ("Left", "Right", "Up", "Down"):
            dx = {"Left": -0.25, "Right": 0.25}.get(k, 0) * W * sc
            dy = {"Up": 0.25, "Down": -0.25}.get(k, 0) * H * sc
            view.move(dx, dy)
            request(0.25)
        elif k in ("plus", "equal"):
            view.zoom_by(1.6); request()
        elif k in ("minus", "underscore"):
            view.zoom_by(1 / 1.6); request()
        elif k == "c":
            st["pal"] = (st["pal"] + 1) % len(names)
            if st["mu"] is not None:
                viewer.base = to_image(st["mu"])
                state["dirty"] = True
        elif k == "i":
            st["iter_mult"] *= 1.5; request(0.0)
        elif k == "I":
            st["iter_mult"] /= 1.5; request(0.0)
        elif k == "f":
            st["fs"] = not st["fs"]
            root.attributes("-fullscreen", st["fs"])
        elif k == "Escape":
            if st["fs"]:
                st["fs"] = False
                root.attributes("-fullscreen", False)
        elif k == "q":
            root.destroy()
        elif k in ("1", "2", "3", "4") and int(k) in PRESETS:
            goto_preset(int(k))
        elif k == "v":
            save_for_video()
        elif k == "p":
            re, im, half = view.report()
            print("\n--- current location ---")
            print(f"zoom {view.zoom:.4e}")
            print("1) snap to an endless-spiral target (recommended before a video):")
            print(f"python mandelzoom.py refine --re {re} --im {im} --radius {half:.1e}")
            print("2) or zoom straight at this exact spot:")
            print(f"python mandelzoom.py video --re {re} --im {im} --end-zoom 1e60 --out zoom.mp4")
            with open("location.txt", "w") as fh:
                fh.write(f"--re {re}\n--im {im}\nzoom {view.zoom:.6e}\n")
            print("(also saved to location.txt)")
        elif k == "s":
            n = iters_now()
            re, im, _ = view.report()
            Zr, Zi = reference_orbit(re, im, n, digits_for(view.zoom))
            mu = render_mu(1920, 1080, BASE_SPAN / (1080 * view.zoom), Zr, Zi, n, BAILOUT2)
            rgb = np.clip(colorize(mu, palette(), args.cycle, 0.0, hex_to_rgb(args.interior)), 0, 255).astype(np.uint8)
            fn = f"explore_{int(time.time())}.png"
            save_png(rgb, fn)
            print("saved", fn)
        elif k == "r":
            view.__init__(zoom=1.0); request(0.5)

    # ---- window resize / fullscreen ---------------------------------------------
    rs = {"job": None}

    def apply_resize():
        W, H = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 120)
        if (W, H) == (sz["W"], sz["H"]):
            return
        sz["W"], sz["H"] = W, H
        viewer.resize(W, H)
        state["dirty"] = True
        request(0.0)

    def on_conf(e):
        if e.widget is not canvas:
            return
        if rs["job"]:
            root.after_cancel(rs["job"])
        rs["job"] = root.after(150, apply_resize)

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<Button-2>", on_right)
    canvas.bind("<Button-3>", on_right)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<Button-4>", on_wheel)
    canvas.bind("<Button-5>", on_wheel)
    canvas.bind("<Configure>", on_conf)
    root.bind("<Key>", on_key)

    print("explorer: drag a box or click to zoom in, right-click out, wheel, arrows pan, "
          "1-4 presets (or the Presets menu), v save this spot for the video, f fullscreen, "
          "c colours, i/I iterations, s save PNG, q quit")
    root.after(50, lambda: request(0.0))
    root.after(60, tick)
    root.mainloop()


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--loc", help="location file saved by the explorer (press v) or `refine --save`")
        p.add_argument("--preset", help="built-in target, 1-4 (see PRESETS in this file)")
        p.add_argument("--re", help="real part of the target (string, any precision)")
        p.add_argument("--im", help="imaginary part of the target")
        p.add_argument("--width", type=int, default=1280)
        p.add_argument("--height", type=int, default=720)
        p.add_argument("--ssaa", type=int, default=1, help="supersampling factor (2 = smoother, 4x slower)")
        p.add_argument("--palette", default="classic", choices=sorted(PALETTES))
        p.add_argument("--colors", help='custom gradient, e.g. "#000764,#206bcb,#edffff,#ffaa00"')
        p.add_argument("--cycle", type=float, default=120.0, help="iterations per full palette loop")
        p.add_argument("--interior", default="#000000", help="colour of the inside of the set, e.g. #10002b")
        p.add_argument("--drift", type=float, default=0.0, help="palette rotations per second (animated colours)")
        p.add_argument("--iters-base", type=int, default=400)
        p.add_argument("--iters-per-decade", type=int, default=100, help="extra iterations per 10x of zoom "
                       "(raise if deep frames look blobby, lower for speed)")
        p.add_argument("--max-iters", type=int, default=200000)

    p = sub.add_parser("still", help="render one PNG")
    common(p)
    p.add_argument("--zoom", default=None, help="default: the saved location's zoom, else 1e10")
    p.add_argument("--out", default="still.png")
    p.set_defaults(fn=cmd_still)

    p = sub.add_parser("video", help="render the zoom video")
    common(p)
    p.add_argument("--start-zoom", default=None, help="default: the saved location's zoom, else 1")
    p.add_argument("--end-zoom", default=None, help="default: the saved location's suggestion, else 1e100")
    p.add_argument("--speed", type=float, default=1.6, help="zoom multiplier per second while cruising")
    p.add_argument("--ease-in", type=float, default=3.0, help="seconds to ramp up to full speed")
    p.add_argument("--ease-out", type=float, default=6.0, help="seconds to slow to a stop")
    p.add_argument("--hold", type=float, default=3.0, help="seconds to hold on the final frame")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--out", default="zoom.mp4")
    p.set_defaults(fn=cmd_video)

    p = sub.add_parser("explore", help="interactive window: click to zoom, press p to print coordinates")
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--palette", default="classic", choices=sorted(PALETTES))
    p.add_argument("--colors")
    p.add_argument("--cycle", type=float, default=120.0)
    p.add_argument("--interior", default="#000000")
    p.add_argument("--iters-base", type=int, default=400)
    p.add_argument("--iters-per-decade", type=int, default=100)
    p.add_argument("--max-iters", type=int, default=200000)
    p.add_argument("--max-render-width", type=int, default=1000,
                   help="render at most this wide and scale up (keeps fullscreen fast)")
    p.set_defaults(fn=cmd_explore)

    p = sub.add_parser("refine", help="snap a coordinate to a nearby Misiurewicz point (endless spirals)")
    p.add_argument("--re", required=True)
    p.add_argument("--im", required=True)
    p.add_argument("--radius", default="1e-6", help="how far the target may be from your point "
                   "(about the half-height of the view you were looking at)")
    p.add_argument("--kind", default="misiurewicz", choices=["misiurewicz", "nucleus"])
    p.add_argument("--save", help="also write the result to this location file (use with --loc)")
    p.add_argument("--digits", type=int, default=320, help="precision of the printed coordinate "
                   "(~ the deepest zoom you want, in decades, plus 30)")
    p.add_argument("--max-period", type=int, default=3000)
    p.set_defaults(fn=cmd_refine)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
