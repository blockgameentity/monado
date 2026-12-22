#!/usr/bin/env python3
# Copyright 2026, Monado authors.
# SPDX-License-Identifier: BSL-1.0
"""
Motion smoothing against rendered scenes where the right picture is known.

Renders app frames, has `smoothing_flow_test run` compute the flow with the
real GPU passes, then does what layer.comp does with it (on the CPU) and
compares with the scene rendered at the time it is shown, against showing the
app frame again with timewarp only.

Needs numpy, and pillow for --png.

  smoothing_scenes.py BINARY [--png DIR] [--only NAME] [--miss] [--reduction N]

--baseline takes a build from before the flow came already scaled by its
confidence, and does with its output what layer.comp did then.
"""

import argparse
import concurrent.futures
import os
import subprocess
import sys
import tempfile

import numpy as np

# The eye image the app renders. With --reduction 2 the flow engine sees
# 864x960, the same as for 3456x3840 at the compositor's reduction of 4.
W, H = 1728, 1920
FOV = 0.85  # rad, each side
TAN = np.tan(FOV)


def hash2(x, y):
    h = (x.astype(np.uint32) * np.uint32(374761393)) + (y.astype(np.uint32) * np.uint32(668265263))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFFFF)).astype(np.float32) / float(0xFFFFFF)


def vnoise(x, y):
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = (x - ix).astype(np.float32), (y - iy).astype(np.float32)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    ix, iy = ix.astype(np.int64), iy.astype(np.int64)
    a, b = hash2(ix, iy), hash2(ix + 1, iy)
    c, d = hash2(ix, iy + 1), hash2(ix + 1, iy + 1)
    top = a + (b - a) * fx
    return top + ((c + (d - c) * fx) - top) * fy


def fbm(x, y, seed):
    return (0.55 * vnoise(x + seed, y) + 0.3 * vnoise(2 * x + seed, 2 * y + 7) +
            0.15 * vnoise(4 * x, 4 * y + seed))


def noise_rgb(x, y, seed, lo=0.05, gain=0.85):
    return np.stack([lo + gain * fbm(x, y, seed + s) for s in (0, 36, 94)], axis=-1)


#
# A scene is a background and things drawn over it, back to front. Each
# returns (mask or alpha, colour) for a set of rays.
#

class Rays:
    """Per pixel rays in the world for a head that turns about y."""

    def __init__(self, yaw):
        u = (np.arange(W, dtype=np.float32) + 0.5) / W
        v = (np.arange(H, dtype=np.float32) + 0.5) / H
        self.u, self.v = np.meshgrid(u, v)
        x = -TAN + self.u * 2 * TAN
        y = TAN - self.v * 2 * TAN
        c, s = np.cos(yaw), np.sin(yaw)
        self.x = c * x - s
        self.y = y
        self.z = -s * x - c

    def plane(self, depth, cam=(0.0, 0.0, 0.0)):
        """Where the rays hit the plane at z = -depth, camera moved by cam."""
        s = (depth + cam[2]) / np.maximum(-self.z, 0.05)
        return cam[0] + self.x * s, cam[1] + self.y * s


def background(seed=5, scale=0.9):
    def draw(r, t, cam):
        az = np.arctan2(r.x, -r.z) * 57.2958
        el = np.arcsin(r.y / np.sqrt(r.x**2 + r.y**2 + r.z**2)) * 57.2958
        return 1.0, noise_rgb(az * scale, el * scale, seed, 0.05, 0.6)
    return draw


def wall(depth=3.0, seed=11, k=14.0):
    """A textured wall, so that a moving camera has something to move against."""
    def draw(r, t, cam):
        x, y = r.plane(depth, cam(t))
        return 1.0, noise_rgb(x * k, y * k, seed)
    return draw


def shape(inside, depth=2.0, seed=0, k=24.0, pos=lambda t: (0.0, 0.0), alpha=1.0, color=None):
    """inside(x, y, t) in coordinates of the thing, which is at pos(t)."""
    def draw(r, t, cam):
        x, y = r.plane(depth, cam(t))
        px, py = pos(t)
        x, y = x - px, y - py
        m = inside(x, y, t)
        if color is not None:
            col = np.broadcast_to(np.array(color, np.float32), (H, W, 3))
        else:
            col = np.zeros((H, W, 3), np.float32)
            col[m] = noise_rgb(x[m] * k, y[m] * k, seed, 0.15, 0.8)
        return m.astype(np.float32) * alpha, col
    return draw


def disc(radius):
    return lambda x, y, t: x * x + y * y < radius * radius


def capsule(ax, ay, bx, by, rad):
    def f(x, y, t):
        dx, dy = bx - ax, by - ay
        h = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        return (x - ax - h * dx)**2 + (y - ay - h * dy)**2 < rad * rad
    return f


def waving_arm(t):
    a = 0.9 + 2.5 * t  # rad, turning about the shoulder
    return 0.18 + 0.45 * np.cos(a), 0.15 + 0.45 * np.sin(a)


def avatar(speed):
    """Head, torso, legs and two arms, one of them waving: thin, not rigid."""
    pos = lambda t: (speed * t - 0.01, 0.0)
    kw = dict(depth=1.5, pos=pos, k=30.0)

    def arm(x, y, t):
        ex, ey = waving_arm(t)
        return capsule(0.18, 0.15, ex, ey, 0.045)(x, y, t)

    return [
        shape(capsule(-0.07, -0.35, -0.11, -0.95, 0.06), seed=3, **kw),
        shape(capsule(0.07, -0.35, 0.11, -0.95, 0.06), seed=4, **kw),
        shape(capsule(0.0, 0.12, 0.0, -0.32, 0.17), seed=1, **kw),
        shape(capsule(-0.18, 0.15, -0.34, -0.25, 0.045), seed=6, **kw),
        shape(arm, seed=7, **kw),
        shape(lambda x, y, t: x * x + (y - 0.42)**2 < 0.14**2, seed=2, **kw),
    ]


def hud(r, t, cam):
    """Panel and glyphs fixed to the head, drawn into the app's picture."""
    u, v = r.u, r.v
    panel = ((u > 0.28) & (u < 0.72) & (v > 0.62) & (v < 0.74))
    gx, gy = np.floor((u - 0.29) * W / 7).astype(np.int64), np.floor((v - 0.635) * H / 7).astype(np.int64)
    glyph = panel & (hash2(gx, gy) > 0.55) & (gx % 6 != 5) & (gy % 10 < 7) & (gy >= 0) & (gx >= 0) & (gx < 104) & (gy < 27)
    cross = ((np.abs(u - 0.5) < 3 / W) & (np.abs(v - 0.5) < 0.02)) | ((np.abs(v - 0.5) < 3 / H) & (np.abs(u - 0.5) < 0.022))
    col = np.zeros((H, W, 3), np.float32) + 0.08
    col[glyph | cross] = 0.95
    alpha = np.where(glyph | cross, 1.0, np.where(panel, 0.6, 0.0))
    return alpha.astype(np.float32), col


def grating(period, speed, depth=2.0, window=0.9, duty=0.5, k=0.0):
    """A fence: repeats, so the flow can lock on to the wrong one."""
    def f(x, y, t):
        xs = x - speed * t
        return (np.mod(xs / period, 1.0) < duty) & (np.abs(x) < window) & (np.abs(y) < window * 0.7)
    return shape(f, depth=depth, color=(0.85, 0.82, 0.75))


def checker(cell, speed):
    def draw(r, t, cam):
        x, y = r.plane(2.0, cam(t))
        xs = x - speed * t
        m = (np.abs(x) < 0.9) & (np.abs(y) < 0.7)
        c = (np.floor(xs / cell) + np.floor(y / cell)).astype(np.int64) & 1
        col = np.stack([0.15 + 0.7 * c] * 3, axis=-1).astype(np.float32)
        return m.astype(np.float32), col
    return draw


STILL_CAM = lambda t: (0.0, 0.0, 0.0)
TURN = 1.0472  # rad/s


class Scene:
    def __init__(self, things, yaw_rate=0.0, cam=STILL_CAM, new_things=None):
        self.things, self.yaw_rate, self.cam, self.new_things = things, yaw_rate, cam, new_things

    def render(self, t, cut_after=None):
        """Colour and what each pixel is (index of the topmost thing)."""
        things = self.things
        if self.new_things is not None and t > 1e-6:
            things = self.new_things  # Scene cut.
        r = Rays(self.yaw_rate * t)
        out = np.zeros((H, W, 3), np.float32)
        ids = np.zeros((H, W), np.uint8)
        for i, thing in enumerate(things):
            a, col = thing(r, t, self.cam)
            if isinstance(a, float):
                out[...] = col
                continue
            out += (col - out) * a[..., None]
            ids[a > 0.3] = i
        return np.clip(out, 0, 1), ids


def scenes():
    bg = background()
    plane = lambda speed, **kw: shape(disc(0.6), pos=lambda t: (speed * t - 0.02, 0.0), **kw)
    bar = lambda x0, w, speed: shape(lambda x, y, t: (np.abs(x) < w / 2) & (np.abs(y) < 0.7), color=(0.95, 0.9, 0.3),
                                     pos=lambda t: (x0 + speed * t, 0.0))
    return {
        "disc 0.5 m/s": Scene([bg, plane(0.5)]),
        "disc 1.5 m/s": Scene([bg, plane(1.5)]),
        "disc 1.5 m/s, head turning": Scene([bg, plane(1.5)], yaw_rate=TURN),
        "disc 4 m/s": Scene([bg, plane(4.0)]),
        "avatar 1 m/s": Scene([bg, wall()] + avatar(1.0)),
        "avatar 1 m/s, head turning": Scene([bg, wall()] + avatar(1.0), yaw_rate=TURN),
        "HUD, head turning": Scene([bg, wall(), hud], yaw_rate=TURN),
        "HUD over avatar": Scene([bg, wall()] + avatar(1.0) + [hud], yaw_rate=TURN / 2),
        "fence moving": Scene([bg, grating(0.11, 1.0)]),
        "fence still, disc behind": Scene([bg, plane(1.5, depth=2.5), grating(0.11, 0.0, duty=0.3)]),
        "checkerboard moving": Scene([bg, checker(0.07, 1.5)]),
        "thin bars": Scene([bg, wall(), bar(-0.5, 0.008, 1.0), bar(0.0, 0.02, 1.0), bar(0.4, 0.05, 1.0)]),
        "glass pane over still wall": Scene([bg, wall(), shape(disc(0.6), pos=lambda t: (1.5 * t, 0.0), alpha=0.4, seed=50, depth=1.5)]),
        "walking sideways (all moves)": Scene([bg, wall(2.0)], cam=lambda t: (1.5 * t, 0.0, 0.0)),
        "walking forward": Scene([bg, wall(2.0), plane(0.0, depth=1.5)], cam=lambda t: (0.0, 0.0, -1.4 * t)),
        "still, head turning": Scene([bg, wall()] + avatar(0.0)[:4], yaw_rate=TURN),
        "scene cut": Scene([bg, wall()] + avatar(1.0), new_things=[background(77, 0.4), wall(3.0, 93, 9.0), plane(1.0, seed=8)]),
    }


#
# The compositor's side, the maths of layer.comp.
#

def bilinear(img, u, v):
    h, w = img.shape[:2]
    x, y = u * w - 0.5, v * h - 0.5
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = (x - ix)[..., None], (y - iy)[..., None]
    x0, x1 = np.clip(ix, 0, w - 1), np.clip(ix + 1, 0, w - 1)
    y0, y1 = np.clip(iy, 0, h - 1), np.clip(iy + 1, 0, h - 1)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def warp_uv(yaw_render, yaw_show):
    """Where in the app frame a shown pixel comes from (rotation only)."""
    r = Rays(yaw_show)
    c, s = np.cos(yaw_render), np.sin(yaw_render)
    x = c * r.x - s * r.z
    z = s * r.x + c * r.z
    u = (x / -z + TAN) / (2 * TAN)
    v = (TAN - r.y / -z) / (2 * TAN)
    return u, v


def extrapolate(new, su, sv, flow, k, clamp_only=False):
    f = bilinear(flow, su, sv)
    # The old shader also multiplied by the confidence, the flow now comes scaled.
    scale = k * f[..., 2] if clamp_only else k
    du = scale * f[..., 0]
    dv = scale * f[..., 1]
    tu, tv = su + du, sv + dv
    if clamp_only:
        return bilinear(new, np.clip(tu, 0, 1), np.clip(tv, 0, 1))
    # As layer.comp: a sample from outside the picture is no use.
    out = (tu < 0) | (tu > 1) | (tv < 0) | (tv > 1)
    tu, tv = np.where(out, su, tu), np.where(out, sv, tv)
    return bilinear(new, tu, tv)


def dilate(mask, r):
    out = mask.copy()
    for axis in (0, 1):
        src = out.copy()
        for d in range(1, r + 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[axis], b[axis] = slice(d, None), slice(None, -d)
            out[tuple(a)] |= src[tuple(b)]
            out[tuple(b)] |= src[tuple(a)]
    return out


def edges(ids):
    e = np.zeros(ids.shape, bool)
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    e[1:, :] |= ids[1:, :] != ids[:-1, :]
    return e


def to_rgba(img):
    a = np.full((H, W, 4), 255, np.uint8)
    a[..., :3] = (img * 255 + 0.5).astype(np.uint8)
    return a


def compute_flow(binary, frames, tmp, reduction):
    """frames: list of (name, image, time_s, yaw) or None for a reset."""
    with open(os.path.join(tmp, "list"), "w") as f:
        f.write(f"size {W} {H} {reduction}\n")
        for fr in frames:
            if fr is None:
                f.write("reset\n")
                continue
            name, img, t, yaw = fr
            to_rgba(img).tofile(os.path.join(tmp, name + ".rgba"))
            f.write(f"{name} {int(t * 1e9)} {yaw}\n")
    p = subprocess.run([binary, "run", tmp], capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(p.stdout[-3000:] + p.stderr[-3000:])
    fw, fh = map(int, [l for l in p.stdout.splitlines() if l.startswith("flow ")][-1].split()[1:])
    out = {}
    for fr in frames:
        if fr is None:
            continue
        path = os.path.join(tmp, fr[0] + ".flow")
        if os.path.exists(path):
            out[fr[0]] = np.fromfile(path, np.float32).reshape(fh, fw, 4)
            os.remove(path)
    return out


def measure(binary, scene, reduction, interval, shown_after, tmp, clamp_only=False):
    """App frames `interval` apart, shown again `shown_after` past the newer."""
    frames = []
    images = []
    for i in range(2):
        t = i * interval
        img, ids = scene.render(t)
        images.append((img, ids))
        frames.append((f"f{i}", img, t + 1.0, scene.yaw_rate * t))
    flow = compute_flow(binary, frames, tmp, reduction)["f1"]

    t1, t2 = interval, interval + shown_after
    new, new_ids = images[-1]
    truth, truth_ids = scene.render(t2 if scene.new_things is None else t1)
    yaw1 = scene.yaw_rate * t1
    yaw2 = scene.yaw_rate * t2
    su, sv = warp_uv(yaw1, yaw2)
    warp = bilinear(new, su, sv)
    k = shown_after / interval
    extra = extrapolate(new, su, sv, flow, k, clamp_only)

    ids_warp = new_ids[np.clip((sv * H).astype(np.int32), 0, H - 1), np.clip((su * W).astype(np.int32), 0, W - 1)]
    valid = (su > 0) & (su < 1) & (sv > 0) & (sv < 1)
    band = dilate(edges(truth_ids) | edges(ids_warp) | (truth_ids != ids_warp), 12) & valid
    border = valid & ~((su > 0.06) & (su < 0.94) & (sv > 0.06) & (sv < 0.94))

    ew = np.abs(warp - truth).mean(axis=-1)
    ee = np.abs(extra - truth).mean(axis=-1)
    mean = lambda e, m: float(e[m].mean()) * 1000 if m.any() else 0.0
    res = dict(
        all_w=mean(ew, valid), all_e=mean(ee, valid),
        edge_w=mean(ew, band), edge_e=mean(ee, band),
        border_w=mean(ew, border), border_e=mean(ee, border),
        # Pixels that are plainly wrong where timewarp alone was not, and the other way round.
        worse=float(((ee - ew > 0.15) & valid).sum()) / valid.sum() * 1000,
        better=float(((ew - ee > 0.15) & valid).sum()) / valid.sum() * 1000,
    )
    imgs = dict(truth=truth, warp=warp, extra=extra, ew=ew, ee=ee, band=band)
    return res, imgs


def save_png(path, columns, crop):
    from PIL import Image, ImageDraw
    y0, y1, x0, x1 = crop
    rows = []
    for key in ("pictures", "errors"):
        cells = []
        for title, img in columns[key]:
            a = img[y0:y1, x0:x1]
            if a.ndim == 2:
                a = np.stack([np.clip(a * 3, 0, 1)] * 3, axis=-1)
            im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
            im = im.resize((480, int(480 * im.height / im.width)), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 8 * len(title) + 8, 16], fill=(0, 0, 0))
            d.text((4, 2), title, fill=(255, 255, 0))
            cells.append(im)
        row = Image.new("RGB", (len(cells) * 484, cells[0].height), (255, 0, 255))
        for i, im in enumerate(cells):
            row.paste(im, (i * 484, 0))
        rows.append(row)
    out = Image.new("RGB", (rows[0].width, rows[0].height + rows[1].height + 4), (255, 0, 255))
    out.paste(rows[0], (0, 0))
    out.paste(rows[1], (0, rows[0].height + 4))
    out.save(path)


def interesting_crop(band, ew, ee, size=700):
    """The square around the edges where the most happens."""
    best, pos = -1.0, (0, 0)
    weight = (ew + ee) * band
    for y in range(0, H - size + 1, 150):
        for x in range(0, W - size + 1, 150):
            s = weight[y:y + size:4, x:x + size:4].sum()
            if s > best:
                best, pos = s, (y, x)
    return pos[0], pos[0] + size, pos[1], pos[1] + size


def run_scene(job):
    name, args, interval, after = job
    scene = scenes()[name]
    with tempfile.TemporaryDirectory() as tmp:
        r, im = measure(args.binary, scene, args.reduction, interval, after, tmp)
        b = bim = None
        if args.baseline:
            b, bim = measure(args.baseline, scene, args.reduction, interval, after, tmp, clamp_only=True)
    if args.png:
        os.makedirs(args.png, exist_ok=True)
        pictures = [("truth", im["truth"]), ("repeated (timewarp)", im["warp"])]
        errors = [("edge band", im["band"].astype(np.float32) / 3), ("error x3: repeated", im["ew"])]
        if bim:
            pictures.append(("smoothing before", bim["extra"]))
            errors.append(("error x3: before", bim["ee"]))
        pictures.append(("smoothing now", im["extra"]))
        errors.append(("error x3: now", im["ee"]))
        crop = interesting_crop(im["band"], im["ew"], im["ee"])
        fname = "".join(c if c.isalnum() else "_" for c in name)
        save_png(os.path.join(args.png, fname + ".png"), dict(pictures=pictures, errors=errors), crop)
    return name, r, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--png", help="write before/after pictures here")
    ap.add_argument("--baseline", help="second binary, to show and count next to the first")
    ap.add_argument("--only", help="only scenes with this in the name")
    ap.add_argument("--miss", action="store_true", help="app at 90 Hz, one refresh missed, instead of app at 45 Hz")
    ap.add_argument("--reduction", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()

    interval, after = (1 / 90, 1 / 90) if args.miss else (1 / 45, 1 / 90)
    print("error in 1/1000 of full scale, mean; 'worse'/'better': pixels per 1000 off by 0.15 more than the other")
    cols = f"{'scene':30s} {'all: repeat':>11s} {'smooth':>7s} | {'edges: repeat':>13s} {'smooth':>7s} | {'border':>6s} {'smooth':>6s} | {'worse':>6s} {'better':>6s}"
    if args.baseline:
        cols += f" || {'base all':>8s} {'edges':>6s} {'border':>6s} {'worse':>6s}"
    print(cols)
    total = {}
    names = [n for n in scenes() if not args.only or args.only in n]
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for name, r, b in pool.map(run_scene, [(n, args, interval, after) for n in names]):
            line = (f"{name:30s} {r['all_w']:11.2f} {r['all_e']:7.2f} | {r['edge_w']:13.2f} {r['edge_e']:7.2f} | "
                    f"{r['border_w']:6.1f} {r['border_e']:6.1f} | {r['worse']:6.2f} {r['better']:6.2f}")
            if b:
                line += f" || {b['all_e']:8.2f} {b['edge_e']:6.2f} {b['border_e']:6.1f} {b['worse']:6.2f}"
            print(line, flush=True)
            for key, val in r.items():
                total[key] = total.get(key, 0.0) + val
            if b:
                for key, val in b.items():
                    total["base_" + key] = total.get("base_" + key, 0.0) + val
    print("sum over scenes: " + " ".join(f"{k}={v:.1f}" for k, v in total.items()))


if __name__ == "__main__":
    main()
