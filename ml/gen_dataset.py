"""Synthetic frame-interpolation dataset for the BUSKA model.

Each sample is a short analytic scene (textured background with a camera
pan plus moving rigid objects: blocks, ellipses, car- and pedestrian-like
shapes at different depths) rendered at t = 0, .25, .5, .75, 1. Ground
truth per sample:

    prev, curr   uint8 [H, W, 3]     frames at t=0 and t=1
    mids         uint8 [3, H, W, 3]  frames at t=.25/.5/.75 (2x/3x/4x targets)
    mv           float16 [2, H, W]   curr->prev displacement in pixels
                                     (mv = pos(0) - pos(1) of the surface
                                     visible at that curr pixel)
    depth        float16 [H, W]      curr depth, 0 near .. 1 far

The same generator feeds training (on the fly, seeded per index) and the
materialized sample subset under data/. Scenes are synthetic on purpose:
they teach the warp/blend/disocclusion structure; fine-tuning on frames
captured from the game itself is the next step (see README.md).
"""

import argparse
import pathlib

import numpy as np

TIMES = (0.0, 0.25, 0.5, 0.75, 1.0)


def _resize_bilinear(a, out_h, out_w):
    h, w = a.shape[:2]
    ys = (np.arange(out_h) + 0.5) * h / out_h - 0.5
    xs = (np.arange(out_w) + 0.5) * w / out_w - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(ys - y0, 0, 1).reshape(-1, 1)
    wx = np.clip(xs - x0, 0, 1).reshape(1, -1)
    if a.ndim == 3:
        wy = wy[:, :, None]
        wx = wx[:, :, None]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def _noise_texture(rng, h, w):
    tex = np.zeros((h, w, 3), dtype=np.float32)
    for scale, amp in ((4, 0.5), (8, 0.3), (16, 0.2), (32, 0.12)):
        small = rng.random((scale, scale, 3)).astype(np.float32)
        tex += amp * _resize_bilinear(small, h, w)
    tex /= tex.max()
    return tex


class Obj:
    __slots__ = ("kind", "x0", "y0", "vx", "vy", "w", "h", "z", "tex", "shade")

    def __init__(self, rng, size, kind):
        self.kind = kind
        if kind == "car":
            self.w = int(rng.integers(48, 110))
            self.h = int(rng.integers(20, 40))
        elif kind == "ped":
            self.w = int(rng.integers(12, 24))
            self.h = int(rng.integers(34, 70))
        elif kind == "ball":
            self.w = self.h = int(rng.integers(18, 64))
        else:
            self.w = int(rng.integers(24, 100))
            self.h = int(rng.integers(18, 90))
        self.x0 = float(rng.integers(-20, size - self.w + 20))
        self.y0 = float(rng.integers(-10, size - self.h + 10))
        self.vx = float(rng.uniform(-34, 34))
        self.vy = float(rng.uniform(-22, 22))
        self.z = float(rng.uniform(0.12, 0.85))
        base = rng.uniform(0.15, 0.95, size=3).astype(np.float32)
        self.tex = base * (0.75 + 0.5 * _noise_texture(rng, self.h, self.w))
        self.shade = float(rng.uniform(0.8, 1.15))

    def mask(self):
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        cx, cy = (self.w - 1) / 2, (self.h - 1) / 2
        if self.kind == "ball":
            return ((xx - cx) / (self.w / 2)) ** 2 + ((yy - cy) / (self.h / 2)) ** 2 <= 1.0
        if self.kind == "car":
            body = ((xx - cx) / (self.w / 2)) ** 2 + ((yy - cy) / (self.h / 2)) ** 2 <= 1.0
            cabin = (xx > self.w * 0.28) & (xx < self.w * 0.72) & (yy > self.h * 0.08) & (yy < self.h * 0.55)
            return body | cabin
        if self.kind == "ped":
            body = (xx > self.w * 0.2) & (xx < self.w * 0.8) & (yy > self.h * 0.25)
            head = ((xx - cx) / (self.w * 0.32)) ** 2 + ((yy - self.h * 0.16) / (self.h * 0.16)) ** 2 <= 1.0
            return body | head
        return np.ones((self.h, self.w), dtype=bool)


def make_sample(seed, size=256):
    """One scene. Returns dict of arrays (see module docstring)."""
    rng = np.random.default_rng(seed)
    pad = 48
    bg = _noise_texture(rng, size + 2 * pad, size + 2 * pad)
    # Ground that reads as a street: darken the lower half a little.
    bg[size // 2 + pad:] *= float(rng.uniform(0.55, 0.85))
    pan = np.array([rng.uniform(-26, 26), rng.uniform(-14, 14)])
    kinds = ["car", "ped", "ball", "rect"]
    objs = [Obj(rng, size, str(rng.choice(kinds))) for _ in range(int(rng.integers(5, 11)))]
    objs.sort(key=lambda o: -o.z)  # far first; nearer draw over

    frames = []
    idmap = depth = None
    for t in TIMES:
        ox = pad + int(round(pan[0] * t))
        oy = pad + int(round(pan[1] * t))
        img = bg[oy:oy + size, ox:ox + size].copy()
        ids = np.full((size, size), -1, dtype=np.int32)
        dep = np.ones((size, size), dtype=np.float32)
        for oi, o in enumerate(objs):
            x = int(round(o.x0 + o.vx * t))
            y = int(round(o.y0 + o.vy * t))
            m = o.mask()
            x0, y0 = max(x, 0), max(y, 0)
            x1, y1 = min(x + o.w, size), min(y + o.h, size)
            if x1 <= x0 or y1 <= y0:
                continue
            sub = m[y0 - y:y1 - y, x0 - x:x1 - x]
            region = img[y0:y1, x0:x1]
            tex = o.tex[y0 - y:y1 - y, x0 - x:x1 - x] * o.shade
            region[sub] = tex[sub]
            ids[y0:y1, x0:x1][sub] = oi
            dep[y0:y1, x0:x1][sub] = o.z
        img += rng.normal(0, 0.008, img.shape).astype(np.float32)
        frames.append(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))
        if t == 1.0:
            idmap, depth = ids, dep

    # curr -> prev displacement per curr pixel, from the visible surface.
    mv = np.empty((2, size, size), dtype=np.float32)
    mv[0] = -pan[0]
    mv[1] = -pan[1]
    for oi, o in enumerate(objs):
        sel = idmap == oi
        if sel.any():
            mv[0][sel] = -(o.vx)
            mv[1][sel] = -(o.vy)

    return {
        "prev": frames[0],
        "mids": np.stack(frames[1:4]),
        "curr": frames[4],
        "mv": mv.astype(np.float16),
        "depth": depth.astype(np.float16),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "data"))
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-val", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    for split, n, base in (("train", args.n_train, args.seed), ("val", args.n_val, args.seed + 100_000)):
        dest = out / split
        dest.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            s = make_sample(base + i, args.size)
            np.savez_compressed(dest / f"{i:05d}.npz", **s)
        print(split, n, "samples ->", dest)


if __name__ == "__main__":
    main()
