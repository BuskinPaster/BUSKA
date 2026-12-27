"""Build training samples from traincap frames (see traincap.rs).

Input: a capture directory of frame_NNNNNN/{color,depth,mv}.bin +
meta.json, one per upscaler dispatch, bursts of consecutive presents.
For every run of consecutive frames this emits, per intermediate frame,
one sample: prev = F[i], curr = F[i+n], mid = the real intermediate
frame, mv = the curr frame's dispatch vectors scaled to the whole
interval and converted to output pixels, depth = curr depth resized to
the colour size. n=2 gives t=0.5 (2x); n=3 gives t=1/3, 2/3 (3x).

    python ml/build_dataset.py --in ml/captured --out ml/data_real
"""

import argparse
import json
import pathlib

import numpy as np


def rows_view(raw, pitch, dtype, w, h):
    item = np.dtype(dtype).itemsize
    per_row = pitch // item
    ch = max(per_row // w, 1)
    a = np.frombuffer(raw, dtype=dtype).reshape(h, per_row)[:, : w * ch]
    return a.reshape(h, w, ch)


def decode_color(raw, m):
    fmt, w, h = m["format"], m["w"], m["h"]
    if fmt in (28, 29):  # R8G8B8A8_UNORM(_SRGB)
        return rows_view(raw, m["pitch"], np.uint8, w, h)[:, :, :3].copy()
    if fmt in (87, 91):  # B8G8R8A8
        return rows_view(raw, m["pitch"], np.uint8, w, h)[:, :, 2::-1].copy()
    if fmt == 24:  # R10G10B10A2_UNORM
        u = rows_view(raw, m["pitch"], np.uint32, w, h)[:, :, 0]
        r = ((u >> 22) & 0x3FF) * 255 // 1023
        g = ((u >> 12) & 0x3FF) * 255 // 1023
        b = ((u >> 2) & 0x3FF) * 255 // 1023
        return np.stack([r, g, b], axis=-1).astype(np.uint8)
    if fmt in (10, 2):  # RGBA16F / RGBA32F
        dt = np.float16 if fmt == 10 else np.float32
        f = rows_view(raw, m["pitch"], dt, w, h)[:, :, :3].astype(np.float32)
        return np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    raise ValueError(f"unsupported colour format {fmt}")


def decode_depth(raw, m):
    fmt, w, h = m["format"], m["w"], m["h"]
    if fmt in (41, 40, 55):  # R32_FLOAT / R32_TYPELESS / D32_FLOAT bits
        return rows_view(raw, m["pitch"], np.float32, w, h)[:, :, 0]
    if fmt == 54:  # R16_FLOAT
        return rows_view(raw, m["pitch"], np.float16, w, h)[:, :, 0].astype(np.float32)
    if fmt == 56:  # D16_UNORM
        return rows_view(raw, m["pitch"], np.uint16, w, h)[:, :, 0].astype(np.float32) / 65535.0
    raise ValueError(f"unsupported depth format {fmt}")


def decode_mv(raw, m):
    fmt, w, h = m["format"], m["w"], m["h"]
    if fmt == 34:  # R16G16_FLOAT
        return rows_view(raw, m["pitch"], np.float16, w, h)[:, :, :2].astype(np.float32)
    if fmt == 16:  # R32G32_FLOAT
        return rows_view(raw, m["pitch"], np.float32, w, h)[:, :, :2]
    raise ValueError(f"unsupported mv format {fmt}")


def load_frame(path):
    meta = json.loads((path / "meta.json").read_text())
    return {
        "seq": meta["seq"],
        "color": decode_color((path / "color.bin").read_bytes(), meta["color"]),
        "depth": decode_depth((path / "depth.bin").read_bytes(), meta["depth"]),
        "mv": decode_mv((path / "mv.bin").read_bytes(), meta["mv"]),
        "meta": meta,
    }


def resize_nearest(a, h, w):
    ys = (np.arange(h) * a.shape[0] / h).astype(int)
    xs = (np.arange(w) * a.shape[1] / w).astype(int)
    return a[ys][:, xs]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", default=str(pathlib.Path(__file__).parent / "captured"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent / "data_real"))
    args = ap.parse_args()
    src = pathlib.Path(args.inp)
    dirs = sorted([p for p in src.glob("frame_*") if p.is_dir()],
                  key=lambda p: int(p.name.split("_")[1]))
    frames = [load_frame(p) for p in dirs]
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    made = 0
    for i in range(len(frames)):
        for n in (2, 3):
            j = i + n
            if j >= len(frames) or frames[j]["seq"] != frames[i]["seq"] + n:
                continue
            curr_f = frames[j]
            meta = curr_f["meta"]
            h, w = curr_f["color"].shape[:2]
            # Dispatch vectors (curr -> previous present, in vectors texels)
            # scaled to this interval and to output pixels.
            mv = curr_f["mv"].copy()
            for axis, (dim_out, dim_vec) in enumerate(((w, meta["mv"]["w"]), (h, meta["mv"]["h"]))):
                scale = meta["vectors_scale"][axis]
                sign = -1.0 if scale < 0 else 1.0
                mv[:, :, axis] *= sign * dim_out / max(dim_vec, 1) * n
            depth = curr_f["depth"]
            if depth.shape != (h, w):
                depth = resize_nearest(depth, h, w)
            for k in range(1, n):
                sample = {
                    "prev": frames[i]["color"],
                    "curr": curr_f["color"],
                    "mid": frames[i + k]["color"],
                    "mv": np.transpose(mv, (2, 0, 1)).astype(np.float16),
                    "depth": depth.astype(np.float16),
                    "t": np.float32(k / n),
                }
                np.savez_compressed(out / f"{made:06d}.npz", **sample)
                made += 1
    print(f"{made} samples from {len(frames)} captured frames -> {out}")


if __name__ == "__main__":
    main()
