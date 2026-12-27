"""Train the BUSKA interpolation network on synthetic scenes.

Data is generated on the fly (gen_dataset.make_sample, seeded by index),
so training never runs out of fresh scenes; gen_dataset.py materializes a
small file subset of the same distribution under data/ for inspection.

    python ml/train.py                  # defaults: ~900 steps on CUDA
    python ml/train.py --epochs 20 --samples-per-epoch 2048 --batch 8

Outputs artifacts/buska_interp_best.pt and artifacts/buska_interp.onnx.
Validation prints PSNR of the model against the analytic warp-blend
baseline and against repeating the current frame, per time fraction
(t=.25/.5/.75 cover 4x/2x, and the network is t-conditioned for 3x too).
"""

import argparse
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from gen_dataset import TIMES, make_sample
from model import BuskaInterp, warp_baseline

HERE = pathlib.Path(__file__).parent


class Synth(Dataset):
    def __init__(self, n, seed0, size=256):
        self.n = n
        self.seed0 = seed0
        self.size = size
        self.epoch = 0

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed0 + idx * 7919 + self.epoch * 104729)
        s = make_sample(self.seed0 + idx * 7919 + self.epoch * 104729, self.size)
        k = int(rng.integers(0, 3))  # which mid frame: t = .25/.5/.75
        t = (0.25, 0.5, 0.75)[k]

        def chw(a):
            return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)

        prev, curr, mid = chw(s["prev"]), chw(s["curr"]), chw(s["mids"][k])
        mv = torch.from_numpy(s["mv"].astype(np.float32))
        depth = torch.from_numpy(s["depth"].astype(np.float32)).unsqueeze(0)
        if rng.random() < 0.5:  # horizontal flip: mirror x, negate mv.x
            prev, curr, mid = prev.flip(-1), curr.flip(-1), mid.flip(-1)
            mv = mv.flip(-1).clone()
            mv[0] = -mv[0]
            depth = depth.flip(-1)
        h, w = prev.shape[-2:]
        tmap = torch.full((1, h, w), t)
        x = torch.cat([prev, curr, mv, depth, tmap], dim=0)
        return x, mid, t


class Real(Dataset):
    """Captured samples from build_dataset.py: npz with prev/curr/mid
    (uint8 HWC), mv (2,H,W px), depth (H,W), t. Random 256 crops."""

    def __init__(self, files, repeat, size=256):
        self.files = files
        self.repeat = repeat
        self.size = size
        self.epoch = 0
        self._cache = {}

    def __len__(self):
        return len(self.files) * self.repeat

    def _load(self, i):
        if i not in self._cache:
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = dict(np.load(self.files[i]))
        return self._cache[i]

    def __getitem__(self, idx):
        rng = np.random.default_rng(555_000 + idx * 7919 + self.epoch * 104729)
        s = self._load(idx % len(self.files))

        def chw(a):
            return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)

        prev, curr, mid = chw(s["prev"]), chw(s["curr"]), chw(s["mid"])
        mv = torch.from_numpy(s["mv"].astype(np.float32)).clone()
        depth = torch.from_numpy(s["depth"].astype(np.float32)).unsqueeze(0)
        h, w = prev.shape[-2:]
        size = self.size
        if h < size or w < size:  # small captures: nearest-upsample whole frame
            f = lambda a: torch.nn.functional.interpolate(a.unsqueeze(0), size=(max(h, size), max(w, size)),
                                                          mode="nearest").squeeze(0)
            prev, curr, mid, mv, depth = f(prev), f(curr), f(mid), f(mv), f(depth)
            h, w = prev.shape[-2:]
        y0 = int(rng.integers(0, h - size + 1))
        x0 = int(rng.integers(0, w - size + 1))
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        prev, curr, mid = prev[:, sl[0], sl[1]], curr[:, sl[0], sl[1]], mid[:, sl[0], sl[1]]
        mv, depth = mv[:, sl[0], sl[1]], depth[:, sl[0], sl[1]]
        if rng.random() < 0.5:
            prev, curr, mid = prev.flip(-1), curr.flip(-1), mid.flip(-1)
            mv = mv.flip(-1).clone()
            mv[0] = -mv[0]
            depth = depth.flip(-1)
        t = float(s["t"])
        tmap = torch.full((1, size, size), t)
        x = torch.cat([prev, curr, mv, depth, tmap], dim=0)
        return x.contiguous(), mid.contiguous(), torch.tensor(t)


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return -10.0 * np.log10(max(mse, 1e-12))


@torch.no_grad()
def validate(model, device, n=48, size=256):
    model.eval()
    rows = {}
    for k in range(n):
        s = make_sample(777_000 + k, size)

        def chw(a):
            return torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

        prev, curr = chw(s["prev"]), chw(s["curr"])
        mv = torch.from_numpy(s["mv"].astype(np.float32)).unsqueeze(0)
        depth = torch.from_numpy(s["depth"].astype(np.float32)).unsqueeze(0).unsqueeze(0)
        for ti, t in enumerate((0.25, 0.5, 0.75)):
            target = chw(s["mids"][ti]).to(device)
            h, w = prev.shape[-2:]
            x = torch.cat([prev, curr, mv, depth, torch.full((1, 1, h, w), t)], dim=1).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(x)
            base = warp_baseline(prev.to(device), curr.to(device), mv.to(device), torch.tensor(t, device=device))
            r = rows.setdefault(t, [0.0, 0.0, 0.0])
            r[0] += psnr(out.float(), target)
            r[1] += psnr(base, target)
            r[2] += psnr(curr.to(device), target)
    model.train()
    return {t: tuple(v / n for v in vals) for t, vals in rows.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--samples-per-epoch", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--real-data", default=None,
                    help="directory of build_dataset.py npz samples to mix in")
    ap.add_argument("--real-frac", type=float, default=0.5,
                    help="share of each epoch's samples that are real captures")
    ap.add_argument("--out", default=str(HERE / "artifacts"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    model = BuskaInterp(args.base).to(device)
    print(f"device={device} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"steps={args.epochs * args.samples_per_epoch // args.batch}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * (args.samples_per_epoch // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total, 1))
    ds = Synth(args.samples_per_epoch, args.seed * 1000, args.size)
    if args.real_data:
        files = sorted(pathlib.Path(args.real_data).glob("*.npz"))
        if files:
            n_real = int(args.samples_per_epoch * args.real_frac)
            repeat = -(-n_real // len(files))
            real = Real(files, repeat, args.size)
            ds = ConcatDataset([Synth(args.samples_per_epoch - n_real, args.seed * 1000, args.size), real])
            print(f"real data: {len(files)} samples x{repeat} (target {n_real}/epoch)", flush=True)
        else:
            print(f"real data: no npz in {args.real_data}, synthetic only", flush=True)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        for sub in getattr(ds, "datasets", [ds]):
            sub.epoch = epoch
        loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
        for x, y, _t in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(x)
                loss = torch.sqrt((pred - y) ** 2 + 1e-6).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                print(f"step {step}/{total} epoch {epoch} loss={loss.item():.4f} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
        score = validate(model, device, size=args.size)
        mean_model = np.mean([v[0] for v in score.values()])
        for t, (pm, pb, pc) in sorted(score.items()):
            print(f"  val t={t}: model {pm:.2f} dB | warp-blend {pb:.2f} | repeat curr {pc:.2f}", flush=True)
        print(f"epoch {epoch} done, mean model PSNR {mean_model:.2f} dB", flush=True)
        if mean_model > best:
            best = mean_model
            torch.save({"state": model.state_dict(), "base": args.base, "psnr": best},
                       out_dir / "buska_interp_best.pt")
            print(f"  saved best ({best:.2f} dB)", flush=True)

    torch.save({"state": model.state_dict(), "base": args.base, "psnr": best},
               out_dir / "buska_interp_last.pt")
    model.eval()
    dummy = torch.zeros(1, 10, args.size, args.size)
    torch.onnx.export(
        model, dummy, str(out_dir / "buska_interp.onnx"),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                      "output": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"exported {out_dir / 'buska_interp.onnx'} best={best:.2f} dB total={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
