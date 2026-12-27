"""BUSKA frame-interpolation network.

One small UNet used for every multiplier: the caller gives the previous
and current DLSS-upscaled frames, the current frame's motion vectors
(curr -> prev, in output pixels) and depth, and the time fraction
t in (0, 1) of the frame to make (0.5 = 2x, 1/3 and 2/3 = 3x,
.25/.5/.75 = 4x). The net predicts a residual over the analytic
warp-and-blend baseline, which is computed inside the module so the
network only has to fix its failures: disocclusion ghosts, warp
stretching at edges, and sampling softness.

Input  (1, 10, H, W): prev RGB, curr RGB, mv xy, depth, t (const)
Output (1, 3, H, W): the interpolated frame in [0, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_baseline(prev, curr, mv, t):
    """Backward-warp both frames to time t and blend (mv: curr->prev px).

    `t` is a scalar or a (B, 1, 1, 1) per-batch time fraction.
    """
    b, _, h, w = prev.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, device=prev.device, dtype=torch.float32),
        torch.arange(w, device=prev.device, dtype=torch.float32),
        indexing="ij",
    )
    x = xs + 0.5
    y = ys + 0.5
    tt = t.reshape(-1, 1, 1) if torch.is_tensor(t) and t.dim() > 0 else t
    t4 = t.reshape(-1, 1, 1, 1) if torch.is_tensor(t) and t.dim() > 0 else t

    def grid(px, py):
        gx = 2.0 * px / w - 1.0
        gy = 2.0 * py / h - 1.0
        return torch.stack([gx, gy], dim=-1)

    from_prev = F.grid_sample(prev, grid(x + mv[:, 0] * tt, y + mv[:, 1] * tt),
                              mode="bilinear", padding_mode="border", align_corners=False)
    from_curr = F.grid_sample(curr, grid(x - mv[:, 0] * (1 - tt), y - mv[:, 1] * (1 - tt)),
                              mode="bilinear", padding_mode="border", align_corners=False)
    return from_prev * (1 - t4) + from_curr * t4


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(4, cout)
        self.n2 = nn.GroupNorm(4, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.silu(y + self.skip(x))


class BuskaInterp(nn.Module):
    """prev/curr/mv/depth/t -> interpolated frame. See module docstring."""

    def __init__(self, base=24):
        super().__init__()
        b = base
        # 10 input channels (prev3 curr3 mv2 depth1 t1) + 3 baseline = 13.
        self.inp = nn.Conv2d(13, b, 3, padding=1)
        self.e0 = Block(b, b)
        self.d1 = nn.Conv2d(b, b * 2, 2, stride=2)
        self.e1 = Block(b * 2, b * 2)
        self.d2 = nn.Conv2d(b * 2, b * 4, 2, stride=2)
        self.e2 = Block(b * 4, b * 4)
        self.d3 = nn.Conv2d(b * 4, b * 4, 2, stride=2)
        self.mid = Block(b * 4, b * 4)
        self.u2 = Block(b * 8, b * 2)
        self.u1 = Block(b * 4, b)
        self.u0 = Block(b * 2, b)
        self.out = nn.Conv2d(b, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        prev, curr, mv = x[:, :3], x[:, 3:6], x[:, 6:8]
        t = x[:, 9:10, :1, :1]
        base = warp_baseline(prev, curr, mv, t)
        z = F.silu(self.inp(torch.cat([x, base], dim=1)))
        s0 = self.e0(z)
        s1 = self.e1(F.silu(self.d1(s0)))
        s2 = self.e2(F.silu(self.d2(s1)))
        z = self.mid(F.silu(self.d3(s2)))
        z = self.u2(torch.cat([F.interpolate(z, size=s2.shape[-2:], mode="bilinear",
                                             align_corners=False), s2], dim=1))
        z = self.u1(torch.cat([F.interpolate(z, size=s1.shape[-2:], mode="bilinear",
                                             align_corners=False), s1], dim=1))
        z = self.u0(torch.cat([F.interpolate(z, size=s0.shape[-2:], mode="bilinear",
                                             align_corners=False), s0], dim=1))
        return (base + self.out(z)).clamp(0.0, 1.0)
