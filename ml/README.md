# BUSKA frame-interpolation model (ml)

A small neural network that generates intermediate frames for the BUSKA
frame generator, trained specifically for this title's pipeline: it takes
the DLSS-upscaled previous/current frames, the current frame's motion
vectors and depth (the same inputs the layer already copies at the
upscaler dispatch), and a time fraction t, and predicts the frame at t
as a residual over an analytic warp-and-blend baseline.

One model covers every multiplier: t=0.5 is 2x, t=1/3 and 2/3 are 3x,
t=.25/.5/.75 are 4x.

## Layout

- `gen_dataset.py` — synthetic scene generator + dataset builder.
  A sample is an analytic scene (moving background pan, rigid textured
  objects — car-/pedestrian-like shapes included — at several depths)
  rendered at t = 0, .25, .5, .75, 1 with ground-truth curr->prev motion
  vectors and depth. `python ml/gen_dataset.py` materializes a small
  subset under `data/`; training streams the same generator on the fly
  (seeded by index), so it never repeats a scene.
- `model.py` — `BuskaInterp`: warp-blend baseline inside the module plus
  a 3-level UNet residual head (~0.6M params at base=24).
- `train.py` — training loop (Charbonnier loss, AdamW, cosine schedule),
  per-epoch validation PSNR against the warp-blend baseline and the
  repeat-current-frame baseline, best-checkpoint saving and ONNX export
  to `artifacts/buska_interp.onnx` (opset 17, dynamic batch/height/width).

## Run

```
pip install -r ml/requirements.txt
python ml/gen_dataset.py
python ml/train.py            # defaults suit the RTX 4060 8 GB dev box
```

## Honest scope

The bundled training data is synthetic: it teaches warp/blend/
disocclusion structure with exact motion/depth supervision, which the
game itself cannot label. It is a pretraining corpus, not GTA VI footage.
Fine-tuning on frames + motion vectors + depth captured from the game
through the layer's own dispatch copies is the next step before this
model replaces or assists DLSS-G in `vodka.exe`; the runtime contract
(input channels above, mv in output pixels curr->prev) already matches
what `dlssfg` hands to frame generation.
