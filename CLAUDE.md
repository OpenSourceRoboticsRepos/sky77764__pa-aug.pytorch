# CLAUDE.md

## What this is

Reference implementation of PA-AUG (Choi, Song, Kwak, "Part-Aware Data Augmentation for 3D Object Detection in
Point Cloud", IROS 2021). Only the augmentation is here: every ground-truth box is split into parts (Car: 8
octants; Pedestrian, Cyclist: 4 quadrants) and five part-level operations are applied to the points inside the
parts: **dropout** (remove the points of a part), **swap** (replace a part with the same part of another box of
the same class, normalised to box size and pose), **mix** (add those points instead), **sparse** (farthest-point
sampling of a dense part down to N points), **noise** (add N random points in a part); plus **jitter**. A
random-partition variant and KITTI-D/N/S/J robustness test-set generators are also in the file. The paper's
detectors were trained in second.pytorch / OpenPCDet (not in this repo; see sky77764/PA-AUG-MD3D). No weights.

## Layout

- `part_aware_augmentation.py` - `PartAwareAugmentation(points (N,4), gt_boxes (B,7), gt_names (B,), class_names,
  random_partition=False)`; `.augment(pa_aug_param)` returns `(points, gt_boxes_mask)`. Parameter string, e.g. the
  paper's KITTI setting `dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01` (`<op><N>_p<prob*10>`; add
  `random_` for random partitions). `create_robusteness_test_data("KITTI-D|N|S|J")` makes the robustness sets.
- `box_np_ops.py`, `geometry.py` - box/point-in-polygon helpers copied from second.pytorch (Numba).
  Boxes are lidar-frame `[x, y, z_center, dx, dy, dz, yaw]` (origin 0.5, 0.5, 0.5, OpenPCDet convention).
- `docs/methods.jpg` - figure of the five operations.

## Dependencies / gotchas

- NumPy < 1.24 (uses `np.bool`, `np.int`), Numba.
- `box_np_ops.py` imports `spconv.utils.rbbox_iou` at import time (spconv 1.x, CUDA build), but PA-AUG never
  calls it (only `riou_cc` does).
- `interpret_pa_aug_param` reads `param_list[i + 1]` after every operation token, so a string whose last token is
  an operation without a `pXX` suffix raises IndexError.
- `jittering` adds the noise to all 4 columns, so intensity is jittered too.

## Docker (replication)

- `Dockerfile` (`python:3.8-slim`, numpy 1.23.5, numba 0.56.4, matplotlib 3.7.5; CPU only, ~400 MB). `docker/shim/spconv`
  is a stub of `spconv.utils.rbbox_iou` put on `PYTHONPATH` so `box_np_ops` imports without spconv.
- `docker/demo/run_pa_aug_demo.py` (default `CMD`, non-root user): synthetic KITTI-like scene (ground plus
  sensor-facing faces of 4 Cars, 3 Pedestrians, 2 Cyclists), 16 checks: parameter parsing, partitioning, each
  operation with p=1 (dropout1/dropout4 masking, swap, mix, sparse40 FPS, noise10, jitter), 200 draws of the paper
  setting and of the random-partition variant, KITTI-D/N/S/J. Prints `[demo] RESULT: PASS|FAIL`; writes
  `pa_aug_example.npz` and `pa_aug_side_view.png` to `$PA_AUG_OUT` (or a temp dir).

```bash
docker build -t osrr/sky77764__pa-aug.pytorch:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/sky77764__pa-aug.pytorch:demo
```

## Training check (GPU, `docker/train/`)

The paper's claim (detector AP gain on KITTI val) needs training, done with the authors' OpenPCDet integration
(sky77764/PA-AUG-MD3D, pinned at a6b7200), with this repository's `part_aware_augmentation.py` installed in it.

- `docker/train/Dockerfile.train` (`nvidia/cuda:11.8.0-devel-ubuntu20.04`, Python 3.8, torch 2.0.1+cu118,
  spconv-cu118 2.3.6, numpy 1.23.5, numba 0.56.4; OpenPCDet CUDA ops built for sm 7.5/8.0/8.6). Image tag
  `osrr/sky77764__pa-aug.pytorch:train`.
- `docker/train/patch_pcdet.py` (applied at build): installs this repo's PA-AUG file; makes the unused
  `spconv.utils.rbbox_iou` import optional (spconv 2.x); falls back to a 375x1242 image size when KITTI images are
  absent (only LiDAR is used); swaps the KITTI-eval Numba CUDA rotated IoU for `rotate_iou_torch.py` (OpenPCDet's
  `boxes_overlap_bev_gpu`), because the Numba CUDA context segfaults when created after PyTorch's on driver 580.
- `docker/train/make_cfgs.py`: writes `<model>_osrr_noaug.yaml` (model config, road planes off) and
  `<model>_osrr_paaug.yaml` (same + `pa_aug` with the paper's KITTI string, appended after the basic augmentations).
- `docker/train/run_train_compare.sh` (default `CMD`): creates infos/GT database if missing, trains both configs
  with `--fix_random_seed` and the same schedule, prints the KITTI val AP blocks. Env: `MODEL` (pointpillar|second),
  `EPOCHS`, `BATCH`, `WORKERS`, `RUNS`.

```bash
docker build -f docker/train/Dockerfile.train -t osrr/sky77764__pa-aug.pytorch:train .
mkdir -p out   # must exist and be writable by uid 1000 before the run
docker run --rm --gpus all --shm-size=8g -v <kitti>:/data/kitti -v "$PWD/out:/out" \
  -e EPOCHS=80 -e BATCH=4 osrr/sky77764__pa-aug.pytorch:train
```
`<kitti>` holds `training/{velodyne,calib,label_2}` (and optionally `ImageSets/`; the full OpenPCDet split is
copied in if absent). Infos and the GT database are written into `<kitti>`.
