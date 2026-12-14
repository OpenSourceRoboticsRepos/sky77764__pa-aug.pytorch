---
venue: IROS
year: 2021
repo: sky77764__pa-aug.pytorch
url: https://github.com/sky77764/pa-aug.pytorch
commit: 45b730c
paper: Part-Aware Data Augmentation for 3D Object Detection in Point Cloud
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/run_pa_aug_demo.py, docker/shim/spconv/__init__.py, docker/shim/spconv/utils.py, docker/train/Dockerfile.train, docker/train/patch_pcdet.py, docker/train/make_cfgs.py, docker/train/rotate_iou_torch.py, docker/train/run_train_compare.sh
base_image: python:3.8-slim (demo); nvidia/cuda:11.8.0-devel-ubuntu20.04 (training)
gpu_required: optional
data: "synthetic scene (demo); KITTI object velodyne/calib/label_2 from the public S3 links, 2,948 of 7,481 training frames (5.4 GB; download throttled to ~0.2 MB/s and stopped)"
demo: applies PA-AUG to a synthetic KITTI-like scene with 16 checks; training rerun trains OpenPCDet PointPillars (authors' PA-AUG-MD3D fork) without and with PA-AUG, same seed, and compares KITTI val AP
run_command: "docker build -t osrr/sky77764__pa-aug.pytorch:demo . && docker run --rm osrr/sky77764__pa-aug.pytorch:demo; docker build -f docker/train/Dockerfile.train -t osrr/sky77764__pa-aug.pytorch:train . && docker run --rm --gpus all --shm-size=8g -v <kitti>:/data/kitti -v $PWD/out:/out -e EPOCHS=80 osrr/sky77764__pa-aug.pytorch:train"
result: partial
result_detail: "16/16 augmentation checks pass; PointPillars 80 ep on 1,456/1,492-frame KITTI train/val subset, 1 seed: 3D AP R11 mod Car 72.02 -> 72.52 (+0.50, paper +3.80), Ped 42.75 -> 45.13 (+2.38, paper +2.37), Cyc 54.73 -> 55.26 (+0.53, paper +6.83); Car R40 mod -0.38"
fixes: "NumPy 1.23.5; spconv rbbox_iou stub (demo) / optional import (training); KITTI split files from OpenPCDet v0.5.2 (fork lacks them); image size fallback 375x1242 (no images downloaded); KITTI-eval Numba CUDA rotated IoU segfaults after PyTorch CUDA init on driver 580, replaced by OpenPCDet boxes_overlap_bev_gpu (checked against shapely, max abs area error 0.0085); road planes off; partial ranged download of the velodyne zip"
image_size: 401 MB (demo); 13.8 GB (training)
build_minutes: 1 (demo); 15 (training)
work_minutes: 30 + 105 (rerun setup) + 250 (training wall time)
date: "2026-12-14"
---

## Summary

The repository is the reference implementation of PA-AUG (Choi, Song, Kwak, IROS 2021): a data augmentation for
LiDAR 3D object detection that divides each ground-truth box into parts (8 for Car, 4 for Pedestrian and Cyclist)
and applies five part-level operations (dropout, swap, mix, sparse, noise). It contains only the augmentation
(`part_aware_augmentation.py`) and two helper files from second.pytorch; there is no detector, data loader, dataset
or trained model. The paper's results (KITTI AP of detectors trained with PA-AUG, robustness on KITTI-D/N/S/J)
need training, which is out of scope, and no weights were released, so only the augmentation itself was checked.

A CPU-only Docker image runs the augmentation on a synthetic KITTI-like scene and checks the specific behaviour
of every operation, the paper's KITTI parameter string on 200 random draws (regular and random partitions) and
the generation of the four robustness test sets. All 16 checks pass. Result `partial`: the augmentation works as
described, the paper's quantitative claims cannot be checked without training.

## Repository

- `part_aware_augmentation.py` (830 lines): `PartAwareAugmentation(points, gt_boxes, gt_names, class_names,
  random_partition)`, `.augment(pa_aug_param)`, operations `dropout_partitions`, `swap_partitions(_random)`,
  `mix_partitions(_random)`, `make_points_sparse` (FPS), `jittering`, `generate_random_noise(_random)`,
  `create_robusteness_test_data` (KITTI-D/N/S/J).
- `box_np_ops.py`, `geometry.py`: Numba box utilities from second.pytorch.
- README: usage snippet and the paper's KITTI string `dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01`;
  points to sky77764/PA-AUG-MD3D for the OpenPCDet integration.
- No Dockerfile, no requirements file, no tests, no data.

## Steps

1. Read the README and the three Python files. Imports: numpy, numba, and `from spconv.utils import rbbox_iou` in
   `box_np_ops.py`. `rbbox_iou` is used only by `riou_cc` (rotated IoU), which the augmentation never calls; the
   functions PA-AUG uses are `points_corners_in_rbbox`, `points_in_corners`, `center_to_corner_box3d`,
   `corners_nd`, `rotation_3d_in_axis`. The code uses `np.bool` and `np.int`, removed in NumPy 1.24. Boxes use
   the gravity-centre convention (origin 0.5, 0.5, 0.5), i.e. OpenPCDet lidar boxes.
2. Data: looked for a small KITTI frame with labels on this machine; only an 800-point mmdetection3d test scan
   with one Pedestrian was found, which cannot exercise swap/mix (need two boxes of the same class). A synthetic
   scene is generated instead: ground points to 40 m plus the sensor-facing faces of 4 Cars, 3 Pedestrians and
   2 Cyclists, with density decreasing as 1/range^2 (172 to 2807 points per box, 39,349 points in total).
3. `Dockerfile`: `python:3.8-slim`, numpy 1.23.5, numba 0.56.4, matplotlib 3.7.5; `docker/shim/spconv` (stub of
   `spconv.utils.rbbox_iou` that raises NotImplementedError if called) on `PYTHONPATH`; non-root user `demo`.
   First build: about 1 minute, no errors.
4. `docker/demo/run_pa_aug_demo.py`: 16 checks (see Result). Each operation is run on its own with p=1 and its
   specific effect is verified: dropout empties exactly one part per box and the point count drops by its size;
   dropout4 empties all 4 parts of Pedestrians/Cyclists and these boxes are masked out of `gt_boxes_mask`; swap
   replaces a part by as many points as the same part of another same-class box and they lie inside the
   destination part; mix adds them; sparse cuts every part with more than 40 points to exactly 40 points, a subset
   of the originals; noise adds 10 points inside every part; jitter keeps counts and has the requested sigma.
   First run: 16/16 PASS. Then moved Numba/Matplotlib caches from `/tmp` to the user's home, renamed the figure,
   rebuilt and reran (same result), and tested writing outputs to a mounted folder with `--user`.
5. All containers ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` (no GPU).

## Result

```
[demo] scene: 39349 points, 9 boxes (4xCar, 3xPedestrian, 2xCyclist), points per box [2807, 1824, 526, 172, 1850, 605, 328, 1032, 208]
[demo] PASS  parse paper param string               {'dropout': 1, 'dropout_p': 0.2, 'swap': 1, 'swap_p': 0.2, 'mix': 1, 'mix_p': 0.2, 'sparse': 40, 'sparse_p': 0.1, 'noise': 10, 'noise_p': 0.1, 'jitter': 0, 'random': False}
[demo] PASS  partition: fg+bg == all points         fg 9352 + bg 29997 = 39349 (input 39349)
[demo] PASS  partition: Car 8 octants, Ped/Cyc 4 quads non-empty partitions per box [7, 7, 6, 6, 4, 4, 4, 4, 4]
[demo] PASS  dropout1: one partition emptied per box removed 910 points, 39349 -> 38439
[demo] PASS  dropout4: empty Ped/Cyc boxes masked out gt_boxes_mask [1, 1, 1, 1, 0, 0, 0, 0, 0]
[demo] PASS  swap: same part taken from same-class box 9 partitions swapped, all inside the destination part
[demo] PASS  mix: own + same-class part points      9 partitions mixed, all inside the destination part
[demo] PASS  sparse40 (FPS): dense parts cut to 40  38 partitions > 40 pts reduced to 40 (subset of originals)
[demo] PASS  noise10: +10 random pts inside each part 52 partitions x 10 points
[demo] PASS  jitter0.1: same count, xyz noise std ~0.1 std 0.0995 over 9352 points (intensity also jittered, std 0.1007)
[demo] PASS  paper config                           200 draws, 10 ms/frame, points 36735-41097 (input 39349), boxes kept 9-9; draws using dropout/swap/mix/sparse/jitter/noise: 179/173/173/197/0/197
[demo] PASS  paper config (random partition)        200 draws, 13 ms/frame, points 38107-43326 (input 39349), boxes kept 9-9; draws using dropout/swap/mix/sparse/jitter/noise: 165/69/71/61/0/199
[demo] PASS  robustness set KITTI-D                 drop largest part per box: 39349 -> 36570 points
[demo] PASS  robustness set KITTI-N                 20% points -> noise: 39349 -> 39349 points
[demo] PASS  robustness set KITTI-S                 FPS to 30%: 39349 -> 11804 points
[demo] PASS  robustness set KITTI-J                 jitter sigma 0.1: 39349 -> 39349 points
[demo] outputs written to /tmp/pa_aug_2llnrqqa
[demo] 16/16 checks passed
[demo] RESULT: PASS
```

The run takes about 15 s with `--cpus=3` (most of it Numba compilation). The side-view figure
(`pa_aug_side_view.png`) shows one Car, Pedestrian and Cyclist before and after all operations with p=1: parts
dropped, swapped parts, sparse parts and the uniform noise points are visible.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sky77764__pa-aug.pytorch.git
cd sky77764__pa-aug.pytorch
docker build -t osrr/sky77764__pa-aug.pytorch:demo .
docker run --rm --cpus=3 osrr/sky77764__pa-aug.pytorch:demo
# keep the example npz and figure:
mkdir -p out && docker run --rm --cpus=3 -v "$PWD/out:/out" -e PA_AUG_OUT=/out \
  --user "$(id -u):$(id -g)" osrr/sky77764__pa-aug.pytorch:demo
```

On a host whose default Docker runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is used.

## Limitations / notes

- Only the augmentation was checked. The paper's claims (AP gains of PointPillars/SECOND/PV-RCNN etc. trained with
  PA-AUG on KITTI, robustness on KITTI-D/N/S/J) need training detectors, which is out of scope; no trained weights
  are released in this repository.
- The input scene is synthetic (box faces plus ground), not a real KITTI frame. The checks are about the geometry
  and bookkeeping of the operations, which do not depend on how the points were captured.
- Upstream quirks seen while reading the code (not changed): `interpret_pa_aug_param` reads `param_list[i + 1]`
  after every operation token, so a string ending in an operation without a `pXX` suffix raises IndexError;
  `jittering` also adds noise to the intensity column; `get_partition_corners` calls `exit()` on a bad index.
- In the paper string "jitter" is absent, so jitter is never applied by `augment` with the KITTI setting (0 draws
  in the output above), consistent with the paper's five operations.

## Rerun (2026-12-13): training

The first run (main host) stopped at the augmentation because training was out of scope there. This rerun, on a
machine where training is in scope (RTX 3080 Laptop, 16 GB), trains one KITTI detector twice, without and with
PA-AUG, and compares the KITTI val AP gain with the paper's Table I.

### Setup

- Codebase: the authors' OpenPCDet integration `sky77764/PA-AUG-MD3D` (commit a6b7200), whose
  `pcdet/datasets/augmentor/part_aware_augmentation.py` is identical to this repository's file apart from the
  import style; the image installs this repository's file in its place. `docker/train/Dockerfile.train`:
  CUDA 11.8 devel, Python 3.8, torch 2.0.1+cu118, spconv-cu118 2.3.6, NumPy 1.23.5, Numba 0.56.4, OpenPCDet ops
  built for sm 7.5/8.0/8.6 (build about 15 min, 13.8 GB).
- Detector: **PointPillars** (the paper's Table I detector), OpenPCDet `pointpillar.yaml` (one 3-class network),
  default schedule: 80 epochs, batch 4, adam_onecycle LR 0.003. The PA-AUG config is the same file plus the
  `pa_aug` step with the paper's KITTI string `dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01`, appended after
  gt_sampling/flip/rotation/scaling as in the authors' `second_paaug.yaml` (`docker/train/make_cfgs.py`). Road
  planes are not used in either run (not downloaded). Both runs: `--fix_random_seed` (seed 666), 8 workers.
- Differences from the paper: the paper trains PointPillars in second.pytorch as two networks (Car: 160 epochs,
  batch 2; Ped/Cyc: 80 epochs, batch 1; Ped/Cyc network with its own PA-AUG probabilities, Table II) and averages 3
  repetitions; here one 3-class OpenPCDet network, one seed, the Car setting for all classes (as in the authors'
  OpenPCDet configs and README).

### Data

KITTI object data came from the public S3 links (no login needed): calib (27 MB) and label_2 (5.6 MB) in full.
Images were not downloaded (the LiDAR detector does not use them; OpenPCDet reads them only for the image size,
patched to fall back to 375x1242). For the 28.75 GB velodyne zip only the `training/` half (14.27 GB, the first
part of the archive) was fetched, with parallel HTTP range requests (`zpart.py`, kept in the scratch dir). The
link delivered about 4 MB/s at first, then dropped to about 0.2 MB/s (general internet speed on the host's WiFi
fell to ~0.4 MB/s, S3 per connection to ~20 KB/s); at that rate the rest would have taken over 10 hours, so the
download was stopped at 5.3 GB. The complete frames (CRC-checked) were 2,948 of 7,481, a quasi-random subset
spread over all frame ids. Intersecting with the standard split (OpenPCDet ImageSets) gives **1,456 train frames
(of 3,712) and 1,492 val frames (of 3,769)**. Both runs use exactly this subset; the gt-sampling database was
built from the 1,456 training frames (5,510 Cars).

### Problems and fixes

1. The fork ships no `data/kitti/ImageSets`: the split files are added from OpenPCDet's v0.5.2 tag.
2. `box_np_ops.py` imports `spconv.utils.rbbox_iou` (spconv 1.x only, unused by PA-AUG): made optional.
3. The KITTI evaluation's Numba CUDA rotated-IoU kernel segfaults in `cuCtxGetDevice` when the Numba context is
   created after PyTorch/spconv have used CUDA (driver 580.196; also with Numba 0.58.1). It is replaced by
   `docker/train/rotate_iou_torch.py`, which computes the same rotated-rectangle intersections with OpenPCDet's
   `iou3d_nms_cuda.boxes_overlap_bev_gpu`. Checked against shapely on 20x30 random boxes: max abs intersection
   error 0.0085 m^2.
4. The output folder must exist on the host before `docker run` (otherwise Docker creates it as root and the
   non-root user cannot write).
5. A pipeline smoke test (300 train / 150 val frames, 1 epoch, PA-AUG) ran end to end before the real runs.

### Timing

One epoch on the subset (364 iterations of batch 4) took about 85 s without PA-AUG and 100 s with it (0.2 s per
iteration on the GPU; PA-AUG adds CPU time in the 8 loader workers). The full default schedule (80 epochs) fit the
2 h per run budget: wall time 117 min (noaug) and 133 min (PA-AUG), including evaluation. GPU memory about 5.4 GB.

### Results (KITTI val subset, 1,492 frames, last epoch, 11-point AP as in the paper)

| 3D AP (R11) | Easy | Mod. | Hard |
|---|---|---|---|
| Car (IoU 0.7), PointPillars | 82.22 | 72.02 | 67.61 |
| Car, + PA-AUG | 84.12 | 72.52 | 68.11 |
| **Car gain** (paper) | **+1.90** (+3.41) | **+0.50** (+3.80) | **+0.50** (+1.64) |
| Pedestrian (IoU 0.5), PointPillars | 46.70 | 42.75 | 38.96 |
| Pedestrian, + PA-AUG | 50.11 | 45.13 | 41.41 |
| **Pedestrian gain** (paper) | **+3.41** (+2.91) | **+2.38** (+2.37) | **+2.45** (+1.53) |
| Cyclist (IoU 0.5), PointPillars | 75.77 | 54.73 | 50.62 |
| Cyclist, + PA-AUG | 75.57 | 55.26 | 51.63 |
| **Cyclist gain** (paper) | **-0.20** (+8.91) | **+0.53** (+6.83) | **+1.02** (+6.31) |

Paper Table I (PointPillars, full KITTI val, mean of 3 runs): Car 80.29/68.68/66.59 -> 83.70/72.48/68.23,
Cyclist 61.97/40.75/38.49 -> 70.88/47.58/44.80, Pedestrian 54.47/49.48/45.38 -> 57.38/51.85/46.91.

40-point AP (OpenPCDet's default metric), 3D, moderate: Car 73.67 -> 73.29 (-0.38), Pedestrian 40.49 -> 43.77
(+3.28), Cyclist 54.30 -> 54.59 (+0.29). BEV R11 moderate: Car 83.04 -> 82.70, Pedestrian 50.49 -> 53.97,
Cyclist 57.62 -> 61.60.

Excerpt (last-epoch evaluation, `Car AP@0.70, 0.70, 0.70`):

```
noaug   3d   AP:82.2185, 72.0216, 67.6081
paaug   3d   AP:84.1192, 72.5194, 68.1085
```

### Assessment

PA-AUG trains without problems in the authors' OpenPCDet integration and, with the same seed and schedule, gives
higher 3D AP on 8 of 9 R11 entries. The Pedestrian gain matches the paper (+2.38 vs +2.37 moderate). The Car
gain has the right sign but is much smaller than the paper's headline (+0.50 vs +3.80 moderate; -0.38 with R40),
and the Cyclist gain is far smaller (+0.53 vs +6.83). Caveats that limit the comparison: one seed (the paper
averages three; seed-to-seed variation was not measured here, and differences of about half a point, as for Car
and Cyclist, may be within it), 39% of the KITTI training/val frames, a different and stronger
baseline (OpenPCDet 3-class PointPillars, Car moderate 72.0 on the subset vs the paper's 68.7 second.pytorch Car
network), the Car PA-AUG setting used for Ped/Cyc too, and no road planes. Result stays **partial**: the
augmentation is verified and the detector gain is reproduced in direction (clearly for Pedestrian), not in the
paper's magnitude for Car and Cyclist.

### How to reproduce (training)

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sky77764__pa-aug.pytorch.git
cd sky77764__pa-aug.pytorch
docker build -f docker/train/Dockerfile.train -t osrr/sky77764__pa-aug.pytorch:train .
# <kitti>/training/{velodyne,calib,label_2} from https://s3.eu-central-1.amazonaws.com/avg-kitti/
#   data_object_velodyne.zip, data_object_calib.zip, data_object_label_2.zip (images not needed)
mkdir -p out
docker run --rm --gpus all --shm-size=8g -v <kitti>:/data/kitti -v "$PWD/out:/out" \
  -e EPOCHS=80 -e BATCH=4 osrr/sky77764__pa-aug.pytorch:train
```

To use a subset, put `ImageSets/{train,val,test}.txt` in `<kitti>` (otherwise the full OpenPCDet split is copied
in). `MODEL=second` trains SECOND instead; `RUNS=paaug` runs only one configuration.
