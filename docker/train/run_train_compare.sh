#!/usr/bin/env bash
# Train PointPillars (MODEL=pointpillar, default; or second) on KITTI train (3712 frames) without and with PA-AUG, same seed and schedule, and print
# the KITTI val (3769 frames) AP of both. Env: EPOCHS (10), BATCH (4), WORKERS (8), RUNS ("noaug paaug"), MODEL.
# KITTI at /data/kitti (training/{velodyne,calib,label_2}, written: infos + gt_database), outputs at /out.
set -euo pipefail
EPOCHS=${EPOCHS:-10}
BATCH=${BATCH:-4}
WORKERS=${WORKERS:-8}
RUNS=${RUNS:-"noaug paaug"}
MODEL=${MODEL:-pointpillar}
TAG="osrr_e${EPOCHS}_b${BATCH}"

cd /opt/pcdet
mkdir -p data /out /data/kitti/ImageSets
cp -n /opt/kitti_ImageSets/* /data/kitti/ImageSets/
ln -sfn /data/kitti data/kitti
ln -sfn /out output

if [ ! -f data/kitti/kitti_dbinfos_train.pkl ]; then
  echo "[train] creating KITTI infos and GT database"
  python3 -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
fi

# Configs: the base model config (no road planes, which are not downloaded; same for both runs) and the
# same config with the pa_aug step appended to the augmentor list (the paper's KITTI setting).
python3 /opt/pa-aug/docker/train/make_cfgs.py tools/cfgs/kitti_models "$MODEL"

cd tools
for r in $RUNS; do
  echo "[train] ===== $MODEL $r: $EPOCHS epochs, batch $BATCH, seed 666 ====="
  start=$(date +%s)
  python3 train.py --cfg_file cfgs/kitti_models/${MODEL}_osrr_$r.yaml --epochs "$EPOCHS" --batch_size "$BATCH" \
    --workers "$WORKERS" --fix_random_seed --extra_tag "$TAG" --max_ckpt_save_num 2
  echo "[train] $r wall time $(( ($(date +%s) - start) / 60 )) min"
done

echo "[train] ===== KITTI val results (last epoch) ====="
for r in $RUNS; do
  log=$(ls -t /out/kitti_models/${MODEL}_osrr_$r/$TAG/log_train_*.txt | head -1)
  echo "--- $r ($log)"
  grep -A3 -E "^(Car|Pedestrian|Cyclist) AP(_R40)?@0\.(70|50), 0\.(70|50), 0\.(70|50):" "$log" | tail -24
done
echo "[train] RESULT: DONE"
