"""Patch the authors' OpenPCDet fork (sky77764/PA-AUG-MD3D) for this replication image.

1. Use this repository's part_aware_augmentation.py (identical apart from the import style).
2. box_np_ops imports spconv.utils.rbbox_iou, which spconv 2.x no longer has and PA-AUG never calls.
3. KITTI camera images are not downloaded (the LiDAR detector does not use them); OpenPCDet reads them
   only for the image size (FOV crop, 2D box clipping), so fall back to the usual 375 x 1242 when absent.
4. KITTI evaluation: the Numba CUDA rotated-IoU kernel segfaults when its context is created after PyTorch's
   (driver 580, Numba 0.56); use rotate_iou_torch.py (same intersection via OpenPCDet's iou3d_nms op).

usage: python3 patch_pcdet.py <openpcdet root> <pa-aug repo root>
"""
import sys
from pathlib import Path


def replace_once(path, old, new):
    text = path.read_text()
    if old not in text:
        raise SystemExit(f"patch target not found in {path}: {old!r}")
    path.write_text(text.replace(old, new, 1))
    print(f"patched {path}")


def main():
    pcdet_root, paaug_root = Path(sys.argv[1]), Path(sys.argv[2])
    aug_dir = pcdet_root / "pcdet" / "datasets" / "augmentor"

    src = (paaug_root / "part_aware_augmentation.py").read_text()
    src = src.replace("import box_np_ops\n", "from . import box_np_ops\n", 1)
    (aug_dir / "part_aware_augmentation.py").write_text(src)
    print("installed part_aware_augmentation.py from the pa-aug.pytorch repository")

    replace_once(aug_dir / "box_np_ops.py",
                 "from spconv.utils import rbbox_iou\n",
                 "try:\n    from spconv.utils import rbbox_iou\nexcept ImportError:  # spconv 2.x; unused by PA-AUG\n"
                 "    rbbox_iou = None\n")

    replace_once(pcdet_root / "pcdet" / "datasets" / "kitti" / "kitti_dataset.py",
                 "        assert img_file.exists()\n        return np.array(io.imread(img_file).shape[:2], dtype=np.int32)",
                 "        if not img_file.exists():  # images not downloaded: typical KITTI size\n"
                 "            return np.array([375, 1242], dtype=np.int32)\n"
                 "        return np.array(io.imread(img_file).shape[:2], dtype=np.int32)")

    eval_dir = pcdet_root / "pcdet" / "datasets" / "kitti" / "kitti_object_eval_python"
    (eval_dir / "rotate_iou_torch.py").write_text((Path(__file__).parent / "rotate_iou_torch.py").read_text())
    replace_once(eval_dir / "eval.py", "from .rotate_iou import rotate_iou_gpu_eval\n",
                 "from .rotate_iou_torch import rotate_iou_gpu_eval\n")


if __name__ == "__main__":
    main()
