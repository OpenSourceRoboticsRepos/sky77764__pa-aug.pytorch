"""Write <model>_osrr_noaug.yaml and <model>_osrr_paaug.yaml next to <model>.yaml (OpenPCDet KITTI config).

noaug: the model's own augmentation list with USE_ROAD_PLANE off (road planes are not downloaded).
paaug: the same plus the pa_aug step with the paper's KITTI setting, applied after the basic augmentations
as in the authors' second_paaug.yaml.
usage: python3 make_cfgs.py <cfg dir> <model>
"""
import copy
import sys
from pathlib import Path

import yaml

PAPER_SETTING = "dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01"


def main():
    cfg_dir, model = Path(sys.argv[1]), sys.argv[2]
    cfg = yaml.safe_load((cfg_dir / f"{model}.yaml").read_text())
    data_cfg = cfg["DATA_CONFIG"]
    if "DATA_AUGMENTOR" not in data_cfg:
        base = yaml.safe_load((cfg_dir.parent / data_cfg["_BASE_CONFIG_"].split("cfgs/", 1)[1]).read_text())
        data_cfg["DATA_AUGMENTOR"] = base["DATA_AUGMENTOR"]
    for aug in data_cfg["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]:
        if "USE_ROAD_PLANE" in aug:
            aug["USE_ROAD_PLANE"] = False
    (cfg_dir / f"{model}_osrr_noaug.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    pa = copy.deepcopy(cfg)
    pa["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"].append({"NAME": "pa_aug", "EXP_NAME": PAPER_SETTING})
    (cfg_dir / f"{model}_osrr_paaug.yaml").write_text(yaml.safe_dump(pa, sort_keys=False))
    print("augmentors (paaug):", [a["NAME"] for a in pa["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]])


if __name__ == "__main__":
    main()
