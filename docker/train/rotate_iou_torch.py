"""Drop-in replacement for kitti_object_eval_python.rotate_iou.rotate_iou_gpu_eval.

The original is a Numba CUDA kernel; with Numba 0.56/0.58 and this host's driver, creating the Numba CUDA
context in a process where PyTorch/spconv already use CUDA segfaults (cuCtxGetDevice). This version computes
the same rotated-rectangle intersection with OpenPCDet's own CUDA op (iou3d_nms boxes_overlap_bev_gpu).
Boxes are (x, y, w, l, angle); intersection areas do not depend on the sign convention of the angle as long as
both sets use the same one (a reflection maps one convention to the other and preserves areas).
"""
import numpy as np
import torch

from pcdet.ops.iou3d_nms import iou3d_nms_cuda


def _to_bev7(boxes):
    b = torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)).cuda()
    out = torch.zeros((b.shape[0], 7), dtype=torch.float32, device=b.device)
    out[:, 0:2] = b[:, 0:2]
    out[:, 3:5] = b[:, 2:4]
    out[:, 5] = 1.0
    out[:, 6] = b[:, 4]
    return out


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    n, k = boxes.shape[0], query_boxes.shape[0]
    if n == 0 or k == 0:
        return np.zeros((n, k), dtype=np.float32)
    with torch.cuda.device(device_id):
        a, b = _to_bev7(boxes), _to_bev7(query_boxes)
        inter = torch.zeros((n, k), dtype=torch.float32, device=a.device)
        iou3d_nms_cuda.boxes_overlap_bev_gpu(a, b, inter)
        area_a = (a[:, 3] * a[:, 4]).view(-1, 1)
        area_b = (b[:, 3] * b[:, 4]).view(1, -1)
        if criterion == -1:
            res = inter / torch.clamp(area_a + area_b - inter, min=1e-8)
        elif criterion == 0:
            res = inter / area_a
        elif criterion == 1:
            res = inter / area_b
        else:
            res = inter
        return res.cpu().numpy().astype(boxes.dtype)
