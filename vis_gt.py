"""
Visualize ground-truth 3D boxes through the full train_pipeline
(with random resize/crop/flip augmentation) to verify that GT after
data augmentation is correct.

Usage:
    python vis_gt.py                                          # train pipeline, first 50 frames
    python vis_gt.py --data-pkl /path/to/train.pkl            # custom data
    python vis_gt.py --max-frames 20 --bev                    # with bird's eye view
"""
import argparse
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mmcv import Config
from mmdet3d.datasets import build_dataset
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Color palette (BGR)
# ---------------------------------------------------------------------------
CLASS_COLORS = {
    'small_car': (0, 128, 255),
    'big_car': (0, 200, 100),
    'pedestrian': (0, 100, 255),
    'general_object': (128, 128, 128),
}

BOX_EDGES = [
    (0, 4), (4, 7), (7, 3), (3, 0),  # bottom face
    (1, 5), (5, 6), (6, 2), (2, 1),  # top face
    (0, 1), (4, 5), (7, 6), (3, 2),  # vertical edges
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def get_3d_box_corners(box):
    """Convert [x, y, z, l, w, h, yaw] to 8 corners in LiDAR frame.

    Matches mmdet3d LiDARInstance3DBoxes convention:
      - tensor[:, :3] = bottom center (origin=(0.5, 0.5, 0))
      - tensor[:, 3:6] = [l, w, h] (x_size=l along x-front, y_size=w along y-left)
    """
    x, y, z, l, w, h, yaw = (box[:7].astype(np.float64) if isinstance(box[:7], np.ndarray)
                              else [float(v) for v in box[:7]])
    # origin=(0.5, 0.5, 0): xy centered, z anchored at bottom
    corners_norm = np.array([
        [-0.5, -0.5,  0.0],  # 0: rear-right-bottom
        [-0.5, -0.5,  1.0],  # 1: rear-right-top
        [-0.5,  0.5,  1.0],  # 2: rear-left-top
        [-0.5,  0.5,  0.0],  # 3: rear-left-bottom
        [ 0.5, -0.5,  0.0],  # 4: front-right-bottom
        [ 0.5, -0.5,  1.0],  # 5: front-right-top
        [ 0.5,  0.5,  1.0],  # 6: front-left-top
        [ 0.5,  0.5,  0.0],  # 7: front-left-bottom
    ], dtype=np.float32)
    corners = corners_norm * np.array([l, w, h], dtype=np.float32)
    cos_a, sin_a = np.cos(yaw), np.sin(yaw)
    rot = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=np.float32)
    corners = corners @ rot.T + np.array([x, y, z], dtype=np.float32)
    return corners


def project_point_to_image(point, lidar2img):
    """Project a 3D LiDAR point to image pixel coordinates."""
    p_homo = np.append(point, 1.0)
    p_cam = lidar2img @ p_homo
    if p_cam[2] <= 0:
        return None
    return np.array([p_cam[0] / p_cam[2], p_cam[1] / p_cam[2]])


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _clip(pt, img_w, img_h):
    return (max(0, min(int(pt[0]), img_w - 1)),
            max(0, min(int(pt[1]), img_h - 1)))


def draw_boxes_on_image(img, boxes_3d, names, lidar2img, class_names,
                         line_width, font_scale, gt_color=None):
    """Draw 3D boxes as wireframes.  If gt_color is given, all boxes use it."""
    img_h, img_w = img.shape[:2]

    for box_3d, name in zip(boxes_3d, names):
        color = gt_color if gt_color else CLASS_COLORS.get(name, (255, 255, 255))

        corners_3d = get_3d_box_corners(box_3d)
        corners_2d = []
        for corner in corners_3d:
            pt = project_point_to_image(corner, lidar2img)
            corners_2d.append(pt)

        for i, j in BOX_EDGES:
            p1, p2 = corners_2d[i], corners_2d[j]
            if p1 is not None and p2 is not None:
                p1_c = _clip(p1, img_w, img_h)
                p2_c = _clip(p2, img_w, img_h)
                cv2.line(img, p1_c, p2_c, color, line_width)

        # Label
        top_pts = [corners_2d[k] for k in [4, 5, 6, 7] if corners_2d[k] is not None]
        if not top_pts:
            top_pts = [p for p in corners_2d if p is not None]
        if not top_pts:
            continue

        cx = int(np.mean([p[0] for p in top_pts]))
        cy = int(np.min([p[1] for p in top_pts]))
        cx, cy = _clip((cx, cy), img_w, img_h)

        label_text = name
        (text_w, text_h), _ = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            max(line_width // 2, 1))
        label_y = max(0, cy - 4)
        cv2.rectangle(img, (cx, label_y - text_h - 2),
                      (cx + text_w, label_y), color, -1)
        cv2.putText(img, label_text, (cx, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                    max(line_width // 2, 1), cv2.LINE_AA)

    return img


def draw_bev(boxes_3d, names, class_names, range_m=60, img_size=800):
    """Bird's eye view with oriented boxes."""
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 240
    scale = img_size / (2 * range_m)

    def to_pixel(x, y):
        return (int(img_size / 2 + y * scale),
                int(img_size / 2 - x * scale))

    for i in range(-range_m, range_m + 1, 10):
        cv2.line(img, to_pixel(-range_m, i), to_pixel(range_m, i), (200, 200, 200), 1)
        cv2.line(img, to_pixel(i, -range_m), to_pixel(i, range_m), (200, 200, 200), 1)

    ego_x, ego_y = to_pixel(0, 0)
    cv2.rectangle(img, (ego_x - 4, ego_y - 4), (ego_x + 4, ego_y + 4), (0, 0, 255), -1)
    cv2.arrowedLine(img, (ego_x, ego_y), to_pixel(3, 0), (0, 0, 255), 2, tipLength=0.3)

    for box_3d, name in zip(boxes_3d, names):
        color = CLASS_COLORS.get(name, (255, 255, 255))
        corners = get_3d_box_corners(box_3d)
        bev_pts = np.array([to_pixel(corners[i, 0], corners[i, 1]) for i in range(4)],
                           dtype=np.int32)
        cv2.polylines(img, [bev_pts], True, color, 1)
        cv2.fillPoly(img, [bev_pts], color + (40,))
        cx, cy = to_pixel(box_3d[0], box_3d[1])
        cv2.putText(img, name[:4], (cx - 10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

    cv2.putText(img, 'FRONT ^', (img_size // 2 - 25, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _unwrap(x):
    """Extract numpy array from DataContainer or tensor."""
    # DataContainer (check by class name — numpy also has .data, so can't use hasattr)
    if type(x).__name__ == 'DataContainer':
        x = x.data
    # BaseInstance3DBoxes (e.g. LiDARInstance3DBoxes) — use .tensor directly
    if hasattr(x, 'tensor') and not isinstance(x, (np.ndarray, list, tuple, dict)):
        return x.tensor.cpu().numpy() if hasattr(x.tensor, 'cpu') else np.asarray(x.tensor)
    # torch tensor
    if hasattr(x, 'numpy') and callable(x.numpy):
        return x.cpu().numpy()
    # numpy array
    if isinstance(x, np.ndarray):
        return x
    # dict → unwrap values recursively
    if isinstance(x, dict):
        return {k: _unwrap(v) for k, v in x.items()}
    # list / tuple → recurse
    if isinstance(x, (list, tuple)):
        result = [_unwrap(v) for v in x]
        # single-element list → unwrap
        if len(result) == 1:
            return result[0]
        return result
    # scalar fallback
    return np.asarray(x)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize GT boxes through DataLoader pipeline')
    parser.add_argument('--config', type=str,
                        default='projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e_qirui.py')
    parser.add_argument('--data-pkl', type=str,
                        default='/data1/ziyi/qirui_train/qirui_temporal_infos_test_10.pkl')
    parser.add_argument('--out-dir', type=str, default='./vis_gt_output')
    parser.add_argument('--max-frames', type=int, default=50)
    parser.add_argument('--bev', action='store_true')
    parser.add_argument('--line-width', type=int, default=2)
    parser.add_argument('--font-scale', type=float, default=0.5)
    parser.add_argument('--vis-scale', type=int, default=4,
                        help='Upscale output images by this factor for better viewing')
    parser.add_argument('--uniform-color', action='store_true',
                        help='Use a single color for all GT boxes')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    # ---- Register plugins ----
    cfg = Config.fromfile(args.config)
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        plugin_dir = cfg.plugin_dir
        parts = os.path.dirname(plugin_dir).split('/')
        module_path = parts[0]
        for m in parts[1:]:
            module_path = module_path + '.' + m
        importlib.import_module(module_path)

    # ---- Use train_pipeline directly from config ----
    cfg.data.test.ann_file = args.data_pkl
    cfg.data.test.pipeline = cfg.train_pipeline
    cfg.data.test.test_mode = False         # needed for LoadAnnotations3D
    cfg.data.test.filter_empty_gt = False
    cfg.data.test.use_valid_flag = True     # camera-only data has num_lidar_pts=0
    if hasattr(cfg.data.test, 'seq_mode'):
        cfg.data.test.seq_mode = False

    dataset = build_dataset(cfg.data.test)
    print(f'Dataset: {len(dataset)} samples, classes: {dataset.CLASSES}')

    # Override __getitem__ at class level (instance-level doesn't work for [])
    # to skip union2one (queue/stack logic). This gives us clean pipeline output.
    def viz_getitem(self, idx):
        input_dict = self.get_data_info(idx)
        if not self.seq_mode:
            input_dict.update(dict(prev_exists=False))
        self.pre_pipeline(input_dict)
        return self.pipeline(input_dict)

    type(dataset).__getitem__ = viz_getitem

    data_loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=lambda x: x,  # return list of dicts as-is
    )

    # ---- Iterate frames ----
    n_frames = min(args.max_frames, len(dataset))
    os.makedirs(args.out_dir, exist_ok=True)
    if args.bev:
        os.makedirs(os.path.join(args.out_dir, 'bev'), exist_ok=True)

    gt_color = (0, 255, 0) if args.uniform_color else None

    # De-normalization params
    mean = np.array(cfg.img_norm_cfg['mean'], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(cfg.img_norm_cfg['std'], dtype=np.float32).reshape(1, 3, 1, 1)

    for idx, batch in enumerate(tqdm(data_loader, desc='Rendering GT')):
        if idx >= n_frames:
            break

        data = batch[0]

        # ---- Extract GT ----
        gt_boxes_3d = _unwrap(data['gt_bboxes_3d'])       # (M, 9) or (M, 7)
        gt_labels_3d = _unwrap(data['gt_labels_3d'])       # (M,)
        if len(gt_boxes_3d) == 0:
            continue
        gt_labels_3d = gt_labels_3d.astype(np.int64)
        gt_names = [dataset.CLASSES[l] for l in gt_labels_3d]

        # ---- Extract processed image ----
        img_tensor = _unwrap(data['img'])                  # (1, N, 3, H, W) or (N, 3, H, W)
        img_metas = _unwrap(data['img_metas'])             # dict
        lidar2img_all = _unwrap(data['lidar2img'])         # (N, 4, 4)

        # Strip batch dim if present (DefaultFormatBundle/PETRFormatBundle adds it)
        if img_tensor.ndim == 5 and img_tensor.shape[0] == 1:
            img_tensor = img_tensor[0]                      # (N, 3, H, W)
        if lidar2img_all.ndim == 4 and lidar2img_all.shape[0] == 1:
            lidar2img_all = lidar2img_all[0]                # (N, 4, 4)

        # ResizeCropFlipRotImage already updated lidar2img = intrinsics @ extrinsics,
        # so lidar2img already correctly maps to the resized+cropped image.
        # No additional scaling needed.

        # De-normalize: RGB, normalized → BGR, uint8
        img_vis = img_tensor * std + mean
        img_vis = img_vis[:, ::-1, :, :]                   # RGB → BGR
        img_vis = np.clip(img_vis, 0, 255).astype(np.uint8)
        img_vis = img_vis.transpose(0, 2, 3, 1)            # (N, H, W, 3)

        # ---- Metadata ----
        scene = img_metas['scene_token']
        # scene can be a numpy array (possibly 0-d)
        if isinstance(scene, np.ndarray):
            scene = str(scene.item()) if scene.ndim == 0 else str(scene[0])
        elif isinstance(scene, (list, tuple)):
            scene = str(scene[0]) if len(scene) > 0 else 'unknown'
        scene = str(scene)  # ensure it's a string

        # frame_idx: try from img_metas, fall back to dataset data_infos
        frame_idx = idx
        if idx < len(dataset.data_infos):
            frame_idx = dataset.data_infos[idx].get('frame_idx', idx)

        # Cam names from data_infos (pipeline strips this info)
        cam_names = list(dataset.data_infos[idx]['cams'].keys())

        # ---- Render per camera ----
        for cam_idx in range(min(img_vis.shape[0], len(lidar2img_all))):
            img = img_vis[cam_idx].copy()
            lidar2img = lidar2img_all[cam_idx]

            img = draw_boxes_on_image(
                img, gt_boxes_3d, gt_names, lidar2img,
                dataset.CLASSES, args.line_width, args.font_scale, gt_color)

            cam_name = cam_names[cam_idx] if cam_idx < len(cam_names) else f'cam{cam_idx}'
            cv2.putText(img,
                        f'GT | scene: {scene}  frame: {frame_idx}  cam: {cam_name}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            scene_dir = os.path.join(args.out_dir, scene.replace('/', '_'))
            os.makedirs(scene_dir, exist_ok=True)
            out_name = f'gt_frame_{frame_idx:06d}_{cam_name}.jpg'
            if args.vis_scale > 1:
                h, w = img.shape[:2]
                img = cv2.resize(img, (w * args.vis_scale, h * args.vis_scale),
                                 interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(scene_dir, out_name), img)

        # ---- BEV ----
        if args.bev:
            bev_img = draw_bev(gt_boxes_3d, gt_names, dataset.CLASSES)
            scene_dir = os.path.join(
                args.out_dir, 'bev', scene.replace('/', '_'))
            os.makedirs(scene_dir, exist_ok=True)
            out_name = f'gt_bev_frame_{frame_idx:06d}.jpg'
            if args.vis_scale > 1:
                h, w = bev_img.shape[:2]
                bev_img = cv2.resize(bev_img, (w * args.vis_scale, h * args.vis_scale),
                                     interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(scene_dir, out_name), bev_img)

    print(f'\nDone! Visualizations saved to {args.out_dir}')


if __name__ == '__main__':
    main()
