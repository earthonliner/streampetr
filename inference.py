"""
StreamPETR Inference + Visualization Script.

Streaming inference on custom data, with 3D boxes projected onto camera images
in real time. No intermediate result files needed.

Usage:
    python inference.py                                    # infer all frames
    python inference.py --max-frames 50                    # quick test
    python inference.py --max-frames 100 --bev             # with bird's eye view
    python inference.py --max-frames 200 --fp16            # faster, lower memory
    python inference.py --score-thr 0.3                    # raise confidence threshold
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import DataContainer
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Color palette for 4 classes (BGR for OpenCV)
# ---------------------------------------------------------------------------
CLASS_COLORS = {
    'small_car': (0, 128, 255),
    'big_car': (0, 200, 100),
    'pedestrian': (0, 100, 255),
    'general_object': (128, 128, 128),
}

# 3D box edges: pairs of corner indices (0-7), mmdet3d LiDARInstance3DBoxes order
BOX_EDGES = [
    (0, 4), (4, 7), (7, 3), (3, 0),  # bottom face
    (1, 5), (5, 6), (6, 2), (2, 1),  # top face
    (0, 1), (4, 5), (7, 6), (3, 2),  # vertical edges
]


# ---------------------------------------------------------------------------
# CUDA compatibility patch
# ---------------------------------------------------------------------------
def _patch_torch_inverse():
    """Replace torch.Tensor.inverse with CPU fallback for CUDA < 11.8 + RTX 4090."""
    _orig_inverse = torch.Tensor.inverse

    @torch.no_grad()
    def _patched_inverse(self):
        if self.device.type == 'cuda':
            cpu_tensor = self.cpu()
            cpu_inv = _orig_inverse(cpu_tensor)
            return cpu_inv.to(self.device)
        return _orig_inverse(self)

    torch.Tensor.inverse = _patched_inverse
    return _orig_inverse

_patch_torch_inverse()


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def get_3d_box_corners(box):
    """Convert 3D box [x, y, z, l, w, h, yaw, ...] to 8 corners in LiDAR frame.

    Matches mmdet3d LiDARInstance3DBoxes convention:
      - tensor[:, :3] = bottom center (origin=(0.5, 0.5, 0))
      - tensor[:, 3:6] = [l, w, h] (l along x-front, w along y-left)
    """
    x, y, z, l, w, h, yaw = box[:7]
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


def draw_detections_on_image(img, detections, lidar2img, class_names,
                              score_thr, line_width, font_scale):
    """Draw 3D detection wireframes onto a camera image."""
    img_h, img_w = img.shape[:2]

    for box_3d, score, label in detections:
        if score < score_thr:
            continue

        class_name = class_names[int(label)]
        color = CLASS_COLORS.get(class_name, (255, 255, 255))

        # Project 8 corners
        corners_3d = get_3d_box_corners(box_3d)
        corners_2d = []
        for corner in corners_3d:
            pt = project_point_to_image(corner, lidar2img)
            corners_2d.append(pt)

        # Draw wireframe edges
        for i, j in BOX_EDGES:
            p1, p2 = corners_2d[i], corners_2d[j]
            if p1 is not None and p2 is not None:
                p1_c = _clip(p1, img_w, img_h)
                p2_c = _clip(p2, img_w, img_h)
                cv2.line(img, p1_c, p2_c, color, line_width)

        # Label at top-center of top face
        top_pts = [corners_2d[k] for k in [4, 5, 6, 7] if corners_2d[k] is not None]
        if not top_pts:
            top_pts = [p for p in corners_2d if p is not None]
        if not top_pts:
            continue

        cx = int(np.mean([p[0] for p in top_pts]))
        cy = int(np.min([p[1] for p in top_pts]))
        cx, cy = _clip((cx, cy), img_w, img_h)

        label_text = f'{class_name} {score:.2f}'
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


def draw_bev(detections, class_names, score_thr, range_m=60, img_size=800):
    """Draw bird's eye view with oriented boxes."""
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 240
    scale = img_size / (2 * range_m)

    def to_pixel(x, y):
        px = int(img_size / 2 + y * scale)
        py = int(img_size / 2 - x * scale)
        return px, py

    # Grid
    for i in range(-range_m, range_m + 1, 10):
        cv2.line(img, to_pixel(-range_m, i), to_pixel(range_m, i), (200, 200, 200), 1)
        cv2.line(img, to_pixel(i, -range_m), to_pixel(i, range_m), (200, 200, 200), 1)

    # Ego vehicle
    ego_x, ego_y = to_pixel(0, 0)
    cv2.rectangle(img, (ego_x - 4, ego_y - 4), (ego_x + 4, ego_y + 4), (0, 0, 255), -1)
    cv2.arrowedLine(img, (ego_x, ego_y), to_pixel(3, 0), (0, 0, 255), 2, tipLength=0.3)

    for box_3d, score, label in detections:
        if score < score_thr:
            continue
        class_name = class_names[int(label)]
        color = CLASS_COLORS.get(class_name, (255, 255, 255))
        corners = get_3d_box_corners(box_3d)
        # Bottom 4 corners for BEV
        bev_pts = np.array([to_pixel(corners[i, 0], corners[i, 1]) for i in range(4)],
                           dtype=np.int32)
        cv2.polylines(img, [bev_pts], True, color, 1)
        cv2.fillPoly(img, [bev_pts], color + (40,))
        cx, cy = to_pixel(box_3d[0], box_3d[1])
        cv2.putText(img, class_name[:4], (cx - 10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

    cv2.putText(img, 'FRONT ^', (img_size // 2 - 25, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def compute_ida_params(ida_aug_conf):
    """Compute ida_mat parameters (test mode) used by ResizeCropFlipRotImage.

    In test mode, _sample_augmentation computes:
        resize = max(fH/H, fW/W)
        crop = (crop_w, crop_h, crop_w+fW, crop_h+fH)

    The ida_mat transforms original → pipeline:
        u_pipe = resize * u_orig - crop_w
        v_pipe = resize * v_orig - crop_h

    Returns (resize, crop_w, crop_h).
    Use these to invert: u_orig = (u_pipe + crop_w) / resize
    """
    H, W = ida_aug_conf['H'], ida_aug_conf['W']
    fH, fW = ida_aug_conf['final_dim']
    resize = max(fH / H, fW / W)
    resize_dims = (int(W * resize), int(H * resize))
    newW, newH = resize_dims
    crop_h = int((1 - np.mean(ida_aug_conf['bot_pct_lim'])) * newH) - fH
    crop_w = int(max(0, newW - fW) / 2)
    return resize, crop_w, crop_h


def extract_data_for_simple_test(data, device):
    """Convert dataset DataContainers to simple_test kwargs with 5D img."""
    img_metas_dc = data['img_metas'][0]
    img_metas_data = img_metas_dc.data
    if isinstance(img_metas_data, dict):
        img_metas = [img_metas_data]
    else:
        img_metas = img_metas_data

    test_kwargs = {}
    for key in data:
        if key == 'img_metas':
            continue
        dc = data[key][0]
        if isinstance(dc, DataContainer):
            if dc.cpu_only:
                test_kwargs[key] = dc.data
            else:
                tensor = dc.data
                if isinstance(tensor, torch.Tensor):
                    tensor = tensor.to(device)
                test_kwargs[key] = tensor
        else:
            test_kwargs[key] = dc

    for key in test_kwargs:
        if isinstance(test_kwargs[key], torch.Tensor):
            test_kwargs[key] = test_kwargs[key].unsqueeze(0)

    return img_metas, test_kwargs


def build_scene_ordered_indices(dataset):
    """Sort indices by (scene_token, frame_idx) for streaming inference."""
    scene_order = []
    for idx in range(len(dataset)):
        info = dataset.data_infos[idx]
        scene_order.append((info['scene_token'], info.get('frame_idx', 0), idx))
    scene_order.sort(key=lambda x: (x[0], x[1]))
    return [item[2] for item in scene_order]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='StreamPETR Inference + Visualization')
    parser.add_argument('--config', type=str,
                        default='projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e_qirui.py')
    parser.add_argument('--checkpoint', type=str,
                        default='ckpts/stream_petr_r50_flash_704_bs2_seq_90e.pth')
    parser.add_argument('--data-pkl', type=str,
                        default='/data1/ziyi/qirui_train/qirui_temporal_infos_val.pkl')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--max-frames', type=int, default=-1)
    parser.add_argument('--fp16', action='store_true')
    # Visualization options
    parser.add_argument('--out-dir', type=str, default='./vis_output')
    parser.add_argument('--score-thr', type=float, default=0.25)
    parser.add_argument('--bev', action='store_true')
    parser.add_argument('--line-width', type=int, default=2)
    parser.add_argument('--font-scale', type=float, default=0.5)
    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    # ---- Step 1: Register plugins ----
    print('=' * 60)
    print('Step 1: Loading config and registering plugins')
    print('=' * 60)
    cfg = Config.fromfile(args.config)
    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        plugin_dir = cfg.plugin_dir
        parts = os.path.dirname(plugin_dir).split('/')
        module_path = parts[0]
        for m in parts[1:]:
            module_path = module_path + '.' + m
        importlib.import_module(module_path)
        print(f'Loaded plugin: {module_path}')

    # Compute ida_mat parameters (used by ResizeCropFlipRotImage in test mode).
    # These are needed to map pipeline lidar2img back to original resolution.
    ida_resize, ida_crop_w, ida_crop_h = compute_ida_params(cfg.ida_aug_conf)
    print(f'ida params: resize={ida_resize:.4f}, crop=({ida_crop_w}, {ida_crop_h})')

    # ---- Step 2: Build dataset & DataLoader ----
    print('\n' + '=' * 60)
    print('Step 2: Building dataset and test DataLoader')
    print('=' * 60)
    cfg.data.test.ann_file = args.data_pkl
    cfg.data.test.test_mode = True          # test pipeline (no GT loading)
    cfg.data.test.use_valid_flag = True     # camera-only data
    dataset = build_dataset(cfg.data.test)
    print(f'Dataset: {len(dataset)} samples, classes: {dataset.CLASSES}')

    # Scene-ordered indices for streaming inference
    sorted_indices = build_scene_ordered_indices(dataset)
    if args.max_frames > 0:
        sorted_indices = sorted_indices[:args.max_frames]

    unique_scenes = len(set(dataset.data_infos[i]["scene_token"] for i in sorted_indices))
    print(f'Frames: {len(sorted_indices)}, Scenes: {unique_scenes}')

    # Build DataLoader that yields frames in scene order.
    # NOTE: a plain list of dataset indices is itself a valid PyTorch sampler;
    # it yields exactly those indices in order. Do NOT wrap it in
    # SequentialSampler, which ignores the values and simply yields
    # range(len(sorted_indices)) (0, 1, 2, ...). That would desync the model
    # input (dataset[step]) from `data_info = dataset.data_infos[sorted_indices[step]]`
    # used for rendering whenever the pkl is not already in (scene, frame) order,
    # drawing boxes onto the wrong frame, and would also break streaming/temporal
    # memory ordering.
    data_loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sorted_indices,
        num_workers=0,
        collate_fn=lambda x: x,  # keep raw dicts, no collation needed for bs=1
    )

    # Detect number of cameras from first sample
    sample = dataset[0]
    img_metas_dc = sample['img_metas'][0]
    img_metas_data = img_metas_dc.data
    n_cams = len(img_metas_data.get('filename', img_metas_data.get('img_shape', [])))
    print(f'Cameras per frame: {n_cams}')

    # ---- Step 3: Build model & load checkpoint ----
    print('\n' + '=' * 60)
    print('Step 3: Building model and loading checkpoint')
    print('=' * 60)
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    print(f'Checkpoint loaded: {args.checkpoint}')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    model = model.to(args.device)
    model.eval()
    if args.fp16:
        model = model.half()
        print('FP16 mode enabled')

    # ---- Step 4: Running streaming inference + visualization ----
    print('\n' + '=' * 60)
    print('Step 4: Running streaming inference + visualization')
    print('=' * 60)

    print(f'Score threshold: {args.score_thr}')
    print(f'Output dir: {args.out_dir}')

    os.makedirs(args.out_dir, exist_ok=True)
    if args.bev:
        os.makedirs(os.path.join(args.out_dir, 'bev'), exist_ok=True)

    inference_time = 0.0

    for step, batch in enumerate(tqdm(data_loader, desc='Infer+Vis', total=len(sorted_indices))):
        idx = sorted_indices[step]
        data = batch[0]
        data_info = dataset.data_infos[idx]

        # ---- Inference ----
        img_metas, test_kwargs = extract_data_for_simple_test(data, args.device)
        with torch.no_grad():
            start = time.time()
            result = model.simple_test(img_metas, **test_kwargs)
            inference_time += time.time() - start

        # ---- Extract detections ----
        pts_bbox = result[0].get('pts_bbox', {})
        boxes_3d = pts_bbox.get('boxes_3d')
        scores_3d = pts_bbox.get('scores_3d')
        labels_3d = pts_bbox.get('labels_3d')

        if boxes_3d is not None and len(boxes_3d) > 0:
            boxes_np = boxes_3d.tensor.cpu().numpy()
            scores_np = scores_3d.cpu().numpy()
            labels_np = labels_3d.cpu().numpy()
            detections = list(zip(boxes_np, scores_np, labels_np))
        else:
            detections = []

        # ---- Render per camera ----
        # Use pipeline lidar2img (matching what the model was trained with),
        # then invert the ida_mat (resize + crop) to map back to original
        # image resolution for drawing on raw images.
        pipeline_lidar2img = data['lidar2img'][0].data
        if isinstance(pipeline_lidar2img, torch.Tensor):
            pipeline_lidar2img = pipeline_lidar2img.cpu().numpy()
        if pipeline_lidar2img.ndim == 4:
            pipeline_lidar2img = pipeline_lidar2img[0]  # remove batch dim, (N, 4, 4)

        # Invert ida_mat: u_orig = (u_pipe + crop_w) / resize
        # In homogeneous coords: L0' = (L0 + crop_w * L2) / resize
        vis_lidar2img = pipeline_lidar2img.copy()
        for i in range(len(vis_lidar2img)):
            L0, L1, L2 = vis_lidar2img[i, 0], vis_lidar2img[i, 1], vis_lidar2img[i, 2]
            vis_lidar2img[i, 0] = (L0 + ida_crop_w * L2) / ida_resize
            vis_lidar2img[i, 1] = (L1 + ida_crop_h * L2) / ida_resize

        cam_items = list(data_info['cams'].items())
        for cam_idx, (cam_name, cam_info) in enumerate(cam_items):
            img_path = cam_info['data_path']
            if not os.path.exists(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue

            lidar2img = vis_lidar2img[cam_idx]

            if detections:
                img = draw_detections_on_image(img, detections, lidar2img,
                                               dataset.CLASSES, args.score_thr,
                                               args.line_width, args.font_scale)

            # Overlay: scene / frame / cam
            scene = data_info['scene_token']
            frame_idx = data_info.get('frame_idx', step)
            cv2.putText(img, f'scene: {scene}  frame: {frame_idx}  cam: {cam_name}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Save
            scene_dir = os.path.join(args.out_dir, scene.replace('/', '_'))
            os.makedirs(scene_dir, exist_ok=True)
            out_name = f'frame_{frame_idx:06d}_{cam_name}.jpg'
            cv2.imwrite(os.path.join(scene_dir, out_name), img)

        # ---- Bird's eye view ----
        if args.bev and detections:
            bev_img = draw_bev(detections, dataset.CLASSES, args.score_thr)
            scene_dir = os.path.join(args.out_dir, 'bev', data_info['scene_token'].replace('/', '_'))
            os.makedirs(scene_dir, exist_ok=True)
            out_name = f'bev_frame_{data_info.get("frame_idx", step):06d}.jpg'
            cv2.imwrite(os.path.join(scene_dir, out_name), bev_img)

        # Progress
        if (step + 1) % 1000 == 0:
            avg_ms = inference_time / (step + 1) * 1000
            tqdm.write(f'  [{step+1}/{len(sorted_indices)}] '
                       f'avg: {avg_ms:.1f}ms/frame, fps: {1000/avg_ms:.1f}')

    avg_ms = inference_time / len(sorted_indices) * 1000
    print(f'\nDone!')
    print(f'  Total time: {inference_time:.1f}s')
    print(f'  Avg per frame: {avg_ms:.1f}ms  (FPS: {1000/avg_ms:.1f})')
    print(f'  Output: {args.out_dir}')


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('fork', force=True)
    main()
