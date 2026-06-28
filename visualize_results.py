"""
Visualize StreamPETR inference results by projecting 3D boxes onto camera images.

Usage:
    python visualize_results.py --result-pkl inference_results.pkl
    python visualize_results.py --result-pkl inference_results.pkl --max-frames 50
    python visualize_results.py --result-pkl inference_results.pkl --score-thr 0.3 --bev
"""
import argparse
import os
import sys
import pickle
import numpy as np
import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Register plugins so we can rebuild the dataset
import importlib
from mmcv import Config
from mmdet3d.datasets import build_dataset


# 10-class color palette (BGR for OpenCV)
CLASS_COLORS = {
    'car': (0, 128, 255),
    'truck': (0, 200, 100),
    'construction_vehicle': (255, 150, 0),
    'bus': (0, 200, 200),
    'trailer': (200, 100, 0),
    'barrier': (128, 128, 128),
    'motorcycle': (200, 0, 200),
    'bicycle': (100, 200, 0),
    'pedestrian': (0, 100, 255),
    'traffic_cone': (100, 100, 255),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-pkl', type=str, required=True,
                        help='Path to inference results pickle')
    parser.add_argument('--data-pkl', type=str,
                        default='/data1/ziyi/qirui_train/qirui_temporal_infos_val.pkl')
    parser.add_argument('--config', type=str,
                        default='projects/configs/StreamPETR/stream_petr_r50_flash_704_bs2_seq_90e.py')
    parser.add_argument('--out-dir', type=str, default='./vis_output',
                        help='Output directory for visualization images')
    parser.add_argument('--max-frames', type=int, default=50,
                        help='Max frames to visualize')
    parser.add_argument('--score-thr', type=float, default=0.25,
                        help='Score threshold for displaying detections')
    parser.add_argument('--bev', action='store_true',
                        help='Also generate bird\'s eye view visualizations')
    parser.add_argument('--line-width', type=int, default=2)
    parser.add_argument('--font-scale', type=float, default=0.5)
    args = parser.parse_args()
    return args


def build_dataset_from_pkl(data_pkl, config_path):
    """Build the dataset object from the data pickle and config."""
    cfg = Config.fromfile(config_path)

    if hasattr(cfg, 'plugin') and cfg.plugin:
        plugin_dir = cfg.plugin_dir
        parts = os.path.dirname(plugin_dir).split('/')
        module_path = parts[0]
        for m in parts[1:]:
            module_path = module_path + '.' + m
        importlib.import_module(module_path)

    cfg.data.test.ann_file = data_pkl
    dataset = build_dataset(cfg.data.test)
    return dataset


def get_3d_box_corners(box):
    """Convert 3D box [x,y,z,w,l,h,yaw,...] to 8 corners in LiDAR frame.

    Matches mmdet3d LiDARInstance3DBoxes convention: dims=[w,l,h] along x,y,z.
    """
    x, y, z, w, l, h, yaw = box[:7]
    corners_norm = np.array([
        [-0.5, -0.5, -0.5],  # 0: rear-right-bottom
        [-0.5, -0.5,  0.5],  # 1: rear-right-top
        [-0.5,  0.5,  0.5],  # 2: rear-left-top
        [-0.5,  0.5, -0.5],  # 3: rear-left-bottom
        [ 0.5, -0.5, -0.5],  # 4: front-right-bottom
        [ 0.5, -0.5,  0.5],  # 5: front-right-top
        [ 0.5,  0.5,  0.5],  # 6: front-left-top
        [ 0.5,  0.5, -0.5],  # 7: front-left-bottom
    ], dtype=np.float32)
    corners = corners_norm * np.array([w, l, h], dtype=np.float32)
    cos_a, sin_a = np.cos(yaw), np.sin(yaw)
    rot = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=np.float32)
    corners = corners @ rot.T + np.array([x, y, z], dtype=np.float32)
    return corners


def project_point_to_image(point, lidar2img):
    """Project a 3D point in LiDAR coordinates to image pixel coordinates."""
    p_homo = np.append(point, 1.0)
    p_cam = lidar2img @ p_homo  # homogeneous camera coordinates
    if p_cam[2] <= 0:
        return None
    return np.array([p_cam[0] / p_cam[2], p_cam[1] / p_cam[2]])


def project_box_to_image(box_3d, lidar2img):
    """
    Project a 3D box to a 2D bounding box on the image.

    Returns:
        (x1, y1, x2, y2) or None if box is behind camera
    """
    corners_3d = get_3d_box_corners(box_3d)
    pts_2d = []
    for corner in corners_3d:
        pt = project_point_to_image(corner, lidar2img)
        if pt is not None:
            pts_2d.append(pt)

    if len(pts_2d) < 2:
        return None

    pts_2d = np.array(pts_2d)
    x1, y1 = pts_2d[:, 0].min(), pts_2d[:, 1].min()
    x2, y2 = pts_2d[:, 0].max(), pts_2d[:, 1].max()
    return (int(x1), int(y1), int(x2), int(y2))


def draw_detections_on_image(img, detections, lidar2img, class_names, score_thr, line_width, font_scale):
    """
    Draw 3D detection boxes projected onto a 2D image as wireframe boxes.

    Args:
        img: BGR image (numpy array)
        detections: list of (box_3d, score, label) tuples
        lidar2img: 4x4 lidar-to-image transformation matrix
        class_names: list of class names
        score_thr: minimum score to display
    """
    # 3D box edges defined as pairs of corner indices (mmdet3d order)
    BOX_EDGES = [
        (0, 4), (4, 7), (7, 3), (3, 0),  # bottom face
        (1, 5), (5, 6), (6, 2), (2, 1),  # top face
        (0, 1), (4, 5), (7, 6), (3, 2),  # vertical edges
    ]

    img_h, img_w = img.shape[:2]

    def _clip(pt):
        """Clip a point to image boundaries."""
        return (max(0, min(int(pt[0]), img_w - 1)),
                max(0, min(int(pt[1]), img_h - 1)))

    for box_3d, score, label in detections:
        if score < score_thr:
            continue

        class_name = class_names[int(label)]
        color = CLASS_COLORS.get(class_name, (255, 255, 255))

        # Project all 8 corners to 2D
        corners_3d = get_3d_box_corners(box_3d)
        corners_2d = []
        for corner in corners_3d:
            pt = project_point_to_image(corner, lidar2img)
            if pt is not None:
                corners_2d.append(pt)
            else:
                corners_2d.append(None)

        # Draw wireframe edges
        for i, j in BOX_EDGES:
            p1, p2 = corners_2d[i], corners_2d[j]
            if p1 is not None and p2 is not None:
                p1_c, p2_c = _clip(p1), _clip(p2)
                cv2.line(img, p1_c, p2_c, color, line_width)

        # Compute top-center for label placement
        top_face_corners = [corners_2d[k] for k in [4, 5, 6, 7] if corners_2d[k] is not None]
        if not top_face_corners:
            top_face_corners = [p for p in corners_2d if p is not None]

        if top_face_corners:
            cx = int(np.mean([p[0] for p in top_face_corners]))
            cy = int(np.min([p[1] for p in top_face_corners]))
            cx, cy = _clip((cx, cy))
        else:
            continue

        # Draw label
        label_text = f'{class_name} {score:.2f}'
        (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX,
                                                       font_scale, max(line_width // 2, 1))
        label_y = max(0, cy - 4)
        cv2.rectangle(img, (cx, label_y - text_h - 2), (cx + text_w, label_y), color, -1)
        cv2.putText(img, label_text, (cx, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                    max(line_width // 2, 1), cv2.LINE_AA)

    return img


def draw_bev(detections, class_names, score_thr, range_m=60, img_size=800):
    """
    Draw bird's eye view showing detections and ego vehicle.

    Args:
        detections: list of (box_3d, score, label) tuples
        class_names: list of class names
        score_thr: minimum score to display
        range_m: range in meters (both +x and -x, +y and -y)
        img_size: output image size in pixels
    """
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 240

    scale = img_size / (2 * range_m)

    def to_pixel(x, y):
        """LiDAR x-forward, y-left → BEV image x-right, y-down"""
        px = int(img_size / 2 + y * scale)  # lidar y → image x
        py = int(img_size / 2 - x * scale)  # lidar x → image y (invert)
        return px, py

    # Draw grid
    for i in range(-range_m, range_m + 1, 10):
        # Horizontal lines
        px1, py1 = to_pixel(-range_m, i)
        px2, py2 = to_pixel(range_m, i)
        cv2.line(img, (px1, py1), (px2, py2), (200, 200, 200), 1)
        # Vertical lines
        px1, py1 = to_pixel(i, -range_m)
        px2, py2 = to_pixel(i, range_m)
        cv2.line(img, (px1, py1), (px2, py2), (200, 200, 200), 1)

    # Draw ego vehicle (center, facing right/forward)
    ego_x, ego_y = to_pixel(0, 0)
    ego_size = 8
    cv2.rectangle(img, (ego_x - ego_size // 2, ego_y - ego_size // 2),
                  (ego_x + ego_size // 2, ego_y + ego_size // 2), (0, 0, 255), -1)
    # Forward direction arrow
    arrow_end = to_pixel(3, 0)
    cv2.arrowedLine(img, (ego_x, ego_y), arrow_end, (0, 0, 255), 2, tipLength=0.3)

    for box_3d, score, label in detections:
        if score < score_thr:
            continue

        x, y, z, w, l, h, yaw = box_3d[:7]
        class_name = class_names[int(label)]
        color = CLASS_COLORS.get(class_name, (255, 255, 255))

        # Draw oriented rectangle for BEV
        corners_3d = get_3d_box_corners(box_3d)
        # Take bottom 4 corners (0,1,2,3) for BEV
        bev_corners = []
        for i in range(4):
            px, py = to_pixel(corners_3d[i, 0], corners_3d[i, 1])
            bev_corners.append((px, py))

        # Clip
        pts = np.array(bev_corners, dtype=np.int32)
        cv2.polylines(img, [pts], True, color, 1)
        cv2.fillPoly(img, [pts], color + (40,))  # transparent fill

        # Label at center
        cx, cy = to_pixel(x, y)
        cv2.putText(img, f'{class_name[:4]}', (cx - 10, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, color, 1, cv2.LINE_AA)

    # Axis labels
    cv2.putText(img, 'FRONT ↑', (img_size // 2 - 25, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, f'Range: {range_m}m', (10, img_size - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    return img


def main():
    args = parse_args()

    # Load results
    print(f'Loading results from {args.result_pkl}')
    with open(args.result_pkl, 'rb') as f:
        results = pickle.load(f)
    print(f'Loaded {len(results)} frames of results')

    # Build dataset to get camera info
    print(f'Loading dataset from {args.data_pkl}')
    dataset = build_dataset_from_pkl(args.data_pkl, args.config)
    print(f'Dataset: {len(dataset)} samples, classes: {dataset.CLASSES}')

    # Build scene-ordered indices (same as inference)
    scene_order = []
    for idx in range(len(dataset)):
        info = dataset.data_infos[idx]
        scene_order.append((info['scene_token'], info.get('frame_idx', 0), idx))
    scene_order.sort(key=lambda x: (x[0], x[1]))
    sorted_indices = [item[2] for item in scene_order]

    # Limit frames
    n_frames = min(args.max_frames, len(results), len(sorted_indices))
    sorted_indices = sorted_indices[:n_frames]

    # Create output directories
    os.makedirs(args.out_dir, exist_ok=True)
    if args.bev:
        os.makedirs(os.path.join(args.out_dir, 'bev'), exist_ok=True)

    print(f'\nVisualizing {n_frames} frames (score threshold: {args.score_thr})')
    print(f'Output directory: {args.out_dir}')

    for frame_i, dataset_idx in enumerate(tqdm(sorted_indices, desc='Rendering')):
        data_info = dataset.data_infos[dataset_idx]
        result = results[frame_i]

        # Get detections
        pts_bbox = result.get('pts_bbox', {})
        boxes_3d = pts_bbox.get('boxes_3d')
        scores_3d = pts_bbox.get('scores_3d')
        labels_3d = pts_bbox.get('labels_3d')

        if boxes_3d is None or len(boxes_3d) == 0:
            continue

        boxes_np = boxes_3d.tensor.cpu().numpy()
        scores_np = scores_3d.cpu().numpy()
        labels_np = labels_3d.cpu().numpy()

        detections = list(zip(boxes_np, scores_np, labels_np))

        # Render each camera
        for cam_name, cam_info in data_info['cams'].items():
            img_path = cam_info['data_path']
            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            if img is None:
                continue

            # Get lidar2img matrix for this camera
            cam2lidar_r = np.array(cam_info['sensor2lidar_rotation'], dtype=np.float32)
            cam2lidar_t = np.array(cam_info['sensor2lidar_translation'], dtype=np.float32)
            cam2lidar = np.eye(4, dtype=np.float32)
            cam2lidar[:3, :3] = cam2lidar_r
            cam2lidar[:3, 3] = cam2lidar_t
            lidar2cam = np.linalg.inv(cam2lidar)

            intrinsic = np.array(cam_info['cam_intrinsic'], dtype=np.float32)
            viewpad = np.eye(4, dtype=np.float32)
            viewpad[:3, :3] = intrinsic
            lidar2img = viewpad @ lidar2cam

            # Draw detections
            img = draw_detections_on_image(img, detections, lidar2img,
                                           dataset.CLASSES, args.score_thr,
                                           args.line_width, args.font_scale)

            # Add frame info overlay
            scene = data_info['scene_token']
            frame_idx = data_info.get('frame_idx', frame_i)
            cv2.putText(img, f'scene: {scene}  frame: {frame_idx}  cam: {cam_name}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Save
            scene_dir = os.path.join(args.out_dir, scene.replace('/', '_'))
            os.makedirs(scene_dir, exist_ok=True)
            out_name = f'frame_{frame_idx:06d}_{cam_name}.jpg'
            cv2.imwrite(os.path.join(scene_dir, out_name), img)

        # Bird's eye view
        if args.bev:
            bev_img = draw_bev(detections, dataset.CLASSES, args.score_thr)
            scene_dir = os.path.join(args.out_dir, 'bev', data_info['scene_token'].replace('/', '_'))
            os.makedirs(scene_dir, exist_ok=True)
            out_name = f'bev_frame_{data_info.get("frame_idx", frame_i):06d}.jpg'
            cv2.imwrite(os.path.join(scene_dir, out_name), bev_img)

    print(f'\nDone! Visualizations saved to {args.out_dir}')
    print(f'  - Per-camera images: {args.out_dir}/<scene>/frame_XXXXXX_<CAM>.jpg')
    if args.bev:
        print(f'  - BEV images: {args.out_dir}/bev/<scene>/bev_frame_XXXXXX.jpg')


if __name__ == '__main__':
    main()
