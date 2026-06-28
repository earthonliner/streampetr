# Copyright (c) OpenMMLab. All rights reserved.
# Convert qirui LMDB data to StreamPETR-compatible pkl format.
import argparse
import pickle
import os
from os import path as osp
from collections import defaultdict

import lmdb
import mmcv
import numpy as np


# Qirui category names — keep as-is; update class_names in config to match.
QIRUI_CLASSES = ('small_car', 'big_car', 'pedestrian', 'general_object')

# Number of cameras in qirui data.
QIRUI_CAM_NAMES = ['FRONT', 'FRONT_30']


def read_lmdb_entries(lmdb_path):
    """Read all entries from the LMDB, returning a dict keyed by int index."""
    env = lmdb.open(lmdb_path, readonly=True, lock=False)
    entries = {}
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            key_str = key.decode() if isinstance(key, bytes) else key
            if key_str == '__len__':
                continue
            try:
                data = pickle.loads(value)
            except Exception:
                # Some entries may use older pickle protocol
                data = pickle.loads(value, encoding='latin1')
            entries[int(key_str)] = data
        cursor.close()
    env.close()
    return entries


def convert_entry(raw, frame_idx, prev_token, next_token):
    """Convert a single LMDB entry to StreamPETR-compatible info dict."""
    N = len(raw['gt_boxes'])

    # ---- gt_velocity: LMDB stores 0 (int), need ndarray (N, 2) ----
    gt_velocity = np.zeros((N, 2), dtype=np.float32)

    # ---- num_lidar_pts / num_radar_pts: LMDB stores 0 (int), need ndarray ----
    num_lidar_pts = np.zeros(N, dtype=np.int32)
    num_radar_pts = np.zeros(N, dtype=np.int32)

    # ---- valid_flag: keep as-is (already ndarray) ----
    valid_flag = raw['valid_flag']
    if not isinstance(valid_flag, np.ndarray):
        valid_flag = np.ones(N, dtype=bool)

    # ---- gt_boxes: LMDB stores (N, 9) [x,y,z,l,w,h,rot,0,0].
    #      StreamPETR expects (N, 7) [x,y,z,l,w,h,rot] + separate (N,2) velocity.
    gt_boxes = raw['gt_boxes'][:, :7].copy()

    # ---- gt_names: keep as-is ----
    gt_names = raw['gt_names']

    # ---- sweeps: add dummy entries for non-first frames so that
    #      _set_sequence_group_flag in the dataset class can detect scene
    #      boundaries (it uses len(sweeps)==0 for new sequences).
    if frame_idx == 0:
        sweeps = []
    else:
        # Put a dummy sweep entry to signal this is NOT a sequence start
        sweeps = [dict(
            data_path='',
            type='lidar',
            sample_data_token='',
            sensor2ego_translation=[0., 0., 0.],
            sensor2ego_rotation=[1., 0., 0., 0.],
            ego2global_translation=raw['ego2global_translation'],
            ego2global_rotation=raw['ego2global_rotation'],
            timestamp=raw['timestamp'],
        )]

    # ---- empty 2D annotations ----
    empty_bboxes2d = np.zeros((0, 4), dtype=np.float32)
    empty_labels2d = np.zeros(0, dtype=np.int64)
    empty_centers2d = np.zeros((0, 2), dtype=np.float32)
    empty_depths = np.zeros(0, dtype=np.float32)
    empty_bboxes_ignore = np.zeros((0, 4), dtype=np.float32)

    num_cams = len(raw['cams'])
    bboxes2d = [empty_bboxes2d.copy() for _ in range(num_cams)]
    labels2d = [empty_labels2d.copy() for _ in range(num_cams)]
    centers2d = [empty_centers2d.copy() for _ in range(num_cams)]
    depths = [empty_depths.copy() for _ in range(num_cams)]
    bboxes_ignore = [empty_bboxes_ignore.copy() for _ in range(num_cams)]
    bboxes3d_cams = [np.zeros((0, 6), dtype=np.float32) for _ in range(num_cams)]
    visibilities = [[] for _ in range(num_cams)]

    # ---- Build cam info dict ----
    cams = {}
    for cam_name in QIRUI_CAM_NAMES:
        if cam_name not in raw['cams']:
            continue
        cam_raw = raw['cams'][cam_name]
        # Convert numpy arrays to lists for pkl serialization
        sensor2lidar_r = cam_raw.get('sensor2lidar_rotation')
        sensor2lidar_t = cam_raw.get('sensor2lidar_translation')
        cam_intrinsic = cam_raw.get('cam_intrinsic')

        cam_info = dict(
            data_path=cam_raw['data_path'],
            sensor2lidar_rotation=sensor2lidar_r,
            sensor2lidar_translation=sensor2lidar_t,
            sensor2ego_rotation=cam_raw.get('sensor2ego_rotation', raw['lidar2ego_rotation']),
            sensor2ego_translation=cam_raw.get('sensor2ego_translation', raw['lidar2ego_translation']),
            ego2global_rotation=cam_raw.get('ego2global_rotation', raw['ego2global_rotation']),
            ego2global_translation=cam_raw.get('ego2global_translation', raw['ego2global_translation']),
            cam_intrinsic=cam_intrinsic,
            sample_data_token=str(raw['token']),
            timestamp=raw['timestamp'],
            type=cam_name,
        )
        cams[cam_name] = cam_info

    info = dict(
        lidar_path=raw['lidar_path'],
        token=str(raw['token']),
        prev=prev_token,
        next=next_token,
        sweeps=sweeps,
        frame_idx=frame_idx,
        cams=cams,
        scene_token=raw['scene_token'],
        lidar2ego_translation=raw['lidar2ego_translation'],
        lidar2ego_rotation=raw['lidar2ego_rotation'],
        ego2global_translation=raw['ego2global_translation'],
        ego2global_rotation=raw['ego2global_rotation'],
        timestamp=raw['timestamp'],
        gt_boxes=gt_boxes,
        gt_names=gt_names,
        gt_velocity=gt_velocity,
        num_lidar_pts=num_lidar_pts,
        num_radar_pts=num_radar_pts,
        valid_flag=valid_flag,
        bboxes2d=bboxes2d,
        bboxes3d_cams=bboxes3d_cams,
        labels2d=labels2d,
        centers2d=centers2d,
        depths=depths,
        bboxes_ignore=bboxes_ignore,
        visibilities=visibilities,
    )
    return info


def split_train_val(scene_names, val_ratio=0.2):
    """Split scenes into train and val sets."""
    np.random.seed(42)
    scenes = sorted(scene_names)
    np.random.shuffle(scenes)
    n_val = max(1, int(len(scenes) * val_ratio))
    val_scenes = set(scenes[:n_val])
    train_scenes = set(scenes[n_val:])
    return train_scenes, val_scenes


def create_qirui_infos(lmdb_path, out_dir, info_prefix, val_ratio=0.2):
    """Main function: read LMDB, convert, split, and save pkl files."""
    print(f'Reading LMDB from: {lmdb_path}')
    entries = read_lmdb_entries(lmdb_path)
    sorted_indices = sorted(entries.keys())
    print(f'Total entries: {len(sorted_indices)}')

    # Group entries by scene_token, preserving temporal order within each scene
    scene_entries = defaultdict(list)
    for idx in sorted_indices:
        entry = entries[idx]
        scene_entries[entry['scene_token']].append((idx, entry))

    print(f'Total scenes: {len(scene_entries)}')

    # Split train/val at scene level
    train_scenes, val_scenes = split_train_val(list(scene_entries.keys()), val_ratio)
    print(f'Train scenes: {len(train_scenes)}, Val scenes: {len(val_scenes)}')

    # Build mapping from entry token -> prev/next tokens
    # LMDB stores prev/next as lists; we use the first prev's timestamp as token
    # for prev/next string fields.
    token_to_prev = {}
    token_to_next = {}
    for idx in sorted_indices:
        entry = entries[idx]
        token = str(entry['token'])
        prev_list = entry.get('prev', [])
        next_list = entry.get('next', [])
        token_to_prev[token] = str(prev_list[0]['timestamp']) if prev_list else ''
        token_to_next[token] = str(next_list[0]['timestamp']) if next_list else ''

    train_infos = []
    val_infos = []

    for scene_name in sorted(scene_entries.keys()):
        is_train = scene_name in train_scenes
        scene_data = scene_entries[scene_name]

        # Sort by token (timestamp) within scene
        scene_data.sort(key=lambda x: x[1]['timestamp'])

        for frame_idx, (key, entry) in enumerate(scene_data):
            token = str(entry['token'])
            info = convert_entry(
                entry,
                frame_idx=frame_idx,
                prev_token=token_to_prev[token],
                next_token=token_to_next[token],
            )
            if is_train:
                train_infos.append(info)
            else:
                val_infos.append(info)

    print(f'Train samples: {len(train_infos)}, Val samples: {len(val_infos)}')

    metadata = dict(version='qirui')
    os.makedirs(out_dir, exist_ok=True)

    # Save train pkl
    train_data = dict(infos=train_infos, metadata=metadata)
    train_path = osp.join(out_dir, f'{info_prefix}_temporal_infos_train.pkl')
    mmcv.dump(train_data, train_path)
    print(f'Saved train info to: {train_path}')

    # Save val pkl
    val_data = dict(infos=val_infos, metadata=metadata)
    val_path = osp.join(out_dir, f'{info_prefix}_temporal_infos_val.pkl')
    mmcv.dump(val_data, val_path)
    print(f'Saved val info to: {val_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert qirui LMDB to StreamPETR format')
    parser.add_argument('--lmdb-path', type=str, required=True,
                        help='Path to the LMDB dataset directory')
    parser.add_argument('--out-dir', type=str, required=True,
                        help='Output directory for the pkl files')
    parser.add_argument('--extra-tag', type=str, default='qirui',
                        help='Prefix tag for info pkl files')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                        help='Fraction of scenes to use as validation')
    args = parser.parse_args()

    create_qirui_infos(
        lmdb_path=args.lmdb_path,
        out_dir=args.out_dir,
        info_prefix=args.extra_tag,
        val_ratio=args.val_ratio,
    )
