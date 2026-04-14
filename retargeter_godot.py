"""retargeter_godot.py

面向 Godot Skeleton2D/Bone2D 的导出版本（Cython 优化版本）。

目标：
1) 动作 JSON 不仅用于 matplotlib 可视化，更用于 Godot 里直接驱动 Bone2D。
2) 保持与现有 boxing.json 同一套『标准 2D 骨骼』(char_skeleton_nodes.json) 对齐。
3) 输出的 orients 依然是『节点驱动其主子骨骼的方向角』(而不是节点的局部旋转)。
   在 Godot 运行时根据角色 char_cfg 的 Rest Pose 计算每个骨骼需要的 local rotation。

与 retargeter.py 的主要区别：
- 明确 2D 轴：screen_x / screen_y (screen_y 为向下的 2D 坐标)；
- root 轨迹默认输出为 *向下为正* 的 2D 位移；
- root 位移可按身体尺度归一化，方便跨角色复用(不同纹理尺寸/骨骼长度)。
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import numpy.typing as npt
from sklearn.decomposition import PCA

from config import RetargetConfig
from smpl import SMPL

# 导入 Cython 模块
try:
    from retargeter_utils_cython import normalize_and_align_coordinates_cython, compute_accumulated_root_motion_cython
    print("Cython 模块已加载，使用 Cython 优化版本")
except ImportError as e:
    raise ImportError(
        "无法导入 Cython 模块。请确保已编译 Cython 模块：\n"
        "  python setup.py build_ext --inplace\n"
        f"错误信息: {e}"
    )


# 全局轴定义 (SMPL 坐标: X/Z 水平，Y 向上)
X_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float32)


class RetargeterGodot:
    """SMPL -> 标准 2D JSON (Godot 友好) - Cython 优化版本"""

    def __init__(
        self,
        smpl_data: SMPL,
        retarget_cfg: RetargetConfig,
        *,
        root_unit: str = "normalized",
        root_norm_joints: Tuple[str, str] = ("Pelvis", "Neck"),
        include_depths: bool = True,
    ) -> None:
        self.smpl = smpl_data
        self.cfg = retarget_cfg

        # 1) 原始源数据 (Frames, Joints, 3)
        self.raw_positions = self.smpl.joint_positions.astype(np.float32)
        self.frame_count = self.raw_positions.shape[0]

        # 2) 坐标标准化与对齐 (root 归零 + 朝向对齐) - Cython 版本
        self._normalize_and_align_coordinates()

        # 3) root 归一化尺度
        self.root_unit = root_unit
        self.root_norm_joints = root_norm_joints
        self.root_scale = self._compute_root_scale(root_norm_joints)

        # 4) 初始化投影平面
        self.group_to_plane: Dict[str, npt.NDArray] = {}
        self.joint_to_plane: Dict[str, npt.NDArray] = {}
        self._setup_projection_planes()

        # 5) 深度信息
        self.include_depths = include_depths
        self.joint_depths: Dict[str, npt.NDArray] = self._compute_depths() if include_depths else {}

        # 6) 关节方向角
        self.char_orientations: Dict[str, npt.NDArray] = {}

        # 7) 根节点 2D 轨迹 - Cython 版本
        self.retargeted_root_positions = np.zeros([self.frame_count, 2], dtype=np.float32)
        offset_group = retarget_cfg.char_root_offset["projection_group_for_offset"]
        self._compute_accumulated_root_motion(offset_group)

    # -------------------------
    # 预处理：对齐朝向 (Cython)
    # -------------------------
    def _normalize_and_align_coordinates(self) -> None:
        """标准化：Root 归零，旋转使骨骼朝向 +X (Cython 优化版本)"""
        idx_root = self.smpl.get_joint_index("Pelvis")
        idx_l_hip = self.smpl.get_joint_index("L_Hip")
        idx_r_hip = self.smpl.get_joint_index("R_Hip")
        idx_spine = self.smpl.get_joint_index("Spine1")

        if idx_root == -1 or idx_l_hip == -1 or idx_r_hip == -1:
            raise ValueError(
                "无法找到关键关节 (Pelvis, L_Hip, R_Hip) 用于坐标对齐，请检查数据或命名。"
            )

        # 使用 Cython 优化函数
        self.joint_positions, self.fwd_vectors, self.source_root_positions = normalize_and_align_coordinates_cython(
            self.raw_positions, idx_root, idx_l_hip, idx_r_hip, idx_spine
        )

    # -------------------------
    # 投影平面
    # -------------------------
    def _setup_projection_planes(self) -> None:
        for group in self.cfg.projection_bodypart_groups:
            name = group["name"]
            joint_names = group["source_joint_names"]
            method = group["method"]

            indices = [self.smpl.get_joint_index(n) for n in joint_names]
            indices = [i for i in indices if i != -1]
            if not indices:
                continue

            normal = self._determine_plane_normal(indices, method)
            self.group_to_plane[name] = normal
            for jn in joint_names:
                self.joint_to_plane[jn] = normal

    def _determine_plane_normal(self, indices: List[int], method: str) -> npt.NDArray:
        if method == "frontal":
            return X_AXIS
        if method == "sagittal":
            return Z_AXIS
        if method == "pca":
            points = self.joint_positions[:, indices, :].reshape(-1, 3)
            pca = PCA(n_components=3)
            pca.fit(points)
            pc3 = pca.components_[2]
            return X_AXIS if abs(np.dot(X_AXIS, pc3)) > abs(np.dot(Z_AXIS, pc3)) else Z_AXIS
        return X_AXIS

    # -------------------------
    # 深度
    # -------------------------
    def _compute_depths(self) -> Dict[str, npt.NDArray]:
        depths: Dict[str, npt.NDArray] = {}
        for name in self.smpl.JOINT_NAMES:
            idx = self.smpl.get_joint_index(name)
            if idx == -1 or name not in self.joint_to_plane:
                continue

            xyz = self.joint_positions[:, idx, :]
            normal = self.joint_to_plane[name]
            if np.array_equal(normal, X_AXIS):
                depths[name] = xyz[:, 0]
            elif np.array_equal(normal, Z_AXIS):
                depths[name] = xyz[:, 2]
        return depths

    # -------------------------
    # Root motion (2D) - Cython
    # -------------------------
    def _compute_root_scale(self, norm_joints: Tuple[str, str]) -> float:
        """计算 root 位移归一化尺度(默认 Pelvis->Neck 平均长度)。"""
        j0, j1 = norm_joints
        i0 = self.smpl.get_joint_index(j0)
        i1 = self.smpl.get_joint_index(j1)
        if i0 == -1 or i1 == -1:
            return 1.0

        v = self.raw_positions[:, i1, :] - self.raw_positions[:, i0, :]
        lens = np.linalg.norm(v, axis=1)
        scale = float(np.mean(lens))
        return scale if scale > 1e-6 else 1.0

    def _compute_accumulated_root_motion(self, group_name: str) -> None:
        """把 SMPL root 位移投影到 2D (Cython 优化版本)。

        约定：
        - 2D 的 +Y 是『向下』(用于直接加到贴图像素坐标)。
        - 2D 的 +X 是『屏幕向右』。

        这里的 X 方向符号与 compute_orientations 保持一致：
        - frontal 组：屏幕 X 对应 SMPL 的 +Z
        - sagittal 组：屏幕 X 对应 SMPL 的 -X
        """
        if group_name not in self.group_to_plane:
            return

        plane = self.group_to_plane[group_name]

        # 使用 Cython 优化函数
        self.retargeted_root_positions = compute_accumulated_root_motion_cython(
            self.source_root_positions,
            self.fwd_vectors,
            plane,
            self.root_unit == "normalized",
            self.root_scale
        )

    # -------------------------
    # Bone directions (2D)
    # -------------------------
    def compute_orientations(self, prox_name: str, dist_name: str, output_label: str) -> None:
        """计算『prox -> dist』这根骨骼在 2D 平面中的方向角。

        输出角度约定：
        - 0 度 = 向上
        - 顺时针增加
        - 单位：deg

        注意：为了让不同投影平面下的视觉左右一致，这里对 screen_x 做了固定符号：
        - frontal(YZ): screen_x = +Z
        - sagittal(XY): screen_x = -X
        """
        p_idx = self.smpl.get_joint_index(prox_name)
        d_idx = self.smpl.get_joint_index(dist_name)
        if p_idx == -1 or d_idx == -1:
            return

        bone_vec = self.joint_positions[:, d_idx, :] - self.joint_positions[:, p_idx, :]

        normal = self.joint_to_plane.get(dist_name, self.joint_to_plane.get(prox_name))
        if normal is None:
            return

        if np.array_equal(normal, X_AXIS):
            screen_x = bone_vec[:, 2]
            screen_y = bone_vec[:, 1]
        elif np.array_equal(normal, Z_AXIS):
            screen_x = -bone_vec[:, 0]
            screen_y = bone_vec[:, 1]
        else:
            return

        angles = np.degrees(np.arctan2(screen_x, screen_y)) % 360.0
        self.char_orientations[output_label] = angles.astype(np.float32)

    # -------------------------
    # Export
    # -------------------------
    def export_to_json(self, output_path: str, *, include_meta: bool = True) -> None:
        output_data: Dict[str, object] = {"frames": []}

        if include_meta:
            output_data["meta"] = {
                "schema": "smpl2d_godot_v1",
                "fps": round(1.0 / float(self.smpl.frame_time), 6),
                "frame_time": float(self.smpl.frame_time),
                "angle": {
                    "unit": "deg",
                    "zero": "up",
                    "positive": "clockwise",
                },
                "root": {
                    "unit": self.root_unit,
                    "norm_joints": list(self.root_norm_joints),
                    "norm_scale": float(self.root_scale),
                    "axes": {"x": "+right", "y": "+down"},
                },
                "projection_bodypart_groups": self.cfg.projection_bodypart_groups,
                "char_joint_mapping": {k: list(v) for k, v in self.cfg.char_joint_mapping.items()},
            }

        frames_out: List[Dict[str, object]] = []
        for i in range(self.frame_count):
            frame_entry: Dict[str, object] = {
                "idx": i,
                "time": round(i * self.smpl.frame_time, 6),
                "orients": {k: round(float(v[i]), 2) for k, v in self.char_orientations.items()},
                "root": [
                    round(float(self.retargeted_root_positions[i, 0]), 6),
                    round(float(self.retargeted_root_positions[i, 1]), 6),
                    0.0,
                ],
            }
            if self.include_depths:
                frame_entry["depths"] = {k: round(float(v[i]), 6) for k, v in self.joint_depths.items()}
            frames_out.append(frame_entry)

        output_data["frames"] = frames_out

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, separators=(",", ":"))

    def to_dict(self, include_meta: bool = True) -> Dict[str, object]:
        output_data: Dict[str, object] = {"frames": []}

        if include_meta:
            output_data["meta"] = {
                "schema": "smpl2d_godot_v1",
                "fps": round(1.0 / float(self.smpl.frame_time), 6),
                "frame_time": float(self.smpl.frame_time),
                "angle": {
                    "unit": "deg",
                    "zero": "up",
                    "positive": "clockwise",
                },
                "root": {
                    "unit": self.root_unit,
                    "norm_joints": list(self.root_norm_joints),
                    "norm_scale": float(self.root_scale),
                    "axes": {"x": "+right", "y": "+down"},
                },
                "projection_bodypart_groups": self.cfg.projection_bodypart_groups,
                "char_joint_mapping": {k: list(v) for k, v in self.cfg.char_joint_mapping.items()},
            }

        frames_out: List[Dict[str, object]] = []
        for i in range(self.frame_count):
            frame_entry: Dict[str, object] = {
                "idx": i,
                "time": round(i * self.smpl.frame_time, 6),
                "orients": {k: round(float(v[i]), 2) for k, v in self.char_orientations.items()},
                "root": [
                    round(float(self.retargeted_root_positions[i, 0]), 6),
                    round(float(self.retargeted_root_positions[i, 1]), 6),
                    0.0,
                ],
            }
            if self.include_depths:
                frame_entry["depths"] = {k: round(float(v[i]), 6) for k, v in self.joint_depths.items()}
            frames_out.append(frame_entry)

        output_data["frames"] = frames_out

        return output_data
