# BVH/smpl.py
import numpy as np
from pathlib import Path
from typing import Optional, Union, Dict

class SMPL:
    """
    SMPL 模型解析类

    支持三种输入方式：
    - npy_path: str - .npy 文件路径
    - motion_data: np.ndarray - 直接传入 motion 数组
    - motion_dict: dict - 包含 'motion' 键的字典 (MDM generate() 的返回格式)
    """

    # SMPL 标准 24 关节名称列表
    # 这些是 .npy 数据中对应的实际顺序
    JOINT_NAMES = [
        "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
        "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar",
        "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
        "L_Wrist", "R_Wrist", "L_Hand", "R_Hand"
    ]

    def __init__(
        self,
        npy_path_or_data: Union[str, np.ndarray, Dict],
        sample_idx: int = 0,
        rep_idx: int = 0
    ):
        """
        初始化 SMPL 解析器

        Args:
            npy_path_or_data:
                - str: .npy 文件路径
                - np.ndarray: motion 数组，shape 为 (njoints, nfeats, nframes) 或 (1, njoints, nfeats, nframes)
                - dict: 包含 'motion' 键的字典，如 MDM generate() 的返回格式
            sample_idx: 样本索引（文件输入时使用）
            rep_idx: 表示索引（文件输入时使用）
        """
        if isinstance(npy_path_or_data, dict):
            if 'motion' not in npy_path_or_data:
                raise ValueError("Dict input must contain 'motion' key")
            raw_data = npy_path_or_data
            self.npy_path = None
        elif isinstance(npy_path_or_data, np.ndarray):
            motion_array = npy_path_or_data
            if motion_array.ndim == 3:
                motion_array = motion_array[np.newaxis, ...]
            raw_data = {'motion': motion_array}
            self.npy_path = None
        else:
            self.npy_path = Path(npy_path_or_data)
            raw_data = np.load(self.npy_path, allow_pickle=True)[None][0]

        self.sample_idx = sample_idx
        self.rep_idx = rep_idx

        self.motions = raw_data['motion']
        self.bs, self.njoints, self.nfeats, self.nframes = self.motions.shape

        self.absl_idx = self.rep_idx * 3 + self.sample_idx
        self.joint_positions = self.motions[self.absl_idx, :, :3, :].transpose(2, 0, 1)

        self.frame_time = 1.0 / 30.0

        if self.njoints < 24:
            print(f"检测到 SMPL 数据关节数为 {self.njoints}，注意关节索引越界风险。")

    def get_joint_index(self, name: str) -> int:
        """
        直接获取 SMPL 标准关节索引
        """
        # 去除首尾空格，防止 yaml 配置手误
        clean_name = name.strip()

        if clean_name in self.JOINT_NAMES:
            idx = self.JOINT_NAMES.index(clean_name)
            if idx < self.njoints:
                return idx
            else:
                # 比如请求 L_Hand (index 22)，但数据只有 22 个关节 (0-21)
                return -1

        return -1
