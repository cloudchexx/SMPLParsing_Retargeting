from __future__ import annotations
import logging
from pathlib import Path
from typing import List, Tuple, Dict, TypedDict
import yaml

"""定义 NoneType 类型"""
NoneType = type(None)

class RetargetConfig():
    """
    动画重定向配置类
    负责加载、验证源数据(SMPL等)到角色骨骼重定向的各项配置参数
    """

    class ProjectionBodypartGroup(TypedDict):
        """
        源数据投影身体部位组配置项
        - source_joint_names: 该组包含的源数据关节名称列表
        - method: 投影计算方法（pca/frontal/sagittal）
        - name: 组名称
        """
        source_joint_names: List[str]
        method: str
        name: str

    class CharBodypartGroup(TypedDict):
        """
        角色身体部位组配置项
        - depth_drivers: 驱动该部位深度计算的源数据关节名称列表
        - char_joints: 该组包含的角色关节名称列表
        """
        depth_drivers: List[str]
        char_joints: List[str]

    class CharRootOffset(TypedDict):
        """
        角色与源根节点偏移量配置项
        - projection_group_for_offset: 用于计算偏移的投影身体部位组名称
        - source_joints: 用于计算偏移的源关节名称二维列表
        - char_joints: 对应的角色关节名称二维列表
        """
        projection_group_for_offset: str
        source_joints: List[List[str]]
        char_joints: List[List[str]]

    def __init__(self, retarget_cfg_fn: str) -> None:
        retarget_cfg_p = Path(retarget_cfg_fn).absolute()

        try:
            assert retarget_cfg_p.exists(), f'配置文件不存在: {retarget_cfg_p}'
        except AssertionError as e:
            msg = f'配置文件路径错误: {e}'
            logging.critical(msg)
            raise FileNotFoundError(msg) from e

        with open(str(retarget_cfg_p), 'r', encoding='utf-8') as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)

        # 1. 角色起始位置
        try:
            self.char_start_loc = [float(x) for x in cfg['char_starting_location']]
            assert len(self.char_start_loc) == 3
        except Exception as e:
            raise ValueError(f'验证角色起始位置失败: {e}') from e

        # 2. 投影身体部位组
        self.projection_bodypart_groups: List[RetargetConfig.ProjectionBodypartGroup]
        try:
            self.projection_bodypart_groups = cfg['projection_bodypart_groups']
            for idx, group in enumerate(self.projection_bodypart_groups):
                assert group['method'] in ['pca', 'sagittal', 'frontal'], f'第{idx}组 method 错误'
                assert len(group['source_joint_names']) > 0, f'第{idx}组 source_joint_names 为空'
        except Exception as e:
            raise ValueError(f'验证投影身体部位组失败: {e}') from e

        # 3. 角色身体部位组
        self.char_bodypart_groups: List[RetargetConfig.CharBodypartGroup]
        try:
            self.char_bodypart_groups = cfg['char_bodypart_groups']
            for idx, group in enumerate(self.char_bodypart_groups):
                assert len(group['depth_drivers']) > 0, f'第{idx}组 depth_drivers 为空'
                assert len(group['char_joints']) > 0, f'第{idx}组 char_joints 为空'
        except Exception as e:
            raise ValueError(f'验证角色身体部位组失败: {e}') from e

        # 4. 根节点偏移配置
        self.char_root_offset: RetargetConfig.CharRootOffset
        try:
            self.char_root_offset = cfg['char_root_offset']
            assert 'projection_group_for_offset' in self.char_root_offset
            assert len(self.char_root_offset['source_joints']) == len(self.char_root_offset['char_joints'])
        except Exception as e:
            raise ValueError(f'验证根节点偏移配置失败: {e}') from e

        # 5. 关节映射关系
        self.char_joint_mapping: Dict[str, Tuple[str, str]]
        try:
            self.char_joint_mapping = {}
            raw_mapping = cfg['char_joint_mapping']
            for key, val in raw_mapping.items():
                self.char_joint_mapping[key] = tuple(val)
                assert len(val) == 2, f'映射值必须包含2个源关节名: {key}'
        except Exception as e:
            raise ValueError(f'验证关节映射关系失败: {e}') from e

        # 6. 运行时检查
        self.char_runtime_checks: List[List[str]] = cfg.get('char_runtime_checks', [])

    def validate_joint_names(self, char_names: List[str], source_names: List[str]) -> None:
        """验证配置中的关节名是否存在于数据中"""
        char_clean = set(n.strip() for n in char_names)
        source_clean = set(n.strip() for n in source_names)

        # 验证投影组
        for group in self.projection_bodypart_groups:
            for name in group['source_joint_names']:
                assert name.strip() in source_clean, f"源关节不存在: {name}"

        # 验证深度驱动
        for group in self.char_bodypart_groups:
            for name in group['depth_drivers']:
                assert name.strip() in source_clean, f"深度驱动关节不存在: {name}"
            for name in group['char_joints']:
                assert name.strip() in char_clean, f"角色关节不存在: {name}"

        # 验证映射
        for char_j, (src_prox, src_dist) in self.char_joint_mapping.items():
            assert char_j.strip() in char_clean, f"映射键(角色)不存在: {char_j}"
            assert src_prox.strip() in source_clean, f"映射源近端关节不存在: {src_prox}"
            assert src_dist.strip() in source_clean, f"映射源远端关节不存在: {src_dist}"
