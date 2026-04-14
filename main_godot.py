from __future__ import annotations

from pathlib import Path
from config import RetargetConfig
from retargeter_godot import RetargeterGodot
from smpl import SMPL

"""main_godot.py

将 SMPL .npy 动作数据导出为 Godot Skeleton2D/Bone2D 可直接使用的 2D JSON。

使用 Cython 优化版本，提供高性能处理。
"""

def run_pipeline_process_smpl(
    npy_path: str,
    retarget_cfg: RetargetConfig,
    output_path: str,
    include_depths: bool = True
) -> None:
    """
    运行 SMPL 到 Godot 2D 的转换流程 (Cython 优化版本)

    参数:
        npy_path: SMPL 动作数据文件路径
        retarget_cfg: 重定向配置对象
        output_path: 输出 JSON 文件路径
        include_depths: 是否包含深度信息
    """
    # 创建输出目录
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载 SMPL 数据
    smpl_data = SMPL(npy_path, sample_idx=0, rep_idx=0)

    # 创建重定向器 (Cython 优化版本)
    retargeter = RetargeterGodot(
        smpl_data,
        retarget_cfg,
        include_depths=include_depths
    )

    # 计算所有骨骼的方向角
    for output_label, (prox_bone, dist_bone) in retarget_cfg.char_joint_mapping.items():
        retargeter.compute_orientations(prox_bone, dist_bone, output_label)

    # 导出为 JSON
    retargeter.export_to_json(output_path, include_meta=True)
    print(f"转换完成！文件已保存至: {output_path}")


if __name__ == "__main__":

    # 测试性能时间
    import time
    start_time = time.time()

    # === 配置参数 ===
    input_npy = r"Configuration/smpl_npy/wait.npy"      # SMPL 动作数据路径
    config_yaml = r"Configuration/retargeter_yaml/smpl_retarget.yaml"  # 重定向配置文件路径
    output_json = r"save_json/wait.json"                  # 输出 JSON 路径

    include_depths = True    # 是否包含深度信息
    # =================

    # 初始化配置并执行
    cfg = RetargetConfig(config_yaml)
    run_pipeline_process_smpl(input_npy, cfg, output_json, include_depths)

    end_time = time.time()
    print(f"总耗时: {end_time - start_time:.2f} 秒")
