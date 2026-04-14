# SMPLParsing_Retargeting_V3

将 SMPL 3D 骨骼动作数据重定向为 2D 骨骼动画数据，可直接用于驱动 Godot 的 Skeleton2D / Bone2D 系统。

## 概述

本库实现了一套完整的 **SMPL 3D → 2D 动作重定向管线**：

1. **加载** SMPL 格式的 `.npy` 动作数据（支持 MDM 生成格式）
2. **预处理**：Root 归零 + 朝向对齐（使骨骼始终面朝 +X 方向）
3. **投影**：将 3D 关节位置按身体部位分组投影到 2D 平面（支持 PCA / Frontal / Sagittal 三种投影策略）
4. **计算**：每根骨骼的 2D 方向角、Root Motion 位移、深度信息
5. **导出**：为标准 JSON 格式，包含逐帧的骨骼角度、Root 位移和关节深度

输出的 JSON 可被 Godot 运行时直接读取，结合角色的 Rest Pose 计算 Bone2D 的 local rotation，驱动 2D 角色动画。

## 项目结构

```
SMPLParsing_Retargeting_V3/
├── main_godot.py                      # 入口：端到端转换管线
├── retargeter_godot.py                # 核心重定向器（面向 Godot 2D 骨骼）
├── smpl.py                            # SMPL 数据解析器
├── config.py                          # YAML 配置加载与验证
├── retargeter_utils_cython.pyx        # Cython 加速源码
├── retargeter_utils_cython.cp*.pyd    # 预编译的 Cython 模块
├── setup.py                           # Cython 编译脚本
├── char_cfg.json                      # 角色骨骼 Rest Pose（像素坐标）
├── char_skeleton_nodes_v2.json        # 角色骨骼层级结构定义
├── Configuration/
│   ├── retargeter_yaml/
│   │   └── smpl_retarget.yaml         # 重定向配置（映射关系、投影策略等）
│   └── smpl_npy/                      # 输入 SMPL 动作数据目录
└── save_json/                         # 输出 JSON 目录
```

## 快速开始

### 环境要求

- Python 3.8+
- 依赖：`numpy`, `scikit-learn`, `pyyaml`, `cython`（如需重新编译）

### 编译 Cython 模块

项目已提供预编译的 `.pyd` 文件（cp38 / cp313）。如需重新编译：

```bash
python setup.py build_ext --inplace
```

### 运行转换

编辑 `main_godot.py` 中的路径参数后直接运行：

```python
from config import RetargetConfig
from main_godot import run_pipeline_process_smpl

cfg = RetargetConfig("Configuration/retargeter_yaml/smpl_retarget.yaml")
run_pipeline_process_smpl(
    npy_path="Configuration/smpl_npy/wait.npy",
    retarget_cfg=cfg,
    output_json="save_json/wait.json",
    include_depths=True
)
```

或直接执行：

```bash
python main_godot.py
```

## 核心模块说明

### SMPL 解析器 (`smpl.py`)

`SMPL` 类支持三种输入方式：

| 输入类型 | 说明 |
|---------|------|
| `str`（文件路径） | 加载 `.npy` 文件，自动解析 |
| `np.ndarray` | 直接传入 motion 数组，shape `(njoints, nfeats, nframes)` |
| `dict` | 包含 `'motion'` 键的字典（MDM `generate()` 返回格式） |

内部将 SMPL 标准 24 关节的位置提取为 `(frames, joints, 3)` 的 `joint_positions` 数组。

### 重定向器 (`retargeter_godot.py`)

`RetargeterGodot` 是核心类，处理流程为：

1. **坐标标准化**：以 Pelvis 为 root 归零，绕 Y 轴旋转使骨骼前向对齐 +X
2. **投影平面设定**：根据 YAML 配置为每组身体部位确定投影法向量
3. **骨骼方向角计算** (`compute_orientations`)：计算 prox→dist 骨骼在 2D 屏幕平面中的角度
   - 0° = 向上，顺时针递增，单位 deg
4. **Root Motion 计算**：将 3D 根节点位移投影为 2D 屏幕坐标（+X 向右，+Y 向下）
5. **深度计算**：各关节在投影法向量方向上的分量，用于判断遮挡关系

### 配置系统 (`config.py` + YAML)

`RetargetConfig` 从 YAML 文件加载以下配置：

| 配置项 | 说明 |
|-------|------|
| `char_starting_location` | 角色起始位置 |
| `projection_bodypart_groups` | 身体部位分组及其投影策略（pca / frontal / sagittal） |
| `char_bodypart_groups` | 角色关节分组及深度驱动关节 |
| `char_root_offset` | Root Motion 偏移计算配置 |
| `char_joint_mapping` | **核心映射**：角色骨骼名 → `[SMPL近端关节, SMPL远端关节]` |

### Cython 加速 (`retargeter_utils_cython.pyx`)

对两个热点函数进行了 Cython 优化（关闭 boundscheck / wraparound）：

- `normalize_and_align_coordinates_cython` — 坐标归零 + 朝向对齐
- `compute_accumulated_root_motion_cython` — Root Motion 累积位移计算

## 输出 JSON 格式

输出的 JSON 遵循 `smpl2d_godot_v1` schema：

```json
{
  "meta": {
    "schema": "smpl2d_godot_v1",
    "fps": 30.0,
    "frame_time": 0.033333,
    "angle": { "unit": "deg", "zero": "up", "positive": "clockwise" },
    "root": { "unit": "normalized", "norm_scale": 0.52, "axes": { "x": "+right", "y": "+down" } }
  },
  "frames": [
    {
      "idx": 0,
      "time": 0.0,
      "orients": {
        "left_hip": 185.0,
        "right_hip": 185.33,
        "left_knee": 188.9,
        "torso": 2.04,
        "neck": 359.11,
        "...": "..."
      },
      "root": [0.0, 0.0, 0.0],
      "depths": {
        "L_Hip": 0.055,
        "R_Hip": -0.060,
        "...": "..."
      }
    }
  ]
}
```

| 字段 | 说明 |
|-----|------|
| `orients` | 每根角色骨骼的 2D 方向角（deg，0°=上，顺时针正） |
| `root` | `[screen_x, screen_y, 0.0]`，归一化后的 Root 位移 |
| `depths` | 各 SMPL 关节在投影法向量方向上的深度值，用于遮挡判断 |

## 角色配置文件

### `char_cfg.json`

定义 2D 角色的骨骼 Rest Pose（像素坐标），包括每根骨骼的名称、像素位置 `loc` 和父骨骼。用于在 Godot 运行时将方向角转换为 Bone2D 的 local rotation。

### `char_skeleton_nodes_v2.json`

定义骨骼层级树，包含 `forward_child` 字段指明每根骨骼的"主子骨骼"方向，辅助运行时确定旋转参考轴。

## 坐标系约定

| 坐标系 | 说明 |
|-------|------|
| SMPL 原始 | X/Z 水平面，Y 向上 |
| 对齐后 | 前向对齐 +X，Pelvis 归零 |
| 屏幕 2D 输出 | +X 向右，+Y 向下（匹配 Godot 像素坐标系） |
| 角度 | 0° = 向上，顺时针递增 |

## 许可

本项目仅供学习和研究使用。
