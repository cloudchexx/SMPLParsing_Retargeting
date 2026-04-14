"""retargeter_utils_cython.pyx
Cython 优化版本的关键函数
"""

# cython: language_level=3
import numpy as np
cimport numpy as cnp
cimport cython
from libc.math cimport sqrt, atan2, cos, sin, fabs

# 定义常量
X_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float32)
Y_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float32)
Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float32)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def normalize_and_align_coordinates_cython(
    cnp.ndarray[cnp.float32_t, ndim=3] raw_positions,
    int idx_root,
    int idx_l_hip,
    int idx_r_hip,
    int idx_spine
):
    """
    Cython 优化版本的坐标标准化和对齐函数
    
    参数:
        raw_positions: (frames, joints, 3) 的原始位置数据
        idx_root: Pelvis 关节索引
        idx_l_hip: L_Hip 关节索引
        idx_r_hip: R_Hip 关节索引
        idx_spine: Spine1 关节索引 (-1 表示不存在)
    
    返回:
        joint_positions: 标准化后的位置
        fwd_vectors: 每帧的前向向量
        source_root_positions: 原始根节点位置
    """
    cdef int frame_count = raw_positions.shape[0]
    cdef int joint_count = raw_positions.shape[1]
    
    # 初始化输出数组
    cdef cnp.ndarray[cnp.float32_t, ndim=3] joint_positions = np.empty_like(raw_positions)
    cdef cnp.ndarray[cnp.float32_t, ndim=2] fwd_vectors = np.empty((frame_count, 3), dtype=np.float32)
    cdef cnp.ndarray[cnp.float32_t, ndim=2] source_root_positions = raw_positions[:, idx_root, :].copy()
    
    # 临时变量
    cdef int i, j
    cdef float root_x, root_y, root_z
    cdef float right_x, right_y, right_z
    cdef float up_x, up_y, up_z
    cdef float fwd_x, fwd_y, fwd_z
    cdef float right_norm, up_norm, fwd_norm
    cdef float angle, c_val, s_val
    cdef float centered_x, centered_y, centered_z
    cdef float rotated_x, rotated_y, rotated_z
    
    for i in range(frame_count):
        # 1) root 归零
        root_x = raw_positions[i, idx_root, 0]
        root_y = raw_positions[i, idx_root, 1]
        root_z = raw_positions[i, idx_root, 2]
        
        # 2) 计算前向向量
        # vec_right = centered_pos[idx_r_hip] - centered_pos[idx_l_hip]
        right_x = raw_positions[i, idx_r_hip, 0] - raw_positions[i, idx_l_hip, 0]
        right_y = raw_positions[i, idx_r_hip, 1] - raw_positions[i, idx_l_hip, 1]
        right_z = raw_positions[i, idx_r_hip, 2] - raw_positions[i, idx_l_hip, 2]
        
        if idx_spine >= 0:
            # vec_up = centered_pos[idx_spine]
            up_x = raw_positions[i, idx_spine, 0] - root_x
            up_y = raw_positions[i, idx_spine, 1] - root_y
            up_z = raw_positions[i, idx_spine, 2] - root_z
        else:
            # 默认向上向量
            up_x = 0.0
            up_y = 1.0
            up_z = 0.0
        
        # 归一化
        right_norm = sqrt(right_x * right_x + right_y * right_y + right_z * right_z)
        up_norm = sqrt(up_x * up_x + up_y * up_y + up_z * up_z)
        
        right_x /= (right_norm + 1e-6)
        right_y /= (right_norm + 1e-6)
        right_z /= (right_norm + 1e-6)
        
        up_x /= (up_norm + 1e-6)
        up_y /= (up_norm + 1e-6)
        up_z /= (up_norm + 1e-6)
        
        # vec_fwd = cross(vec_right, vec_up)
        fwd_x = right_y * up_z - right_z * up_y
        fwd_y = right_z * up_x - right_x * up_z
        fwd_z = right_x * up_y - right_y * up_x
        
        # 归一化前向向量
        fwd_norm = sqrt(fwd_x * fwd_x + fwd_y * fwd_y + fwd_z * fwd_z)
        fwd_x /= (fwd_norm + 1e-6)
        fwd_y /= (fwd_norm + 1e-6)
        fwd_z /= (fwd_norm + 1e-6)
        
        fwd_vectors[i, 0] = fwd_x
        fwd_vectors[i, 1] = fwd_y
        fwd_vectors[i, 2] = fwd_z
        
        # 3) 绕 Y 轴旋转，使 vec_fwd 对齐 +X
        angle = atan2(fwd_z, fwd_x)
        c_val = cos(-angle)
        s_val = sin(-angle)
        
        # 应用旋转到所有关节
        for j in range(joint_count):
            centered_x = raw_positions[i, j, 0] - root_x
            centered_y = raw_positions[i, j, 1] - root_y
            centered_z = raw_positions[i, j, 2] - root_z
            
            # rot_mat @ centered_pos
            # [[c, 0, -s], [0, 1, 0], [s, 0, c]] @ [x, y, z]
            rotated_x = c_val * centered_x - s_val * centered_z
            rotated_y = centered_y
            rotated_z = s_val * centered_x + c_val * centered_z
            
            joint_positions[i, j, 0] = rotated_x
            joint_positions[i, j, 1] = rotated_y
            joint_positions[i, j, 2] = rotated_z
    
    return joint_positions, fwd_vectors, source_root_positions


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def compute_accumulated_root_motion_cython(
    cnp.ndarray[cnp.float32_t, ndim=2] source_root_positions,
    cnp.ndarray[cnp.float32_t, ndim=2] fwd_vectors,
    cnp.ndarray[cnp.float32_t, ndim=1] plane,
    bint normalized,
    float root_scale
):
    """
    Cython 优化版本的根节点位移计算函数
    
    参数:
        source_root_positions: 原始根节点位置 (frames, 3)
        fwd_vectors: 前向向量 (frames, 3)
        plane: 投影平面法向量
        normalized: 是否归一化
        root_scale: 归一化尺度
    
    返回:
        retargeted_root_positions: 2D 根节点位置 (frames, 2)
    """
    cdef int frame_count = source_root_positions.shape[0]
    cdef cnp.ndarray[cnp.float32_t, ndim=2] retargeted_root_positions = np.zeros((frame_count, 2), dtype=np.float32)
    
    # 临时变量
    cdef int i
    cdef float d_x, d_y, d_z
    cdef float fwd_x, fwd_y, fwd_z
    cdef float move_x, move_y
    cdef float right_x, right_y, right_z
    cdef bint is_z_axis
    
    # 判断平面类型
    is_z_axis = (plane[0] == 0.0 and plane[1] == 0.0 and plane[2] == 1.0)
    
    for i in range(1, frame_count):
        # 计算位移
        d_x = source_root_positions[i, 0] - source_root_positions[i-1, 0]
        d_y = source_root_positions[i, 1] - source_root_positions[i-1, 1]
        d_z = source_root_positions[i, 2] - source_root_positions[i-1, 2]
        
        # 获取当前帧前向向量
        fwd_x = fwd_vectors[i, 0]
        fwd_y = fwd_vectors[i, 1]
        fwd_z = fwd_vectors[i, 2]
        
        if is_z_axis:
            # sagittal: screen_x = -fwd
            move_x = -(d_x * fwd_x + d_y * fwd_y + d_z * fwd_z)
        else:
            # frontal: screen_x = +Z，相当于 -(cross(Y,fwd))
            # cross([0, 1, 0], fwd) = [fwd[2], 0, -fwd[0]]
            right_x = fwd_z
            right_y = 0.0
            right_z = -fwd_x
            move_x = -(d_x * right_x + d_y * right_y + d_z * right_z)
        
        # screen_y: 向下为正，因此需要把 SMPL 的 +Y(向上) 取反
        move_y = -d_y
        
        # 归一化
        if normalized:
            move_x /= root_scale
            move_y /= root_scale
        
        # 累积
        retargeted_root_positions[i, 0] = retargeted_root_positions[i-1, 0] + move_x
        retargeted_root_positions[i, 1] = retargeted_root_positions[i-1, 1] + move_y
    
    return retargeted_root_positions
