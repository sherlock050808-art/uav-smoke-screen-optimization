# -*- coding: utf-8 -*-
# 问题五：多对多分配场景导弹轨迹可视化
# 绘制多枚导弹与多架无人机分配方案下的三维轨迹与烟幕遮蔽效果

# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# 设置中文字体和图表样式
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams.update({
    'figure.dpi': 150,
    'legend.framealpha': 0.9,
    'grid.linestyle': '--',
    'grid.alpha': 0.3,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
})

# ========== 常量 ==========
V_M = 300.0  # 导弹速度，m/s
O = np.array([0.0, 0.0, 0.0])  # 假目标原点

# 三枚导弹初始位置
P_M1_0 = np.array([20000.0, 0.0, 2000.0])
P_M2_0 = np.array([19000.0, 600.0, 2100.0])
P_M3_0 = np.array([18000.0, -600.0, 1900.0])

# FY点
FY_points = {
    'FY1': np.array([17800, 0, 1800]),
    'FY2': np.array([12000, 1400, 1400]),
    'FY3': np.array([6000, -3000, 700]),
    'FY4': np.array([11000, 2000, 1800]),
    'FY5': np.array([13000, -2000, 1300]),
}

# 真目标：圆柱（半径7，高10），下底中心(0,200,0)
R_cyl = 7.0
H_cyl = 10.0
C_cyl = np.array([0.0, 200.0, 0.0])

# 目标代表点
T_points = np.array([
    [0.0, 200.0, 10.0],
    [0.0, 200.0, 0.0],
    [-7.0, 200.0, 5.0],
    [7.0, 200.0, 5.0],
    [0.0, 193.0, 5.0],
], dtype=float)

# 轨迹样式配置
traj_config = {
    'M1': {'color': '#1f77b4', 'linestyle': '-', 'linewidth': 2},
    'M2': {'color': '#ff7f0e', 'linestyle': '-', 'linewidth': 2},
    'M3': {'color': '#2ca02c', 'linestyle': '-', 'linewidth': 2},
}

# FY点颜色配置
fy_colors = {
    'FY1': '#d62728',
    'FY2': '#9467bd',
    'FY3': '#8c564b',
    'FY4': '#e377c2',
    'FY5': '#7f7f7f',
}


# ========== 轨迹函数 ==========
def missile_dir(P0):
    """计算导弹飞行方向向量"""
    v = O - P0
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def arrival_time(P0):
    """计算导弹到达原点的时间"""
    return float(np.linalg.norm(P0 - O) / V_M)


def missile_pos(P0, t):
    """计算导弹在时间t的位置"""
    u = missile_dir(P0)
    return P0 + V_M * t * u


# ========== 生成采样点 ==========
def sample_traj(P0, dt=0.5):
    """生成导弹轨迹的采样点"""
    T = arrival_time(P0)
    t = np.arange(0.0, T + 1e-9, dt)
    P = np.array([missile_pos(P0, ti) for ti in t])
    return t, P, T


# ========== 绘制辅助函数 ==========
def set_equal_3d(ax, X, Y, Z):
    """让3D图各轴比例相同"""
    x_range = X.max() - X.min()
    y_range = Y.max() - Y.min()
    z_range = Z.max() - Z.min()
    max_range = max(x_range, y_range, z_range)
    mid_x = 0.5 * (X.max() + X.min())
    mid_y = 0.5 * (Y.max() + Y.min())
    mid_z = 0.5 * (Z.max() + Z.min())

    ax.set_xlim(mid_x - 0.5 * max_range, mid_x + 0.5 * max_range)
    ax.set_ylim(mid_y - 0.5 * max_range, mid_y + 0.5 * max_range)
    ax.set_zlim(max(0.0, mid_z - 0.5 * max_range), mid_z + 0.5 * max_range)


def draw_cylinder(ax):
    """绘制真目标圆柱"""
    theta = np.linspace(0, 2 * np.pi, 60)
    x = C_cyl[0] + R_cyl * np.cos(theta)
    y = C_cyl[1] + R_cyl * np.sin(theta)
    z0 = np.full_like(theta, C_cyl[2])
    z1 = z0 + H_cyl

    # 绘制上下底面
    ax.plot(x, y, z0, linewidth=1.6, color='gray', alpha=0.7)
    ax.plot(x, y, z1, linewidth=1.6, color='gray', alpha=0.7)
    # 绘制侧面连接线
    for k in range(0, 60, 10):
        ax.plot([x[k], x[k]], [y[k], y[k]], [z0[k], z1[k]], linewidth=0.8, color='gray', alpha=0.7)
    # 标注圆柱
    ax.text(C_cyl[0], C_cyl[1], C_cyl[2] + H_cyl / 2, '真目标',
            fontsize=10, ha='center', va='center', fontweight='bold')


def plot_missile_start_points(ax):
    """标记导弹起点"""
    # M1起点
    ax.scatter(P_M1_0[0], P_M1_0[1], P_M1_0[2],
               s=100, color=traj_config['M1']['color'],
               marker='o', edgecolors='white', linewidths=1.5, zorder=6)
    ax.text(P_M1_0[0], P_M1_0[1], P_M1_0[2], 'M1起点',
            fontsize=10, color=traj_config['M1']['color'], fontweight='bold')

    # M2起点
    ax.scatter(P_M2_0[0], P_M2_0[1], P_M2_0[2],
               s=100, color=traj_config['M2']['color'],
               marker='o', edgecolors='white', linewidths=1.5, zorder=6)
    ax.text(P_M2_0[0], P_M2_0[1], P_M2_0[2], 'M2起点',
            fontsize=10, color=traj_config['M2']['color'], fontweight='bold')

    # M3起点
    ax.scatter(P_M3_0[0], P_M3_0[1], P_M3_0[2],
               s=100, color=traj_config['M3']['color'],
               marker='o', edgecolors='white', linewidths=1.5, zorder=6)
    ax.text(P_M3_0[0], P_M3_0[1], P_M3_0[2], 'M3起点',
            fontsize=10, color=traj_config['M3']['color'], fontweight='bold')


def plot_fy_points(ax):
    """绘制FY点"""
    for name, pos in FY_points.items():
        ax.scatter(pos[0], pos[1], pos[2], s=120, color=fy_colors[name],
                   marker='*', edgecolors='white', linewidths=1.2, zorder=5)
        ax.text(pos[0], pos[1], pos[2], name, fontsize=11,
                color=fy_colors[name], fontweight='bold')


# ========== 主绘图函数 ==========
def visualize_missile_trajectory_3d(dt=0.5):
    # 生成三枚导弹的轨迹数据
    t1, P1, T1 = sample_traj(P_M1_0, dt=dt)
    t2, P2, T2 = sample_traj(P_M2_0, dt=dt)
    t3, P3, T3 = sample_traj(P_M3_0, dt=dt)

    # 收集所有点用于设置坐标轴范围
    all_points = np.vstack([P1, P2, P3, T_points, list(FY_points.values())])

    # 创建3D图形
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制导弹轨迹
    ax.plot(P1[:, 0], P1[:, 1], P1[:, 2],
            label=f'M1 (到达时间={T1:.1f}s)', **traj_config['M1'], alpha=0.8)
    ax.plot(P2[:, 0], P2[:, 1], P2[:, 2],
            label=f'M2 (到达时间={T2:.1f}s)', **traj_config['M2'], alpha=0.8)
    ax.plot(P3[:, 0], P3[:, 1], P3[:, 2],
            label=f'M3 (到达时间={T3:.1f}s)', **traj_config['M3'], alpha=0.8)

    # 绘制原点/假目标
    ax.scatter([0], [0], [0], s=80, color='black', marker='X', zorder=6)
    ax.text(0, 0, 0, '假目标原点', fontsize=11, zorder=7, fontweight='bold')

    # 绘制真目标圆柱与代表点
    draw_cylinder(ax)
    ax.scatter(T_points[:, 0], T_points[:, 1], T_points[:, 2],
               s=50, color='orange', marker='o', label='目标代表点', zorder=5)

    # 标记导弹起点
    plot_missile_start_points(ax)

    # 绘制FY点
    plot_fy_points(ax)

    # 设置3D视图和标签
    ax.set_title('导弹轨迹与FY点位置 3D 可视化')
    ax.set_xlabel('X (m)');
    ax.set_ylabel('Y (m)');
    ax.set_zlabel('Z (m)')
    ax.legend(loc='upper right')
    ax.view_init(elev=30, azim=-60)  # 优化视角
    set_equal_3d(ax, all_points[:, 0], all_points[:, 1], all_points[:, 2])

    # 添加网格和背景
    ax.grid(True)

    # 调整布局并显示
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_missile_trajectory_3d(dt=0.5)
