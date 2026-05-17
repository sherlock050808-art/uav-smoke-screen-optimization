# -*- coding: utf-8 -*-
# 场景初始化与三维可视化
# 定义导弹/无人机/真假目标的初始位置、速度等物理常量，绘制3D场景与烟幕遮蔽动画

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.labelweight'] = 'bold'  # 标签加粗
plt.rcParams['axes.titleweight'] = 'bold'  # 标题加粗

# 定义目标和飞行器的初始位置
# 假目标（原点）
fake_target = np.array([0, 0, 0])

# 真目标（底面圆心）及尺寸
true_target_center = np.array([0, 200, 0])
true_target_radius = 7  # 半径7m
true_target_height = 10  # 高10m

# 导弹初始位置
missiles = {
    'M1': np.array([20000, 0, 2000]),
    'M2': np.array([19000, 600, 2100]),
    'M3': np.array([18000, -600, 1900])
}
missile_speed = 300  # 导弹速度，m/s

# 无人机初始位置
drones = {
    'FY1': np.array([17800, 0, 1800]),
    'FY2': np.array([12000, 1400, 1400]),
    'FY3': np.array([6000, -3000, 700]),
    'FY4': np.array([11000, 2000, 1800]),
    'FY5': np.array([13000, -2000, 1300])
}
drone_min_speed = 70  # 无人机最小速度，m/s
drone_max_speed = 140  # 无人机最大速度，m/s

def calculate_missile_direction(missile_pos, target_pos):
    """计算导弹飞向目标的方向向量"""
    direction = target_pos - missile_pos
    return direction / np.linalg.norm(direction)  # 归一化

def calculate_time_to_target(position, target, speed):
    """计算到达目标所需时间"""
    distance = np.linalg.norm(position - target)
    return distance / speed

def update_position(position, direction, speed, time):
    """根据方向、速度和时间更新位置"""
    return position + direction * speed * time

# 计算各导弹的飞行方向（指向假目标）
missile_directions = {
    name: calculate_missile_direction(pos, fake_target)
    for name, pos in missiles.items()
}

# 计算各导弹到达假目标的时间
missile_times = {
    name: calculate_time_to_target(pos, fake_target, missile_speed)
    for name, pos in missiles.items()
}

# 为演示，设置无人机向真目标方向飞行，速度取中间值100m/s
drone_speed = 100  # m/s
drone_directions = {
    name: calculate_missile_direction(pos, true_target_center)
    for name, pos in drones.items()
}

# 创建图形和子图，左侧3D图，右侧留空放置计时器
fig = plt.figure(figsize=(18, 10))
ax = fig.add_subplot(111, projection='3d')

# 设置坐标轴范围（根据实际数据调整）
ax.set_xlim([-1000, 21000])
ax.set_ylim([-4000, 4000])
ax.set_zlim([0, 3000])

ax.set_xlabel('X坐标 (m)')
ax.set_ylabel('Y坐标 (m)')
ax.set_zlabel('Z坐标 (m)')
ax.set_title('导弹、无人机与目标位置关系可视化')

# 绘制目标
# 假目标
ax.scatter(fake_target[0], fake_target[1], fake_target[2], c='red', s=100, label='假目标', marker='*')

# 真目标（绘制圆柱体）
z = np.linspace(true_target_center[2], true_target_center[2] + true_target_height, 100)
theta = np.linspace(0, 2 * np.pi, 100)
theta_grid, z_grid = np.meshgrid(theta, z)
x_grid = true_target_center[0] + true_target_radius * np.cos(theta_grid)
y_grid = true_target_center[1] + true_target_radius * np.sin(theta_grid)
ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.3, color='blue')
ax.scatter(true_target_center[0], true_target_center[1], true_target_center[2], c='blue', s=100, label='真目标中心')

# 初始绘制导弹和无人机
missile_points = {}
drone_points = {}
missile_traces = {}
drone_traces = {}

for name, pos in missiles.items():
    missile_points[name], = ax.plot([pos[0]], [pos[1]], [pos[2]], 'o', label=f'导弹{name}')
    missile_traces[name], = ax.plot([pos[0]], [pos[1]], [pos[2]], '--', alpha=0.6)

for name, pos in drones.items():
    drone_points[name], = ax.plot([pos[0]], [pos[1]], [pos[2]], '^', label=f'无人机{name}')
    drone_traces[name], = ax.plot([pos[0]], [pos[1]], [pos[2]], '-', alpha=0.6)

ax.legend()

# 添加计时器文本框
timer_text = ax.text2D(0.95, 0.95, '', transform=ax.transAxes,
                       fontsize=14, fontweight='bold',
                       bbox=dict(facecolor='white', alpha=0.8),
                       horizontalalignment='right', verticalalignment='top')

# 动画更新函数
def update(frame):
    t = frame * 0.5  # 时间步长

    # 更新计时器
    timer_text.set_text(f'已过时间: {t:.1f} 秒')

    # 更新导弹位置
    for name in missiles:
        if t <= missile_times[name]:  # 导弹未到达目标
            new_pos = update_position(missiles[name], missile_directions[name], missile_speed, t)
        else:  # 导弹已到达目标，保持在目标位置
            new_pos = fake_target.copy()

        # 更新点位置
        missile_points[name].set_data([new_pos[0]], [new_pos[1]])
        missile_points[name].set_3d_properties([new_pos[2]])

        # 更新轨迹（限制长度，避免性能下降）
        x, y, z = missile_traces[name].get_data_3d()
        x = np.append(x, new_pos[0])[-100:]  # 最多保留100个点
        y = np.append(y, new_pos[1])[-100:]
        z = np.append(z, new_pos[2])[-100:]
        missile_traces[name].set_data_3d(x, y, z)

    # 更新无人机位置
    for name in drones:
        new_pos = update_position(drones[name], drone_directions[name], drone_speed, t)

        # 更新点位置
        drone_points[name].set_data([new_pos[0]], [new_pos[1]])
        drone_points[name].set_3d_properties([new_pos[2]])

        # 更新轨迹（限制长度）
        x, y, z = drone_traces[name].get_data_3d()
        x = np.append(x, new_pos[0])[-100:]
        y = np.append(y, new_pos[1])[-100:]
        z = np.append(z, new_pos[2])[-100:]
        drone_traces[name].set_data_3d(x, y, z)

    # 更新标题显示时间
    ax.set_title(f'导弹、无人机与目标位置关系 (t = {t:.1f} s)')

    return [*missile_points.values(), *drone_points.values(),
            *missile_traces.values(), *drone_traces.values(), timer_text]

# 创建动画（关键：blit=False 以确保文本更新）
max_time = max(missile_times.values())
ani = animation.FuncAnimation(fig, update, frames=int(max_time * 2) + 10,
                              interval=100, blit=False)  # 改为 False

plt.tight_layout()
plt.show()

# 打印关键数据
print("导弹到达假目标的时间：")
for name, time in missile_times.items():
    print(f"导弹{name}: {time:.2f}秒")

print("\n真目标位置：", true_target_center)
print("真目标尺寸：半径", true_target_radius, "m，高度", true_target_height, "m")