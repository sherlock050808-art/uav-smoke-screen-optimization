# -*- coding: utf-8 -*-
# 问题二：单枚烟幕弹投放策略优化
# 决策变量：[航向角theta, 无人机速度v_fy1, 释放时间t_release, 引信延时t_fuse]
# 算法：遗传算法(GA)全局搜索 + Nelder-Mead单纯形局部精调

import numpy as np
import random
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, Bounds
import matplotlib.animation as animation

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.labelweight'] = 'bold'  # 标签加粗
plt.rcParams['axes.titleweight'] = 'bold'  # 标题加粗
# ==============================================================================
# 核心部分：适应度/目标函数
# ==============================================================================
def shielding_time_fitness_function(solution):
    """
    计算给定策略下的有效遮蔽时长。
    输入: solution - [theta, v_fy1, t_release, t_fuse]
    输出: 适应度值 (遮蔽时长，越大越好)
    """
    theta, v_fy1, t_release, t_fuse = solution
    G_VECTOR = np.array([0, 0, -9.8])
    P_M1_START = np.array([20000.0, 0.0, 2000.0])
    V_M1_SPEED = 300.0
    P_FY1_START = np.array([17800.0, 0.0, 1800.0])
    P_DECOY = np.array([0.0, 0.0, 0.0])
    TRUE_TARGET_POINTS = [
        np.array([0.0, 200.0, 10.0]), np.array([0.0, 200.0, 0.0]),
        np.array([-7.0, 200.0, 5.0]), np.array([7.0, 200.0, 5.0]),
        np.array([0.0, 193.0, 5.0])
    ]
    SMOKE_EFFECTIVE_DURATION = 20.0
    SMOKE_RADIUS = 10.0
    SMOKE_SINK_SPEED = 3.0
    DT = 0.01

    rad = np.deg2rad(theta)
    dir_fy1_horizontal = np.array([np.cos(rad), np.sin(rad), 0])
    V_FY1_VECTOR = v_fy1 * dir_fy1_horizontal

    p_release = P_FY1_START + V_FY1_VECTOR * t_release
    v_bomb_initial = V_FY1_VECTOR
    t_detonation = t_release + t_fuse
    p_detonation = p_release + v_bomb_initial * t_fuse + 0.5 * G_VECTOR * (t_fuse ** 2)

    dir_m1 = P_DECOY - P_M1_START
    V_M1_VECTOR = V_M1_SPEED * dir_m1 / np.linalg.norm(dir_m1)

    total_shielding_time = 0.0
    simulation_start_time = t_detonation
    simulation_end_time = t_detonation + SMOKE_EFFECTIVE_DURATION

    # 存储时间点和遮蔽状态，用于可视化
    shielding_data = []

    for t_step in np.arange(simulation_start_time, simulation_end_time, DT):
        p_missile = P_M1_START + V_M1_VECTOR * t_step
        p_cloud = p_detonation + np.array([0, 0, -SMOKE_SINK_SPEED]) * (t_step - t_detonation)

        is_shielded_at_t = True
        for p_target in TRUE_TARGET_POINTS:
            ap = p_missile - p_cloud
            ab = p_target - p_missile
            t_param = -np.dot(ap, ab) / np.dot(ab, ab)
            if t_param < 0.0:
                closest_point = p_missile
            elif t_param > 1.0:
                closest_point = p_target
            else:
                closest_point = p_missile + t_param * ab

            if np.sum((closest_point - p_cloud) ** 2) > SMOKE_RADIUS ** 2:
                is_shielded_at_t = False
                break

        if is_shielded_at_t:
            total_shielding_time += DT

        # 每10个时间步存储一次数据，避免数据过多
        if int(t_step / DT) % 10 == 0:
            shielding_data.append({
                'time': t_step,
                'is_shielded': is_shielded_at_t,
                'missile_pos': p_missile,
                'cloud_pos': p_cloud
            })

    return total_shielding_time, shielding_data


# ==============================================================================
# 第一阶段：全局搜索 - 遗传算法 (带精英主义)
# ==============================================================================
def run_genetic_algorithm(bounds, pop_size, n_generations, crossover_rate, mutation_rate):
    """
    运行手动实现的遗传算法，并返回找到的最优解和进化历史。
    """

    def selection(population, fitnesses, num_parents):
        parents = []
        fitness_sum = np.sum(fitnesses)
        if fitness_sum == 0:
            indices = np.random.choice(len(population), num_parents, replace=True)
        else:
            probabilities = fitnesses / fitness_sum
            indices = np.random.choice(len(population), num_parents, p=probabilities, replace=True)

        for i in indices:
            parents.append(population[i])
        return parents

    def crossover(parent1, parent2, crossover_rate):
        child1, child2 = parent1.copy(), parent2.copy()
        if random.random() < crossover_rate:
            crossover_point = random.randint(1, len(parent1) - 1)
            child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
        return child1, child2

    def mutation(individual, bounds, mutation_rate):
        mutated_individual = individual.copy()
        for i in range(len(mutated_individual)):
            if random.random() < mutation_rate:
                mutated_individual[i] = random.uniform(bounds['lb'][i], bounds['ub'][i])
        return mutated_individual

    # --- GA 主流程 ---
    n_vars = len(bounds['lb'])
    population = [np.array([random.uniform(bounds['lb'][i], bounds['ub'][i]) for i in range(n_vars)]) for _ in
                  range(pop_size)]

    best_solution = None
    best_fitness = -1
    # 记录进化历史，用于可视化
    evolution_history = {
        'generation': [],
        'best_fitness': [],
        'avg_fitness': []
    }

    for generation in range(n_generations):
        # 计算适应度
        fitnesses = []
        for ind in population:
            fit, _ = shielding_time_fitness_function(ind)
            fitnesses.append(fit)
        fitnesses = np.array(fitnesses)

        # 更新最佳解
        current_best_idx = np.argmax(fitnesses)
        if fitnesses[current_best_idx] > best_fitness:
            best_fitness = fitnesses[current_best_idx]
            best_solution = population[current_best_idx].copy()

        # 记录进化历史
        evolution_history['generation'].append(generation + 1)
        evolution_history['best_fitness'].append(np.max(fitnesses))
        evolution_history['avg_fitness'].append(np.mean(fitnesses))

        print(
            f"  [GA 第 {generation + 1}/{n_generations} 代] 本代最优: {np.max(fitnesses):.3f} s, 全局最优: {best_fitness:.3f} s")

        # 选择父母
        parents = selection(population, fitnesses, pop_size)

        # 生成下一代
        next_generation = [best_solution.copy()]  # 精英主义

        while len(next_generation) < pop_size:
            parent1, parent2 = random.choices(parents, k=2)
            child1, child2 = crossover(parent1, parent2, crossover_rate)
            next_generation.append(mutation(child1, bounds, mutation_rate))
            if len(next_generation) < pop_size:
                next_generation.append(mutation(child2, bounds, mutation_rate))

        population = next_generation

    return best_solution, best_fitness, evolution_history


# ==============================================================================
# 第二阶段：局部搜索 - SciPy Nelder-Mead
# ==============================================================================
def objective_for_scipy(solution):
    """
    scipy.optimize.minimize 需要一个最小化的目标函数,
    所以我们返回适应度函数的负值。
    """
    fit, _ = shielding_time_fitness_function(solution)
    return -fit


# ==============================================================================
# 可视化功能（已有）
# ==============================================================================
def plot_summary_dashboard(history, ga_fitness, final_fitness, suptitle="优化结果总览"):
    """
    左子图：进化历史（每代最优、平均适应度 + 标准差阴影）
    右子图：结果对比（GA vs 局部优化）
    """
    gens = np.array(history['generation'])
    bests = np.array(history['best_fitness'])
    avgs  = np.array(history['avg_fitness'])
    stds  = np.array(history.get('std_fitness', np.zeros_like(avgs)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    fig.suptitle(suptitle, fontsize=16, fontweight='bold', y=1.02)

    # ------ 左：进化曲线 ------
    ax = axes[0]
    # 平均 ± 标准差阴影
    # ax.fill_between(gens, avgs-stds, avgs+stds, alpha=0.18, interpolate=True, label='平均 ± 标准差', edgecolor='none')
    # 每代最优（深蓝实线）
    ax.plot(gens, bests, label='每代最优适应度', linewidth=2.2)
    # 平均（橙色虚线）
    ax.plot(gens, avgs, linestyle='--', linewidth=2.0, label='每代平均适应度')

    ax.set_xlabel('进化代数')
    ax.set_ylabel('遮蔽时长 (秒)')
    ax.set_title('遗传算法进化过程')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

    # ------ 右：对比柱状 ------
    ax = axes[1]
    labels = ['遗传算法结果', '局部搜索优化后']
    values = [ga_fitness, final_fitness]
    colors = ['#7ec8ff', '#39c66d']  # 浅蓝、绿色
    bars = ax.bar(labels, values, edgecolor='white', linewidth=1.5)

    # 颜色应用
    for bar, c in zip(bars, colors):
        bar.set_color(c)

    # Y 轴留白，避免标注贴边
    ymax = max(values) * 1.22 if max(values) > 0 else 1.0
    ax.set_ylim(0, ymax)

    # 数值标注（居中、加粗）
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + ymax*0.02, f'{h:.3f} s',
                ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('遮蔽时长 (秒)')
    ax.set_title('优化结果对比')
    ax.grid(axis='y', alpha=0.3)

    plt.show()



def animate_smoke_effect(solution, title="烟幕遮蔽效果模拟"):
    cover_time, shielding_data = shielding_time_fitness_function(solution)
    G_VECTOR = np.array([0.0, 0.0, -9.8])
    P_M1_START = np.array([20000.0, 0.0, 2000.0])
    V_M1_SPEED = 300.0
    P_FY1_START = np.array([17800.0, 0.0, 1800.0])
    P_DECOY = np.array([0.0, 0.0, 0.0])
    SMOKE_RADIUS = 10.0
    SMOKE_SINK_SPEED = 3.0
    TRUE_TARGET_POINTS = [
        np.array([0.0, 200.0, 10.0]), np.array([0.0, 200.0, 0.0]),
        np.array([-7.0, 200.0, 5.0]), np.array([7.0, 200.0, 5.0]),
        np.array([0.0, 193.0, 5.0])
    ]

    theta, v_fy1, t_release, t_fuse = solution
    rad = np.deg2rad(theta)
    dir_fy1_horizontal = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_FY1_VECTOR = v_fy1 * dir_fy1_horizontal

    p_release = P_FY1_START + V_FY1_VECTOR * t_release
    t_burst = t_release + t_fuse
    p_burst = p_release + V_FY1_VECTOR * t_fuse + 0.5 * G_VECTOR * (t_fuse ** 2)

    dir_m1 = P_DECOY - P_M1_START
    V_M1_VECTOR = V_M1_SPEED * dir_m1 / np.linalg.norm(dir_m1)

    dt_fall = 0.05
    if t_burst > t_release:
        t_fall = np.arange(t_release, t_burst + 1e-9, dt_fall)
    else:
        t_fall = np.array([])

    bomb_traj, missile_traj_fall = [], []
    for t in t_fall:
        tau = t - t_release
        p_bomb = p_release + V_FY1_VECTOR * tau + 0.5 * G_VECTOR * (tau ** 2)
        p_miss = P_M1_START + V_M1_VECTOR * t
        bomb_traj.append(p_bomb); missile_traj_fall.append(p_miss)
    bomb_traj = np.array(bomb_traj) if len(bomb_traj) else np.empty((0,3))
    missile_traj_fall = np.array(missile_traj_fall) if len(missile_traj_fall) else np.empty((0,3))

    times_post = np.array([d['time'] for d in shielding_data]) if shielding_data else np.array([])
    cloud_traj = np.array([d['cloud_pos'] for d in shielding_data]) if shielding_data else np.empty((0,3))
    missile_traj_post = np.array([d['missile_pos'] for d in shielding_data]) if shielding_data else np.empty((0,3))
    flags_post = np.array([1 if d['is_shielded'] else 0 for d in shielding_data]) if shielding_data else np.array([])

    total_frames = len(t_fall) + len(shielding_data)
    if total_frames == 0:
        print("（提示）无可动画的时间窗口：检查 release/fuse 是否导致窗口为空。")
        return None

    xs = [0.0]; ys = [200.0]; zs = [0.0, 10.0]
    if len(missile_traj_fall):
        xs += list(missile_traj_fall[:,0]); ys += list(missile_traj_fall[:,1]); zs += list(missile_traj_fall[:,2])
    if len(missile_traj_post):
        xs += list(missile_traj_post[:,0]); ys += list(missile_traj_post[:,1]); zs += list(missile_traj_post[:,2])
    if len(bomb_traj):
        xs += list(bomb_traj[:,0]); ys += list(bomb_traj[:,1]); zs += list(bomb_traj[:,2])
    if len(cloud_traj):
        xs += list(cloud_traj[:,0]); ys += list(cloud_traj[:,1]); zs += list(cloud_traj[:,2])
    xs = np.array(xs); ys = np.array(ys); zs = np.array(zs)
    pad = 30.0

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    ax.set_xlim(xs.min()-pad, xs.max()+pad)
    ax.set_ylim(ys.min()-pad, ys.max()+pad)
    ax.set_zlim(max(-10, zs.min()-pad), zs.max()+pad)
    ax.grid(True, alpha=0.25)
    ax.view_init(elev=22, azim=-50)

    ax.scatter([p[0] for p in TRUE_TARGET_POINTS],
               [p[1] for p in TRUE_TARGET_POINTS],
               [p[2] for p in TRUE_TARGET_POINTS],
               c='orange', marker='s', label='目标点')

    ax.scatter(p_release[0], p_release[1], p_release[2], c='tab:purple', s=60, marker='o', label='释放点')
    ax.scatter(p_burst[0],   p_burst[1],   p_burst[2],   c='tab:red',    s=80, marker='o', label='起爆点')

    bomb_path_line,   = ax.plot([], [], [], '-', lw=2.0, alpha=0.9, label='弹体下落轨迹')
    cloud_path_line,  = ax.plot([], [], [], '-', lw=2.0, alpha=0.9, label='烟雾弹球心轨迹')
    missile_point,    = ax.plot([], [], [], 'o', label='导弹')

    bomb_point, = ax.plot([], [], [], 'o', markersize=6)
    cloud_sphere = None
    status_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes, fontsize=11, fontweight='bold')

    def create_sphere(xc, yc, zc, r):
        u, v = np.mgrid[0:2*np.pi:24j, 0:np.pi:12j]
        X = r * np.cos(u) * np.sin(v) + xc
        Y = r * np.sin(u) * np.sin(v) + yc
        Z = r * np.cos(v) + zc
        return X, Y, Z

    def init():
        bomb_path_line.set_data([], []); bomb_path_line.set_3d_properties([])
        cloud_path_line.set_data([], []); cloud_path_line.set_3d_properties([])
        missile_point.set_data([], []);   missile_point.set_3d_properties([])
        bomb_point.set_data([], []);      bomb_point.set_3d_properties([])
        status_text.set_text("")
        return bomb_path_line, cloud_path_line, missile_point, bomb_point, status_text

    def update(frame):
        nonlocal cloud_sphere
        if frame < len(t_fall):
            idx = frame
            if len(missile_traj_fall):
                mp = missile_traj_fall[idx]
                missile_point.set_data([mp[0]], [mp[1]])
                missile_point.set_3d_properties([mp[2]])
            if len(bomb_traj):
                bp = bomb_traj[idx]
                bomb_point.set_data([bp[0]],[bp[1]])
                bomb_point.set_3d_properties([bp[2]])
                bomb_path_line.set_data(bomb_traj[:idx+1,0], bomb_traj[:idx+1,1])
                bomb_path_line.set_3d_properties(bomb_traj[:idx+1,2])
            if cloud_sphere is not None:
                cloud_sphere.remove(); cloud_sphere = None
            status_text.set_text(f"时间: {t_fall[idx]:.2f}s  |  状态: 下落中")
            status_text.set_color("tab:orange")
        else:
            idx = frame - len(t_fall)
            if len(missile_traj_post):
                mp = missile_traj_post[idx]
                missile_point.set_data([mp[0]], [mp[1]])
                missile_point.set_3d_properties([mp[2]])
            bomb_point.set_data([], []); bomb_point.set_3d_properties([])
            if len(cloud_traj):
                cloud_path_line.set_data(cloud_traj[:idx+1,0], cloud_traj[:idx+1,1])
                cloud_path_line.set_3d_properties(cloud_traj[:idx+1,2])
                if cloud_sphere is not None:
                    cloud_sphere.remove(); cloud_sphere = None
                cp = cloud_traj[idx]
                X, Y, Z = create_sphere(cp[0], cp[1], cp[2], SMOKE_RADIUS)
                cloud_sphere = ax.plot_wireframe(X, Y, Z, alpha=0.35, linewidth=0.7)
            if len(flags_post):
                oc = "遮蔽中" if flags_post[idx] == 1 else "未遮蔽"
                status_text.set_text(f"时间: {times_post[idx]:.2f}s  |  状态: {oc}")
                status_text.set_color("green" if flags_post[idx]==1 else "red")
        return bomb_path_line, cloud_path_line, missile_point, bomb_point, status_text, cloud_sphere

    ani = animation.FuncAnimation(fig, update, frames=total_frames,
                                  init_func=init, interval=80, blit=False, repeat=False)
    ax.legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    plt.show()
    return ani





# ==============================================================================
# ★★★ 新增：漂亮的 3D 静态可视化（不影响原流程） ★★★
# ==============================================================================
def _set_axes_equal(ax):
    """让三轴等比例，避免 3D 形变"""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)
    plot_radius = 0.5 * max([x_range, y_range, z_range])
    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])

def _draw_target_cylinder(ax, center=(0,200,0), radius=7.0, height=10.0, color='tab:cyan', alpha=0.25):
    """绘制真目标圆柱（半径7m，高10m）"""
    x0, y0, z0 = center
    zs = np.linspace(z0, z0 + height, 20)
    thetas = np.linspace(0, 2*np.pi, 40)
    theta_grid, z_grid = np.meshgrid(thetas, zs)
    x_grid = x0 + radius*np.cos(theta_grid)
    y_grid = y0 + radius*np.sin(theta_grid)
    ax.plot_surface(x_grid, y_grid, z_grid, color=color, alpha=alpha, linewidth=0, shade=True)

def _sphere(ax, center, r=10.0, color='gray', alpha=0.12, edgealpha=0.25):
    """半透明球体"""
    u, v = np.mgrid[0:2*np.pi:32j, 0:np.pi:16j]
    x = r*np.cos(u)*np.sin(v) + center[0]
    y = r*np.sin(u)*np.sin(v) + center[1]
    z = r*np.cos(v) + center[2]
    ax.plot_surface(x, y, z, rstride=1, cstride=1, color=color, alpha=alpha, linewidth=0)
    ax.plot_wireframe(x, y, z, rstride=4, cstride=3, color=color, alpha=edgealpha, linewidth=0.6)

def plot_3d_scene(solution, title="3D 场景（起爆至窗口中段）"):
    """
    漂亮的 3D 静态可视化：目标圆柱、导弹轨迹、烟雾弹球心轨迹、两帧球体 + 三条视线
    不改动任意求解逻辑；仅用于展示。
    """
    # 与适应度函数相同的常量（本函数内部自持，避免影响上面流程）
    G_VECTOR = np.array([0, 0, -9.8])
    P_M1_START = np.array([20000.0, 0.0, 2000.0])
    V_M1_SPEED = 300.0
    P_FY1_START = np.array([17800.0, 0.0, 1800.0])
    P_DECOY = np.array([0.0, 0.0, 0.0])
    TRUE_TARGET_POINTS = [
        np.array([0.0, 200.0, 10.0]), np.array([0.0, 200.0, 0.0]),
        np.array([0.0, 193.0, 5.0])  # 用三点（顶/底/前缘）更清爽
    ]
    SMOKE_SINK_SPEED = 3.0
    WINDOW = 20.0
    DT_VIS = 0.05

    # 解码
    theta, v_fy1, t_release, t_fuse = solution
    rad = np.deg2rad(theta)
    dir_fy1_horizontal = np.array([np.cos(rad), np.sin(rad), 0])
    V_FY1_VECTOR = v_fy1 * dir_fy1_horizontal

    p_release = P_FY1_START + V_FY1_VECTOR * t_release
    p_detonation = p_release + V_FY1_VECTOR * t_fuse + 0.5 * G_VECTOR * (t_fuse ** 2)
    t_detonation = t_release + t_fuse

    # 导弹方向
    dir_m1 = P_DECOY - P_M1_START
    V_M1_VECTOR = V_M1_SPEED * dir_m1 / np.linalg.norm(dir_m1)

    # 采样时间段
    t0 = t_detonation
    t1 = t_detonation + WINDOW
    ts = np.arange(t0, t1, DT_VIS)

    missile_path = []
    cloud_path = []
    for t in ts:
        pm = P_M1_START + V_M1_VECTOR * t
        pc = p_detonation + np.array([0,0,-SMOKE_SINK_SPEED])*(t - t_detonation)
        missile_path.append(pm)
        cloud_path.append(pc)
    missile_path = np.array(missile_path)
    cloud_path = np.array(cloud_path)

    # 两个关键时刻：起爆 & 中点
    idx0 = 0
    idxm = len(ts)//2 if len(ts)>0 else 0
    Pm0 = missile_path[idx0]; Pc0 = cloud_path[idx0]
    Pmm = missile_path[idxm]; Pcm = cloud_path[idxm]

    # 绘图
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title)

    # 目标圆柱
    _draw_target_cylinder(ax, center=(0,200,0), radius=7.0, height=10.0, color='tab:cyan', alpha=0.25)

    # 轨迹（导弹/烟雾弹球心）
    ax.plot(missile_path[:,0], missile_path[:,1], missile_path[:,2], '-', lw=2.0, color='tab:blue', label='导弹轨迹')
    ax.plot(cloud_path[:,0], cloud_path[:,1], cloud_path[:,2], '-', lw=2.0, color='tab:green', label='烟雾弹球心轨迹')

    # 起爆 & 中点球体
    _sphere(ax, Pc0, r=10.0, color='gray', alpha=0.12, edgealpha=0.25)
    _sphere(ax, Pcm, r=10.0, color='gray', alpha=0.12, edgealpha=0.25)

    # 关键点标注
    ax.scatter(p_detonation[0], p_detonation[1], p_detonation[2], s=60, c='tab:red', marker='o', label='起爆点')
    ax.scatter(Pm0[0], Pm0[1], Pm0[2], s=40, c='tab:blue', marker='^', label='烟雾弹(起爆时刻)')
    ax.scatter(Pmm[0], Pmm[1], Pmm[2], s=40, c='navy', marker='^', label='烟雾弹(窗口中点)')

    # 三条视线（两帧都画）
    for T in TRUE_TARGET_POINTS:
        ax.plot([Pm0[0], T[0]], [Pm0[1], T[1]], [Pm0[2], T[2]], 'k-', alpha=0.5, lw=1.2)
        ax.plot([Pmm[0], T[0]], [Pmm[1], T[1]], [Pmm[2], T[2]], 'k--', alpha=0.5, lw=1.2)

    # 三个代表点
    ax.scatter([pt[0] for pt in TRUE_TARGET_POINTS],
               [pt[1] for pt in TRUE_TARGET_POINTS],
               [pt[2] for pt in TRUE_TARGET_POINTS],
               c='orange', s=35, marker='s', label='真目标')

    # 坐标轴/视觉优化
    # 根据轨迹自动范围，并额外留边
    # ... 其他绘图代码 ...

    # 坐标轴/视觉优化
    xs = np.hstack([missile_path[:, 0], cloud_path[:, 0], [0]])
    ys = np.hstack([missile_path[:, 1], cloud_path[:, 1], [200]])
    zs = np.hstack([missile_path[:, 2], cloud_path[:, 2], [0, 10]])
    pad = 30.0
    ax.set_xlim([xs.min() - pad, xs.max() + pad])
    ax.set_ylim([ys.min() - pad, ys.max() + pad])
    # ax.set_zlim([0, 2500])  # ← 移除这里

    ax.set_xlabel('X (m)');
    ax.set_ylabel('Y (m)');
    ax.set_zlabel('Z (m)')
    ax.grid(True, alpha=0.25)
    ax.view_init(elev=22, azim=-50)
    _set_axes_equal(ax)  # 先让三轴等比例

    # ✅ 在 _set_axes_equal 之后再强制设置 Z 轴范围
    ax.set_zlim(0, 2500)  # ← 确保 Z 轴从 0 到 2500

    ax.legend(loc='upper right', framealpha=0.9)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == '__main__':
    # --- 1. 定义问题边界和超参数 ---
    bounds_dict = {
        "lb": [90.0, 90.0, 0.05, 2.0],  # theta°, v, t_release, t_fuse
        "ub": [180.0, 120.0, 2.00, 5.0],
    }

    # 全局搜索(GA)参数
    GA_POP_SIZE = 160  # 原100 -> 160
    GA_GENERATIONS = 20  # 原50  -> 90
    GA_CROSSOVER_RATE = 0.85  # 原0.9 -> 0.85（略降，减少过早收敛）
    GA_MUTATION_RATE = 0.15  # 原0.1 -> 0.15（略升，防止卡死）

    # --- 2. 运行第一阶段：全局搜索 (GA) ---
    start_time = time.time()
    print("--- 第一阶段：全局搜索 (遗传算法) 开始 ---")
    ga_best_solution, ga_best_fitness, evolution_history = run_genetic_algorithm(
        bounds_dict, GA_POP_SIZE, GA_GENERATIONS, GA_CROSSOVER_RATE, GA_MUTATION_RATE
    )
    phase1_time = time.time()
    print(f"--- 第一阶段完成 (耗时: {phase1_time - start_time:.2f} 秒) ---")
    print(f"GA找到的初步最优时长为: {ga_best_fitness:.3f} s\n")
    print("初步最优策略为:")
    print(
        f"  - theta: {ga_best_solution[0]:.3f}, v_fy1: {ga_best_solution[1]:.3f}, t_release: {ga_best_solution[2]:.3f}, t_fuse: {ga_best_solution[3]:.3f}\n")

    # --- 3. 运行第二阶段：局部搜索 (Nelder-Mead) ---
    print("--- 第二阶段：局部精细搜索 (Nelder-Mead) 开始 ---")
    print("将GA找到的解作为局部搜索的初始点...")

    # 为scipy创建Bounds对象
    scipy_bounds = Bounds(bounds_dict["lb"], bounds_dict["ub"])

    # 调用scipy的minimize函数
    local_search_result = minimize(
        objective_for_scipy,
        x0=ga_best_solution,  # 关键：使用GA的结果作为初始猜测
        method='Nelder-Mead',
        bounds=scipy_bounds,
        options={'disp': True, 'maxiter': 200, 'adaptive': True}  # 显示过程，设置最大迭代次数
    )
    phase2_time = time.time()

    # --- 4. 输出最终结果 ---
    final_solution = local_search_result.x
    final_fitness = -local_search_result.fun  # 转换回最大化的值

    print(f"\n--- 第二阶段完成 (耗时: {phase2_time - phase1_time:.2f} 秒) ---")

    print("\n" + "=" * 60)
    print("混合优化完成！")
    print(f"GA初步结果: {ga_best_fitness:.3f} 秒 -> 局部搜索精调后: {final_fitness:.3f} 秒")
    print("=" * 60)
    print("最终最优策略参数如下:")
    print(f"  - FY1 飞行方向 (theta): {final_solution[0]:.3f} 度")
    print(f"  - FY1 飞行速度 (v_fy1): {final_solution[1]:.3f} m/s")
    print(f"  - 烟幕弹投放时间 (t_release): {final_solution[2]:.3f} 秒")
    print(f"  - 烟幕弹引信时间 (t_fuse): {final_solution[3]:.3f} 秒")
    print("=" * 60)

    # --- 5. 可视化结果 ---
    print("\n生成优化过程可视化...")

    # ☆ 将两张二维图合并为一张综合图
    # plot_summary_dashboard(evolution_history, ga_best_fitness, final_fitness, suptitle="优化结果总览")

    # 3. 动画展示最终优化方案的烟幕遮蔽效果
    print("生成烟幕遮蔽效果动画...")
    print("(提示：关闭动画窗口将继续显示下一个动画)")
    animate_smoke_effect(final_solution, "最终优化方案的烟幕遮蔽效果")

    # 4. 动画展示GA结果的烟幕遮蔽效果（供对比）
    print("生成GA结果的烟幕遮蔽效果动画...")
    animate_smoke_effect(ga_best_solution, "GA优化方案的烟幕遮蔽效果")

    # ★★★ 新增：美观的 3D 静态场景（两张图：最终方案 & GA 方案）
    print("绘制 3D 几何静态图（最终方案）...")
    plot_3d_scene(final_solution, title="最终优化方案")

    print("绘制 3D 几何静态图（GA 方案）...")
    plot_3d_scene(ga_best_solution, title="GA 最优方案")

    print("所有可视化完成！")
