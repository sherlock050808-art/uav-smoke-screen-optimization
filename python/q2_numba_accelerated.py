# -*- coding: utf-8 -*-
# 问题二：单枚烟幕弹投放策略优化（Numba JIT加速版）
# 使用numba.jit对适应度评估进行并行加速，大幅缩短求解时间

import numpy as np
import random
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize, Bounds
import matplotlib.animation as animation
from numba import jit, prange

# ==============================================================================
# 全局样式配置
# ==============================================================================
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'font.size': 10,
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold',
    'axes.titlepad': 15,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.8,
    'grid.linestyle': '--',
    'figure.dpi': 100,
    'figure.facecolor': 'white',
    'legend.framealpha': 0.9,
    'legend.edgecolor': 'lightgray',
    'legend.loc': 'upper right',
    'animation.interval': 80,
})


# ==============================================================================
# 使用Numba加速的适应度函数（保持原物理模型）
# ==============================================================================
@jit(nopython=True, cache=True, fastmath=True)
def shielding_time_fitness_function_numba(solution):
    """
    Numba加速的适应度函数：计算给定策略下的有效遮蔽时长
    输入: solution - [theta, v_fy1, t_release, t_fuse]
    输出: 适应度值 (遮蔽时长，越大越好)
    """
    theta, v_fy1, t_release, t_fuse = solution

    # 物理常量
    G_VECTOR = np.array([0.0, 0.0, -9.8])
    P_M1_START = np.array([20000.0, 0.0, 2000.0])
    V_M1_SPEED = 300.0
    P_FY1_START = np.array([17800.0, 0.0, 1800.0])
    P_DECOY = np.array([0.0, 0.0, 0.0])
    SMOKE_EFFECTIVE_DURATION = 20.0
    SMOKE_RADIUS = 10.0
    SMOKE_SINK_SPEED = 3.0
    DT = 0.05  # 增大步长以加速计算

    # 无人机速度向量
    rad = np.deg2rad(theta)
    dir_fy1_horizontal = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_FY1_VECTOR = v_fy1 * dir_fy1_horizontal

    # 导弹方向向量
    dir_m1 = P_DECOY - P_M1_START
    dir_m1_norm = np.sqrt(np.sum(dir_m1 ** 2))
    V_M1_VECTOR = V_M1_SPEED * dir_m1 / dir_m1_norm

    # 释放点和爆炸点
    p_release = P_FY1_START + V_FY1_VECTOR * t_release
    t_detonation = t_release + t_fuse
    p_detonation = p_release + V_FY1_VECTOR * t_fuse + 0.5 * G_VECTOR * (t_fuse ** 2)

    # 遮蔽时间计算
    total_shielding_time = 0.0
    simulation_start_time = t_detonation
    simulation_end_time = t_detonation + SMOKE_EFFECTIVE_DURATION

    # 预定义目标点
    target_points = np.array([
        [0.0, 200.0, 10.0],
        [0.0, 200.0, 0.0],
        [-7.0, 200.0, 5.0],
        [7.0, 200.0, 5.0],
        [0.0, 193.0, 5.0]
    ])

    # 时间步循环
    num_steps = int((simulation_end_time - simulation_start_time) / DT) + 1
    for i in range(num_steps):
        t_step = simulation_start_time + i * DT

        # 计算导弹和烟幕位置
        p_missile = P_M1_START + V_M1_VECTOR * t_step
        sink_offset = SMOKE_SINK_SPEED * (t_step - simulation_start_time)
        p_cloud = p_detonation + np.array([0.0, 0.0, -sink_offset])

        # 检查所有目标点
        all_shielded = True
        for j in range(len(target_points)):
            p_target = target_points[j]

            # 计算点到线段的最短距离
            ap = p_cloud - p_missile
            ab = p_target - p_missile
            ab_dot = np.dot(ab, ab)

            if ab_dot < 1e-12:  # 避免除以零
                closest_point = p_missile
            else:
                t_param = np.dot(ap, ab) / ab_dot
                if t_param < 0.0:
                    closest_point = p_missile
                elif t_param > 1.0:
                    closest_point = p_target
                else:
                    closest_point = p_missile + t_param * ab

            # 检查是否在烟幕半径内
            distance_sq = np.sum((closest_point - p_cloud) ** 2)
            if distance_sq > SMOKE_RADIUS ** 2:
                all_shielded = False
                break  # 提前退出，效率优化

        if all_shielded:
            total_shielding_time += DT

    return total_shielding_time


# 包装函数，用于兼容原有代码结构
def shielding_time_fitness_function(solution):
    fit = shielding_time_fitness_function_numba(solution)

    # 为动画生成必要的数据（简化版）
    shielding_data = []  # 这里可以添加数据生成逻辑，但为了速度先留空
    return fit, shielding_data


# ==============================================================================
# 高效的进化算法实现（不使用DEAP）
# ==============================================================================
class SimpleEvoAlgorithm:
    """高效的进化算法实现"""

    def __init__(self, bounds, pop_size=100, n_generations=50,
                 cx_prob=0.85, mut_prob=0.3, elite_size=2,
                 tourn_size=3, eta_cx=15.0, eta_mut=20.0):
        # 问题边界设置
        self.lb = np.array(bounds['lb'], dtype=np.float32)
        self.ub = np.array(bounds['ub'], dtype=np.float32)
        self.dim = len(self.lb)

        # 算法参数
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.elite_size = elite_size
        self.tourn_size = tourn_size
        self.eta_cx = eta_cx
        self.eta_mut = eta_mut

        # 历史记录
        self.gen_fitness = []
        self.best_history = []

    def initialize_population(self):
        """初始化种群"""
        pop = np.zeros((self.pop_size, self.dim))
        for i in range(self.dim):
            pop[:, i] = np.random.uniform(self.lb[i], self.ub[i], self.pop_size)
        return pop

    def evaluate_population(self, population):
        """评估种群并返回适应度"""
        return np.array([shielding_time_fitness_function_numba(ind) for ind in population])

    def selection_tournament(self, population, fitness):
        """锦标赛选择"""
        selected_indices = np.zeros(self.pop_size, dtype=int)

        for i in range(self.pop_size):
            # 随机选择参赛者
            participants = np.random.choice(len(population), size=self.tourn_size, replace=False)
            # 选择最优者
            winner = participants[np.argmax(fitness[participants])]
            selected_indices[i] = winner

        return population[selected_indices]

    def crossover_sbx(self, parent1, parent2):
        """模拟二进制交叉（SBX）"""
        if np.random.random() > self.cx_prob:
            return parent1.copy(), parent2.copy()

        child1 = np.zeros(self.dim)
        child2 = np.zeros(self.dim)

        for i in range(self.dim):
            u = np.random.random()
            if u <= 0.5:
                beta = (2 * u) ** (1 / (self.eta_cx + 1))
            else:
                beta = (1 / (2 - 2 * u)) ** (1 / (self.eta_cx + 1))

            child1[i] = 0.5 * ((1 + beta) * parent1[i] + (1 - beta) * parent2[i])
            child2[i] = 0.5 * ((1 - beta) * parent1[i] + (1 + beta) * parent2[i])

            # 确保在边界内
            child1[i] = np.clip(child1[i], self.lb[i], self.ub[i])
            child2[i] = np.clip(child2[i], self.lb[i], self.ub[i])

        return child1, child2

    def mutation_poly(self, individual):
        """多项式变异"""
        mutated = individual.copy()

        for i in range(self.dim):
            if np.random.random() < self.mut_prob:
                u = np.random.random()
                if u <= 0.5:
                    delta = (2 * u) ** (1 / (self.eta_mut + 1)) - 1
                else:
                    delta = 1 - (2 - 2 * u) ** (1 / (self.eta_mut + 1))

                # 应用变异
                mutated[i] += delta * (self.ub[i] - self.lb[i])
                mutated[i] = np.clip(mutated[i], self.lb[i], self.ub[i])

        return mutated

    def run(self):
        """运行优化算法"""
        # 初始化种群
        population = self.initialize_population()
        fitness = self.evaluate_population(population)

        # 记录初始状态
        best_fitness = np.max(fitness)
        best_index = np.argmax(fitness)
        best_solution = population[best_index].copy()
        print(f"初始种群, 最佳适应度: {best_fitness:.3f}秒")
        self.best_history.append(best_fitness)
        self.gen_fitness.append(fitness)

        # 主循环
        for gen in range(1, self.n_generations + 1):
            # 1. 保留精英
            elite_indices = np.argpartition(fitness, -self.elite_size)[-self.elite_size:]
            elites = population[elite_indices].copy()
            elite_fitness = fitness[elite_indices].copy()

            # 2. 选择
            selected = self.selection_tournament(population, fitness)

            # 3. 交叉和变异
            new_population = []
            i = 0
            while len(new_population) < self.pop_size - self.elite_size:
                # 选择父代
                parent1 = selected[i]
                i = (i + 1) % self.pop_size
                parent2 = selected[i]
                i = (i + 1) % self.pop_size

                # 交叉
                child1, child2 = self.crossover_sbx(parent1, parent2)

                # 变异
                child1 = self.mutation_poly(child1)
                child2 = self.mutation_poly(child2)

                # 添加到新种群
                new_population.append(child1)
                if len(new_population) < self.pop_size - self.elite_size:
                    new_population.append(child2)

            # 4. 合并种群（新群体 + 精英）
            population = np.vstack((np.array(new_population), elites))

            # 5. 评估（只评估新个体）
            new_indices = np.arange(len(elites), len(population))
            fitness_new = self.evaluate_population(population[new_indices])
            fitness[new_indices] = fitness_new

            # 6. 更新最佳解
            current_best_fitness = np.max(fitness)
            if current_best_fitness > best_fitness:
                best_index = np.argmax(fitness)
                best_solution = population[best_index].copy()
                best_fitness = current_best_fitness

            # 7. 记录历史
            self.best_history.append(best_fitness)
            self.gen_fitness.append(fitness.copy())

            # 8. 显示进度
            avg_fitness = np.mean(fitness)
            print(f"生成 {gen}/{self.n_generations}, 最佳: {best_fitness:.3f}秒, 平均: {avg_fitness:.3f}秒")

        return best_solution, best_fitness, population

    def plot_evolution(self):
        """绘制进化过程"""
        generations = list(range(len(self.best_history)))
        avg_fitness = [np.mean(fits) for fits in self.gen_fitness]

        plt.figure(figsize=(10, 6))
        plt.plot(generations, self.best_history, 'b-', label="最佳适应度")
        plt.plot(generations, avg_fitness, 'g-', label="平均适应度")
        plt.xlabel("代数")
        plt.ylabel("遮蔽时间(秒)")
        plt.title("进化过程")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("evolution_progress.png", dpi=150)
        plt.show()


# ==============================================================================
# 局部搜索 - SciPy Nelder-Mead
# ==============================================================================
def objective_for_scipy(solution):
    """
    scipy.optimize.minimize 需要一个最小化的目标函数,
    所以我们返回适应度函数的负值。
    """
    fit = shielding_time_fitness_function_numba(solution)
    return -fit


# ==============================================================================
# 可视化功能
# ==============================================================================
def plot_evolution_history(history):
    """绘制遗传算法进化历史"""
    plt.figure(figsize=(10, 6))
    plt.plot(history['generation'], history['best_fitness'], label='每代最优适应度', color='blue')
    plt.plot(history['generation'], history['avg_fitness'], label='每代平均适应度', color='orange', alpha=0.7)
    plt.xlabel('进化代数')
    plt.ylabel('遮蔽时长 (秒)')
    plt.title('遗传算法进化过程')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_shielding_comparison(ga_fitness, final_fitness):
    """对比GA和最终优化结果的遮蔽时长"""
    plt.figure(figsize=(8, 5))
    bars = plt.bar(['遗传算法结果', '局部搜索优化后'], [ga_fitness, final_fitness],
                   color=['lightblue', 'green'])
    plt.ylabel('有效遮蔽时长 (秒)')
    plt.title('优化结果对比')
    plt.grid(axis='y', alpha=0.3)

    # 在柱状图上添加数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                 f'{height:.3f} s', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()


def animate_smoke_effect_simple(solution, title="烟幕遮蔽效果模拟"):
    """简化的动画函数，用于快速展示效果"""
    # 解码参数
    theta, v_fy1, t_release, t_fuse = solution

    # 物理常量
    G_VECTOR = np.array([0.0, 0.0, -9.8])
    P_M1_START = np.array([20000.0, 0.0, 2000.0])
    V_M1_SPEED = 300.0
    P_FY1_START = np.array([17800.0, 0.0, 1800.0])
    P_DECOY = np.array([0.0, 0.0, 0.0])
    TRUE_TARGET_POINTS = [
        np.array([0.0, 200.0, 10.0]), np.array([0.0, 200.0, 0.0]),
        np.array([-7.0, 200.0, 5.0]), np.array([7.0, 200.0, 5.0]),
        np.array([0.0, 193.0, 5.0])
    ]
    SMOKE_RADIUS = 10.0
    SMOKE_SINK_SPEED = 3.0
    SMOKE_DURATION = 20.0
    DT_ANIM = 0.5  # 动画时间步长，简化计算

    # 无人机速度向量
    rad = np.deg2rad(theta)
    dir_fy1_horizontal = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_FY1_VECTOR = v_fy1 * dir_fy1_horizontal

    # 导弹方向向量
    dir_m1 = P_DECOY - P_M1_START
    V_M1_VECTOR = V_M1_SPEED * dir_m1 / np.linalg.norm(dir_m1)

    # 关键点和时间
    p_release = P_FY1_START + V_FY1_VECTOR * t_release
    t_detonation = t_release + t_fuse
    p_detonation = p_release + V_FY1_VECTOR * t_fuse + 0.5 * G_VECTOR * (t_fuse ** 2)

    # 计算动画时间范围
    t_start = max(0, t_detonation - 2.0)  # 提前一点开始
    t_end = t_detonation + SMOKE_DURATION
    t_values = np.arange(t_start, t_end + DT_ANIM, DT_ANIM)

    # 预计算轨迹
    missile_traj = []
    cloud_traj = []
    for t in t_values:
        # 导弹位置
        p_missile = P_M1_START + V_M1_VECTOR * t
        missile_traj.append(p_missile)

        # 烟幕位置
        if t >= t_detonation:
            sink_offset = SMOKE_SINK_SPEED * (t - t_detonation)
            p_cloud = p_detonation + np.array([0.0, 0.0, -sink_offset])
            cloud_traj.append(p_cloud)
        else:
            cloud_traj.append(np.array([np.nan, np.nan, np.nan]))

    missile_traj = np.array(missile_traj)
    cloud_traj = np.array(cloud_traj)

    # 创建图形
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title)

    # 绘制目标点和关键点
    for point in TRUE_TARGET_POINTS:
        ax.scatter(point[0], point[1], point[2], c='green', marker='^', s=50)
    ax.scatter(p_release[0], p_release[1], p_release[2], c='purple', s=80, marker='o')
    ax.scatter(p_detonation[0], p_detonation[1], p_detonation[2], c='red', s=80, marker='o')

    # 初始化轨迹线
    missile_line, = ax.plot([], [], [], 'b-', lw=2, label='导弹轨迹')
    cloud_line, = ax.plot([], [], [], 'g-', lw=2, label='烟幕轨迹')
    missile_point, = ax.plot([], [], [], 'bo', ms=8, label='导弹当前位置')
    cloud_point, = ax.plot([], [], [], 'go', ms=10, label='烟幕当前位置')

    # 设置坐标轴范围
    all_x = np.concatenate([missile_traj[:, 0], cloud_traj[:, 0], [p[0] for p in TRUE_TARGET_POINTS]])
    all_y = np.concatenate([missile_traj[:, 1], cloud_traj[:, 1], [p[1] for p in TRUE_TARGET_POINTS]])
    all_z = np.concatenate([missile_traj[:, 2], cloud_traj[:, 2], [p[2] for p in TRUE_TARGET_POINTS]])

    ax.set_xlim(np.nanmin(all_x) - 50, np.nanmax(all_x) + 50)
    ax.set_ylim(np.nanmin(all_y) - 50, np.nanmax(all_y) + 50)
    ax.set_zlim(np.nanmin(all_z) - 50, np.nanmax(all_z) + 50)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend()

    # 动画更新函数
    def update(frame):
        # 更新导弹轨迹和位置
        missile_line.set_data(missile_traj[:frame, 0], missile_traj[:frame, 1])
        missile_line.set_3d_properties(missile_traj[:frame, 2])
        missile_point.set_data([missile_traj[frame, 0]], [missile_traj[frame, 1]])
        missile_point.set_3d_properties([missile_traj[frame, 2]])

        # 更新烟幕轨迹和位置
        if frame >= np.where(t_values >= t_detonation)[0][0]:
            valid_frame = frame - np.where(t_values >= t_detonation)[0][0]
            cloud_line.set_data(cloud_traj[:valid_frame, 0], cloud_traj[:valid_frame, 1])
            cloud_line.set_3d_properties(cloud_traj[:valid_frame, 2])
            cloud_point.set_data([cloud_traj[valid_frame, 0]], [cloud_traj[valid_frame, 1]])
            cloud_point.set_3d_properties([cloud_traj[valid_frame, 2]])

        return missile_line, missile_point, cloud_line, cloud_point

    # 创建动画
    ani = animation.FuncAnimation(fig, update, frames=len(t_values),
                                  interval=100, blit=True, repeat=False)

    plt.tight_layout()
    plt.show()
    return ani


def plot_3d_scene(solution, title="3D 场景可视化"):
    """
    漂亮的 3D 静态可视化
    """
    # 解码参数
    theta, v_fy1, t_release, t_fuse = solution

    # 物理常量
    G_VECTOR = np.array([0.0, 0.0, -9.8])
    P_M1_START = np.array([20000.0, 0.0, 2000.0])
    V_M1_SPEED = 300.0
    P_FY1_START = np.array([17800.0, 0.0, 1800.0])
    P_DECOY = np.array([0.0, 0.0, 0.0])
    TRUE_TARGET_POINTS = np.array([
        [0.0, 200.0, 10.0],
        [0.0, 200.0, 0.0],
        [-7.0, 200.0, 5.0],
        [7.0, 200.0, 5.0],
        [0.0, 193.0, 5.0]
    ])
    SMOKE_SINK_SPEED = 3.0
    SMOKE_DURATION = 20.0

    # 无人机速度向量
    rad = np.deg2rad(theta)
    dir_fy1_horizontal = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_FY1_VECTOR = v_fy1 * dir_fy1_horizontal

    # 导弹方向向量
    dir_m1 = P_DECOY - P_M1_START
    V_M1_VECTOR = V_M1_SPEED * dir_m1 / np.linalg.norm(dir_m1)

    # 关键点和时间
    p_release = P_FY1_START + V_FY1_VECTOR * t_release
    t_detonation = t_release + t_fuse
    p_detonation = p_release + V_FY1_VECTOR * t_fuse + 0.5 * G_VECTOR * (t_fuse ** 2)

    # 采样时间点
    t_samples = np.linspace(t_detonation, t_detonation + SMOKE_DURATION / 2, 3)

    # 计算轨迹
    missile_positions = []
    cloud_positions = []
    for t in t_samples:
        missile_positions.append(P_M1_START + V_M1_VECTOR * t)
        sink_offset = SMOKE_SINK_SPEED * (t - t_detonation)
        cloud_positions.append(p_detonation + np.array([0.0, 0.0, -sink_offset]))

    missile_positions = np.array(missile_positions)
    cloud_positions = np.array(cloud_positions)

    # 创建图形
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title, fontsize=14, fontweight='bold')

    # 绘制目标点
    ax.scatter(TRUE_TARGET_POINTS[:, 0], TRUE_TARGET_POINTS[:, 1], TRUE_TARGET_POINTS[:, 2],
               c='orange', marker='^', s=100, label='目标点', edgecolors='black')

    # 绘制关键点
    ax.scatter(p_release[0], p_release[1], p_release[2],
               c='purple', marker='o', s=120, label='投放点')
    ax.scatter(p_detonation[0], p_detonation[1], p_detonation[2],
               c='red', marker='*', s=200, label='起爆点')

    # 绘制导弹轨迹
    ax.plot(missile_positions[:, 0], missile_positions[:, 1], missile_positions[:, 2],
            'b-', lw=3, label='导弹轨迹')
    ax.scatter(missile_positions[:, 0], missile_positions[:, 1], missile_positions[:, 2],
               c='blue', s=80, marker='o')

    # 绘制烟幕轨迹
    ax.plot(cloud_positions[:, 0], cloud_positions[:, 1], cloud_positions[:, 2],
            'g--', lw=2, label='烟幕轨迹')
    ax.scatter(cloud_positions[:, 0], cloud_positions[:, 1], cloud_positions[:, 2],
               c='green', s=60, marker='s')

    # 绘制烟幕球体（简化表示）
    for i, cloud_pos in enumerate(cloud_positions):
        u, v = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
        x = 10 * np.cos(u) * np.sin(v) + cloud_pos[0]
        y = 10 * np.sin(u) * np.sin(v) + cloud_pos[1]
        z = 10 * np.cos(v) + cloud_pos[2]
        ax.plot_wireframe(x, y, z, color='gray', alpha=0.2, linewidth=0.5)

    # 设置坐标轴
    all_x = np.concatenate([missile_positions[:, 0], cloud_positions[:, 0], TRUE_TARGET_POINTS[:, 0]])
    all_y = np.concatenate([missile_positions[:, 1], cloud_positions[:, 1], TRUE_TARGET_POINTS[:, 1]])
    all_z = np.concatenate([missile_positions[:, 2], cloud_positions[:, 2], TRUE_TARGET_POINTS[:, 2]])

    ax.set_xlim(np.min(all_x) - 100, np.max(all_x) + 100)
    ax.set_ylim(np.min(all_y) - 100, np.max(all_y) + 100)
    ax.set_zlim(np.min(all_z) - 50, np.max(all_z) + 50)

    ax.set_xlabel('X (m)', fontweight='bold')
    ax.set_ylabel('Y (m)', fontweight='bold')
    ax.set_zlabel('Z (m)', fontweight='bold')

    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# 主程序
# ==============================================================================
if __name__ == '__main__':
    # --- 1. 定义问题边界和超参数 ---
    bounds_dict = {
        "lb": [175.0, 90.0, 0.05, 2.0],
        "ub": [180.0, 120.0, 2.00, 5.0],
    }

    # --- 2. 运行第一阶段：高效进化算法 ---
    start_time = time.time()
    print("--- 第一阶段：全局搜索 (高效进化算法) 开始 ---")

    # 创建高效进化算法实例
    evo = SimpleEvoAlgorithm(
        bounds_dict,
        pop_size=100,  # 种群大小
        n_generations=30,  # 代数（减少以提高速度）
        cx_prob=0.85,  # 交叉概率
        mut_prob=0.25,  # 变异概率
        elite_size=3,  # 保留精英数量
        tourn_size=3,  # 锦标赛大小
    )

    # 运行优化
    ga_best_solution, ga_best_fitness, final_population = evo.run()

    phase1_time = time.time()
    print(f"--- 第一阶段完成 (耗时: {phase1_time - start_time:.2f} 秒) ---")
    print(f"找到的初步最优时长为: {ga_best_fitness:.3f} 秒")
    print("初步最优策略为:")
    print(f"  - theta: {ga_best_solution[0]:.3f}°, v_fy1: {ga_best_solution[1]:.3f} m/s")
    print(f"  - t_release: {ga_best_solution[2]:.3f} s, t_fuse: {ga_best_solution[3]:.3f} s\n")

    # --- 3. 运行第二阶段：局部搜索 ---
    print("--- 第二阶段：局部精细搜索 (Nelder-Mead) 开始 ---")

    # 为scipy创建Bounds对象
    scipy_bounds = Bounds(bounds_dict["lb"], bounds_dict["ub"])

    # 调用scipy的minimize函数
    local_search_result = minimize(
        objective_for_scipy,
        x0=ga_best_solution,
        method='Nelder-Mead',
        bounds=scipy_bounds,
        options={'disp': True, 'maxiter': 100, 'adaptive': True}
    )

    phase2_time = time.time()

    # --- 4. 输出最终结果 ---
    final_solution = local_search_result.x
    final_fitness = -local_search_result.fun

    print(f"\n--- 第二阶段完成 (耗时: {phase2_time - phase1_time:.2f} 秒) ---")
    print("\n" + "=" * 60)
    print("混合优化完成！")
    print(f"初步结果: {ga_best_fitness:.3f} 秒 -> 精调后: {final_fitness:.3f} 秒")
    print("=" * 60)
    print("最终最优策略参数:")
    print(f"  - FY1 飞行方向 (theta): {final_solution[0]:.3f} 度")
    print(f"  - FY1 飞行速度 (v_fy1): {final_solution[1]:.3f} m/s")
    print(f"  - 烟幕弹投放时间 (t_release): {final_solution[2]:.3f} 秒")
    print(f"  - 烟幕弹引信时间 (t_fuse): {final_solution[3]:.3f} 秒")
    print("=" * 60)

    # --- 5. 可视化结果 ---
    print("\n生成优化过程可视化...")

    # 绘制进化过程
    evo.plot_evolution()

    # 简化的3D场景可视化
    plot_3d_scene(final_solution, "最终优化方案 - 3D场景")
    plot_3d_scene(ga_best_solution, "GA优化方案 - 3D场景")

    # 简化的动画展示
    print("生成简化版烟幕遮蔽效果动画...")
    animate_smoke_effect_simple(final_solution, "最终方案 - 简化动画")

    total_time = time.time() - start_time
    minutes, seconds = divmod(total_time, 60)
    print(f"\n总运行时间: {int(minutes)}分{seconds:.1f}秒")
    print("优化完成！")
