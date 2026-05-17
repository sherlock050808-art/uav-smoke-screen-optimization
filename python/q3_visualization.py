# -*- coding: utf-8 -*-
# 问题三：三维烟幕遮蔽效果动态可视化
# 绘制导弹轨迹、烟幕云团球心轨迹、遮蔽判定结果的3D动画

# -*- coding: utf-8 -*-
import numpy as np
import time
import math
import matplotlib.pyplot as plt
from matplotlib import animation

# ===== 全局美化 =====
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']   # 中文
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.labelweight'] = 'bold'               # 标签加粗
plt.rcParams['axes.titleweight'] = 'bold'               # 标题加粗
plt.rcParams.update({
    'figure.dpi': 110,
    'legend.framealpha': 0.9,
    'grid.linestyle': '--',
    'grid.alpha': 0.3,
})

# ===== 物理/几何常量 =====
G_VECTOR = np.array([0.0, 0.0, -9.8])
V_M1_SPEED = 300.0
P_M1_START = np.array([20000.0, 0.0, 2000.0])
P_DECOY    = np.array([0.0, 0.0, 0.0])     # 假目标（导弹指向）
P_FY1_START= np.array([17800.0, 0.0, 1800.0])

SMOKE_R    = 10.0
SMOKE_SINK = 3.0
SMOKE_LIFE = 20.0

# 判定点（此处用 5 个代表点；如需“三点法”，把列表改成那三个点即可）
TRUE_TARGET_POINTS = [
    np.array([0.0, 200.0, 10.0]),  # 上圆心
    np.array([0.0, 200.0, 0.0]),   # 下圆心
    np.array([-7.0, 200.0, 5.0]),  # 左缘
    np.array([ 7.0, 200.0, 5.0]),  # 右缘
    np.array([ 0.0, 193.0, 5.0]),  # 前缘
]

# ===== 工具函数 =====
def line_segment_distance_point(A, B0, B1):
    """点A到线段[B0, B1]的最短距离的平方，以及最近点"""
    AB = B1 - B0
    AP = A  - B0
    denom = np.dot(AB, AB)
    if denom < 1e-12:
        t = 0.0
        closest = B0
    else:
        t = np.dot(AP, AB) / denom
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        closest = B0 + t * AB
    d2 = np.dot(A - closest, A - closest)
    return d2, closest

def clamp(x, lb, ub):
    return np.minimum(np.maximum(x, lb), ub)

# ===== 遮蔽评估（多弹并集）=====
def multi_bomb_fitness(solution, dt=0.06, penalty_lambda=0.0, return_timeline=False):
    """
    solution: [theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3]
    返回：遮蔽并集时长（秒）；可选返回时间线数据用于可视化
    """
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = solution
    # UAV 方向与速度
    rad = np.deg2rad(theta)
    u_dir = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_UAV = v * u_dir

    # 三枚弹的释放与起爆
    t_r = np.array([t_r1, t_r1 + dtr2, t_r1 + dtr2 + dtr3])
    t_f = np.array([t_f1, t_f2, t_f3])
    t_b = t_r + t_f

    # 起爆点（释放点 + 走 t_f + 重力）
    p_rel = P_FY1_START + V_UAV * t_r.reshape(-1,1)
    p_det = p_rel + V_UAV * t_f.reshape(-1,1) + 0.5 * G_VECTOR * (t_f**2).reshape(-1,1)

    # 简要硬约束：起爆高度、时间有效性
    # （也可继续加入：UAV速度范围、释放时刻>=0、导弹未过原点等，统一进罚）
    viol = 0.0
    # 起爆高度小于 0 直接罚（云团在地下）
    for i in range(3):
        if p_det[i,2] < 0.0:
            viol += (0.0 - p_det[i,2])**2 + 10.0  # 额外常数罚抬高惩罚
    # 间隔至少 1s
    if dtr2 < 1.0: viol += (1.0 - dtr2)**2 + 5.0
    if dtr3 < 1.0: viol += (1.0 - dtr3)**2 + 5.0
    # 释放时刻不得为负
    if t_r1 < 0.0: viol += (0.0 - t_r1)**2 + 5.0

    # 导弹轨迹方向
    dM = P_DECOY - P_M1_START
    V_M = V_M1_SPEED * dM / np.linalg.norm(dM)

    # 模拟窗口：3个起爆的最小开始，到最大结束
    t0 = float(np.min(t_b))
    t1 = float(np.max(t_b + SMOKE_LIFE))
    if t1 <= t0:
        return 0.0 if not return_timeline else (0.0, [])

    # 时间线
    total = 0.0
    tl = [] if return_timeline else None

    t = t0
    # 主循环
    while t < t1 - 1e-12:
        # 导弹位置
        p_m = P_M1_START + V_M * t

        # 三枚弹是否有效遮蔽任一点（并集）
        covered = False
        for i in range(3):
            if (t >= t_b[i]) and (t < t_b[i] + SMOKE_LIFE):
                # 云团球心位置（匀速下沉）
                p_c = p_det[i] + np.array([0.0, 0.0, -SMOKE_SINK]) * (t - t_b[i])

                # “三/多点都被挡”——对所有代表点检查 LOS 是否被半径覆盖
                all_ok = True
                for T in TRUE_TARGET_POINTS:
                    d2, _ = line_segment_distance_point(p_c, p_m, T)
                    if d2 > SMOKE_R**2 + 1e-12:
                        all_ok = False
                        break
                if all_ok:
                    covered = True
                    break

        if covered:
            total += dt
        if return_timeline:
            tl.append({
                't': t,
                'covered': covered,
                # 可按需再存更多（将来做动画时再算也行）
            })
        t += dt

    # 罚项（可行性优先）
    if penalty_lambda > 0.0 and viol > 0.0:
        total = max(0.0, total - penalty_lambda * viol)

    return (total, tl) if return_timeline else total

# ===== 自适应罚项调度 =====
def penalty_schedule(gen, G, lam_min=0.0, lam_max=50.0):
    """代际自适应罚强度：前松后严"""
    a = gen / max(1, G-1)
    return lam_min + (lam_max - lam_min) * a

# ===== GA + SA（Memetic）=====
def run_memetic_ga(bounds_lb, bounds_ub,
                   pop=120, gens=25, elite_rate=0.1,
                   cx_rate=0.9, mut_rate=0.15,
                   mut_scale=0.05,            # 变异幅度：边界跨度的 5%
                   seed=2025,
                   dt_coarse=0.06, dt_fine=0.035,  # 多尺度 dt
                   sa_elite_rate=0.10,       # 每代做 SA 的精英比例
                   sa_steps=20, sa_alpha=0.9,
                   sa_sigma=0.02             # SA 邻域尺度（边界 2%）
                   ):
    rng = np.random.default_rng(seed)
    lb = np.array(bounds_lb, dtype=float)
    ub = np.array(bounds_ub, dtype=float)
    span = ub - lb
    dim = len(lb)

    # 初始化（按经验对某些维度可做偏置，这里统一均匀）
    X = lb + rng.random((pop, dim)) * span

    # 逻辑修复（Δt >= 1）
    def logical_fix(x):
        y = x.copy()
        y[3] = max(y[3], 1.0)  # dtr2
        y[4] = max(y[4], 1.0)  # dtr3
        return y

    X = np.array([logical_fix(x) for x in X])

    # 评估器（多尺度 dt & 自适应罚）
    def eval_pop(X, gen_idx):
        lam = penalty_schedule(gen_idx, gens)
        dt  = dt_coarse if gen_idx < gens//2 else dt_fine
        vals = np.empty(len(X), dtype=float)
        for i, x in enumerate(X):
            vals[i] = multi_bomb_fitness(x, dt=dt, penalty_lambda=lam)
        return vals

    # 交叉（SBX 简化版：算术交叉）
    def crossover(p1, p2):
        if rng.random() < cx_rate:
            alpha = rng.random(dim)
            c1 = alpha * p1 + (1.0 - alpha) * p2
            c2 = (1.0 - alpha) * p1 + alpha * p2
        else:
            c1, c2 = p1.copy(), p2.copy()
        return c1, c2

    # 变异（高斯）
    def mutate(x):
        y = x.copy()
        for k in range(dim):
            if rng.random() < mut_rate:
                y[k] += rng.normal(0.0, mut_scale * span[k])
        y = clamp(y, lb, ub)
        y = logical_fix(y)
        return y

    # 选择（锦标赛）
    def select_idx(fit, k=3):
        idx = rng.integers(0, len(fit), size=k)
        best = idx[np.argmax(fit[idx])]
        return best

    hist_best, hist_avg = [], []
    best_x, best_f = None, -1.0

    t0 = time.time()
    for g in range(gens):
        fit = eval_pop(X, g)
        # 记录
        b_idx = int(np.argmax(fit))
        if fit[b_idx] > best_f:
            best_f = fit[b_idx]
            best_x = X[b_idx].copy()
        hist_best.append(float(np.max(fit)))
        hist_avg.append(float(np.mean(fit)))

        print(f"[GA] gen {g+1:02d}/{gens}  best={np.max(fit):.3f} s, avg={np.mean(fit):.3f} s")

        # ====== SA 微调（对精英）======
        E = max(1, int(pop * sa_elite_rate))
        elite_idx = np.argsort(-fit)[:E]
        lam_sa = penalty_schedule(g, gens)          # 与 GA 同步的罚强度
        dt_sa  = dt_fine                             # SA 用细 dt
        sigma  = sa_sigma * span

        for idx in elite_idx:
            x_cur = X[idx].copy()
            f_cur = multi_bomb_fitness(x_cur, dt=dt_sa, penalty_lambda=lam_sa)
            T = max(0.2, np.std(fit[:max(2,E)]) * 0.5)  # 初温：与该代适应度波动挂钩
            for _ in range(sa_steps):
                # 高斯邻域
                y = x_cur + rng.normal(0.0, sigma, size=dim)
                y = clamp(y, lb, ub)
                y = logical_fix(y)
                f_new = multi_bomb_fitness(y, dt=dt_sa, penalty_lambda=lam_sa)
                if (f_new >= f_cur) or (rng.random() < math.exp((f_new - f_cur) / max(1e-6, T))):
                    x_cur, f_cur = y, f_new
                T *= sa_alpha
            # 回填
            if f_cur > fit[idx]:
                X[idx] = x_cur
                fit[idx] = f_cur
                if f_cur > best_f:
                    best_f, best_x = f_cur, x_cur.copy()

        # ====== 生成下一代 ======
        # 精英保留
        newX = [best_x.copy()]
        # 其余通过选择/交叉/变异
        while len(newX) < pop:
            p1 = X[select_idx(fit)]
            p2 = X[select_idx(fit)]
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1)
            if len(newX) < pop:
                newX.append(c1)
            c2 = mutate(c2)
            if len(newX) < pop:
                newX.append(c2)
        X = np.array(newX)

    t1 = time.time()
    print(f"\nMemetic GA done in {t1 - t0:.2f}s. Best = {best_f:.3f} s")
    return best_x, best_f, {'best': hist_best, 'avg': hist_avg}

# ====== 可视化：进化曲线 ======
def plot_evolution(hist):
    plt.figure(figsize=(8,5))
    plt.plot(hist['best'], lw=2, label='每代最优')
    plt.plot(hist['avg'], lw=2, label='每代平均')
    plt.xlabel('代数')
    plt.ylabel('有效遮蔽时长 / s')
    plt.title('GA+SA 进化过程')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ====== 可视化：遮蔽甘特图（时间轴）======
def plot_coverage_timeline(sol, dt=0.03):
    val, tl = multi_bomb_fitness(sol, dt=dt, penalty_lambda=0.0, return_timeline=True)
    ts = np.array([d['t'] for d in tl])
    cs = np.array([1 if d['covered'] else 0 for d in tl])

    # 连续区段
    segments = []
    in_seg = False
    start = None
    for i in range(len(cs)):
        if cs[i] == 1 and not in_seg:
            in_seg = True
            start = ts[i]
        if cs[i] == 0 and in_seg:
            in_seg = False
            segments.append((start, ts[i]))
    if in_seg:
        segments.append((start, ts[-1]))

    plt.figure(figsize=(9,2.8))
    for a,b in segments:
        plt.barh([0], [b-a], left=a, height=0.5, color='tab:green', edgecolor='k', alpha=0.7)
    plt.yticks([0], ['并集遮蔽'])
    plt.xlabel('时间 / s')
    plt.title(f'遮蔽时间轴（并集）  总遮蔽 ≈ {val:.2f}s')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()

# ====== 3D 静态：导弹轨迹 + 三云团球心轨迹 + 目标圆柱 ======
def _draw_target_cylinder(ax, center=(0,200,0), radius=7.0, height=10.0, color='tab:cyan', alpha=0.25):
    x0,y0,z0 = center
    z = np.linspace(z0, z0+height, 24)
    th= np.linspace(0, 2*np.pi, 60)
    TH,ZZ = np.meshgrid(th, z)
    X = x0 + radius*np.cos(TH)
    Y = y0 + radius*np.sin(TH)
    ax.plot_surface(X,Y,ZZ, color=color, alpha=alpha, linewidth=0)

def plot_3d_scene(sol, dt=0.04, window_extend=2.0, title='3D 场景示意'):
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = sol
    rad = np.deg2rad(theta)
    V_UAV = v * np.array([np.cos(rad), np.sin(rad), 0.0])
    t_r = np.array([t_r1, t_r1+dtr2, t_r1+dtr2+dtr3])
    t_f = np.array([t_f1, t_f2, t_f3])
    t_b = t_r + t_f
    p_rel = P_FY1_START + V_UAV * t_r.reshape(-1,1)
    p_det = p_rel + V_UAV * t_f.reshape(-1,1) + 0.5 * G_VECTOR * (t_f**2).reshape(-1,1)

    dM = P_DECOY - P_M1_START
    V_M = V_M1_SPEED * dM / np.linalg.norm(dM)

    t0 = float(np.min(t_b))
    t1 = float(np.max(t_b + SMOKE_LIFE)) + window_extend
    ts = np.arange(t0, t1, dt)
    mis = np.array([P_M1_START + V_M * t for t in ts])
    clouds = []
    for i in range(3):
        ci = np.array([p_det[i] + np.array([0,0,-SMOKE_SINK])*(t - t_b[i]) for t in ts])
        clouds.append(ci)

    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title)
    _draw_target_cylinder(ax)

    # 导弹轨迹
    ax.plot(mis[:,0], mis[:,1], mis[:,2], '-', color='tab:blue', lw=2, label='导弹')
    colors = ['tab:green','tab:orange','tab:red']
    for i,ci in enumerate(clouds):
        ax.plot(ci[:,0], ci[:,1], ci[:,2], '-', color=colors[i], lw=2, label=f'云团{i+1} 球心')

    # 起爆点
    ax.scatter(p_det[:,0], p_det[:,1], p_det[:,2], s=60, c=colors, edgecolors='k', label='起爆点')

    # 代表点
    ax.scatter([p[0] for p in TRUE_TARGET_POINTS],
               [p[1] for p in TRUE_TARGET_POINTS],
               [p[2] for p in TRUE_TARGET_POINTS],
               c='gold', marker='^', s=60, edgecolors='k', label='目标代表点')

    # 轴范围
    xs = np.hstack([mis[:,0]] + [c[:,0] for c in clouds] + [np.array([0])])
    ys = np.hstack([mis[:,1]] + [c[:,1] for c in clouds] + [np.array([200])])
    zs = np.hstack([mis[:,2]] + [c[:,2] for c in clouds] + [np.array([0,10])])
    pad = 30.0
    ax.set_xlim(xs.min()-pad, xs.max()+pad)
    ax.set_ylim(ys.min()-pad, ys.max()+pad)
    ax.set_zlim(max(-10, zs.min()-pad), zs.max()+pad)
    ax.view_init(elev=22, azim=-50)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()

# ====== 3D 动画：三云团 + 导弹 ======
def animate_multi_bomb(sol, dt_anim=0.08, title='三弹协同遮蔽动画'):
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = sol
    rad = np.deg2rad(theta)
    V_UAV = v * np.array([np.cos(rad), np.sin(rad), 0.0])
    t_r = np.array([t_r1, t_r1+dtr2, t_r1+dtr3+dtr2])
    t_f = np.array([t_f1, t_f2, t_f3])
    t_b = t_r + t_f
    p_rel = P_FY1_START + V_UAV * t_r.reshape(-1,1)
    p_det = p_rel + V_UAV * t_f.reshape(-1,1) + 0.5 * G_VECTOR * (t_f**2).reshape(-1,1)

    dM = P_DECOY - P_M1_START
    V_M = V_M1_SPEED * dM / np.linalg.norm(dM)

    t0 = float(np.min(t_b))
    t1 = float(np.max(t_b + SMOKE_LIFE))
    ts = np.arange(t0, t1, dt_anim)

    mis = np.array([P_M1_START + V_M * t for t in ts])
    clouds = []
    active_mask = []
    for i in range(3):
        ci = np.array([p_det[i] + np.array([0,0,-SMOKE_SINK])*(t - t_b[i]) for t in ts])
        clouds.append(ci)
        active_mask.append((ts >= t_b[i]) & (ts < t_b[i]+SMOKE_LIFE))
    active_mask = np.array(active_mask)

    # 评估覆盖，用于状态显示（并集）
    covered = []
    for k,t in enumerate(ts):
        p_m = mis[k]
        cov = False
        for i in range(3):
            if active_mask[i,k]:
                p_c = clouds[i][k]
                all_ok = True
                for T in TRUE_TARGET_POINTS:
                    d2,_ = line_segment_distance_point(p_c, p_m, T)
                    if d2 > SMOKE_R**2: all_ok=False; break
                if all_ok: cov = True; break
        covered.append(cov)
    covered = np.array(covered)

    # 作图
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(title)
    _draw_target_cylinder(ax)

    # 初始化元素
    m_pt, = ax.plot([], [], [], 'o', color='tab:blue', label='导弹')
    cloud_wfs = [None, None, None]
    colors = ['tab:green','tab:orange','tab:red']

    # 轴范围
    xs = np.hstack([mis[:,0]] + [c[:,0] for c in clouds] + [np.array([0])])
    ys = np.hstack([mis[:,1]] + [c[:,1] for c in clouds] + [np.array([200])])
    zs = np.hstack([mis[:,2]] + [c[:,2] for c in clouds] + [np.array([0,10])])
    pad = 30.0
    ax.set_xlim(xs.min()-pad, xs.max()+pad)
    ax.set_ylim(ys.min()-pad, ys.max()+pad)
    ax.set_zlim(max(-10, zs.min()-pad), zs.max()+pad)
    ax.view_init(elev=22, azim=-50)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)')

    # 代表点
    ax.scatter([p[0] for p in TRUE_TARGET_POINTS],
               [p[1] for p in TRUE_TARGET_POINTS],
               [p[2] for p in TRUE_TARGET_POINTS],
               c='gold', marker='^', s=60, edgecolors='k', label='目标代表点')
    status_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)
    ax.legend(loc='upper right')

    def sphere(xc, yc, zc, r=10.0):
        u, v = np.mgrid[0:2*np.pi:24j, 0:np.pi:12j]
        X = r*np.cos(u)*np.sin(v) + xc
        Y = r*np.sin(u)*np.sin(v) + yc
        Z = r*np.cos(v) + zc
        return X, Y, Z

    def init():
        m_pt.set_data([], []); m_pt.set_3d_properties([])
        return (m_pt,)

    def update(k):
        # 导弹
        mp = mis[k]
        m_pt.set_data([mp[0]], [mp[1]]); m_pt.set_3d_properties([mp[2]])

        # 云团（3枚）
        for i in range(3):
            if cloud_wfs[i] is not None:
                try: cloud_wfs[i].remove()
                except Exception: pass
                cloud_wfs[i] = None
            if active_mask[i,k]:
                cp = clouds[i][k]
                X,Y,Z = sphere(cp[0], cp[1], cp[2], SMOKE_R)
                cloud_wfs[i] = ax.plot_wireframe(X,Y,Z, color=colors[i], alpha=0.35, linewidth=0.7)

        # 状态
        status_text.set_text(f"t = {ts[k]:.2f}s   状态：{'遮蔽中' if covered[k] else '未遮蔽'}")
        status_text.set_color('green' if covered[k] else 'red')

        artists = [m_pt, status_text]
        for wf in cloud_wfs:
            if wf is not None: artists.append(wf)
        return tuple(artists)

    ani = animation.FuncAnimation(fig, update, frames=len(ts),
                                  init_func=init, interval=80, blit=False, repeat=False)
    plt.tight_layout()
    plt.show()
    return ani
def per_bomb_coverage_time(solution, dt=0.03):
    """
    计算每枚烟雾弹单独造成的有效干扰时长（即：其烟雾球遮挡导弹对所有目标点视线的时间）
    返回：[t1, t2, t3] 每个弹的有效干扰时长（秒）
    """
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = solution
    rad = np.deg2rad(theta)
    u_dir = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_UAV = v * u_dir

    # 释放与起爆时间
    t_r = np.array([t_r1, t_r1 + dtr2, t_r1 + dtr2 + dtr3])
    t_f = np.array([t_f1, t_f2, t_f3])
    t_b = t_r + t_f

    # 起爆点
    p_rel = P_FY1_START + V_UAV * t_r.reshape(-1,1)
    p_det = p_rel + V_UAV * t_f.reshape(-1,1) + 0.5 * G_VECTOR * (t_f**2).reshape(-1,1)

    # 导弹轨迹
    dM = P_DECOY - P_M1_START
    V_M = V_M1_SPEED * dM / np.linalg.norm(dM)

    # 模拟时间窗口
    t0 = float(np.min(t_b))
    t1 = float(np.max(t_b + SMOKE_LIFE))
    if t1 <= t0:
        return [0.0, 0.0, 0.0]

    # 存储每枚弹的有效时间
    effective_times = [0.0, 0.0, 0.0]

    t = t0
    while t < t1 - 1e-12:
        p_m = P_M1_START + V_M * t  # 导弹当前位置

        for i in range(3):
            if (t >= t_b[i]) and (t < t_b[i] + SMOKE_LIFE):
                # 当前烟雾球心位置
                p_c = p_det[i] + np.array([0.0, 0.0, -SMOKE_SINK]) * (t - t_b[i])

                # 判断是否遮挡所有代表点
                all_blocked = True
                for T in TRUE_TARGET_POINTS:
                    d2, _ = line_segment_distance_point(p_c, p_m, T)
                    if d2 > SMOKE_R**2 + 1e-12:
                        all_blocked = False
                        break

                if all_blocked:
                    effective_times[i] += dt  # 该弹在这一刻有效干扰

        t += dt

    return effective_times



# ========= 追加：中心LOS口径（与第四问一致）的单弹遮蔽时间 =========
def _center_los_time_for_one(Pb_xyz: np.ndarray, t_det: float, dt: float = 0.03) -> float:
    """
    仅按“导弹M1 -> 目标中心”这条 LOS 计算该弹单独的有效遮蔽时长（20s寿命内）。
    与第四问打印口径一致：中心LOS + 半径<=SMOKE_R。
    """
    if t_det is None:
        return 0.0
    # 导弹速度向量
    dM = P_DECOY - P_M1_START
    V_M = V_M1_SPEED * dM / np.linalg.norm(dM)

    t0 = max(0.0, t_det)
    t1 = t_det + SMOKE_LIFE
    total = 0.0
    t = t0
    while t < t1 - 1e-12:
        # 导弹位置
        Pm = P_M1_START + V_M * t
        # 云团球心（匀速下沉）
        Pc = np.array([Pb_xyz[0], Pb_xyz[1], Pb_xyz[2] - SMOKE_SINK * (t - t_det)])
        # 点到线段(导弹->目标中心)距离
        d2, _ = line_segment_distance_point(Pc, Pm, np.array([0.0, 200.0, 5.0]))
        if d2 <= SMOKE_R**2 + 1e-12:
            total += dt
        t += dt
    return total

# ========= 追加：像第四问一样的输出块 =========
def print_block_like_q4(best_x):
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = best_x
    rad = np.deg2rad(theta)
    u_dir = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_UAV = v * u_dir

    # 释放/起爆时刻
    t_rel = np.array([t_r1, t_r1 + dtr2, t_r1 + dtr2 + dtr3])
    fuses = np.array([t_f1, t_f2, t_f3])
    t_det = t_rel + fuses

    # 投放/起爆位置
    P_rel = P_FY1_START + V_UAV * t_rel.reshape(-1, 1)
    P_det = P_rel + V_UAV * fuses.reshape(-1, 1) + 0.5 * G_VECTOR * (fuses**2).reshape(-1, 1)

    # 中心LOS口径的每弹遮蔽时间（与第四问口径一致）
    center_cov_each = []
    for i in range(3):
        center_cov_each.append(_center_los_time_for_one(P_det[i], t_det[i], dt=0.03))

    # 打印
    hdg = (theta % 360.0)
    print("\n=== FY1 最优方案 ===")
    print(f"航向(°): {hdg:.3f}")
    print(f"速度(m/s): {v:.3f}")
    for i in range(3):
        print(f"爆炸(起爆)位置 (x,y,z): ({P_det[i,0]:.3f}, {P_det[i,1]:.3f}, {P_det[i,2]:.3f})")
        print(f"投放(释放)位置 (x,y,z): ({P_rel[i,0]:.3f}, {P_rel[i,1]:.3f}, {P_FY1_START[2]:.3f})")
        print(f"释放时刻 t_rel = {t_rel[i]:.3f} s, 引信 = {fuses[i]:.3f} s, 起爆时刻 t_det = {t_det[i]:.3f} s")
        print(f"该弹遮蔽时间(中心LOS) = {center_cov_each[i]:.3f} s\n")

# ====== 主程序 ======
# 在主程序部分，找到最优解后，添加以下代码来计算并输出所需信息：
# 计算导弹飞到诱饵的时间
def missile_time_to_decoy():
    """导弹从起点飞到诱饵所需时间（用于裁剪有效时间窗）"""
    return np.linalg.norm(P_DECOY - P_M1_START) / V_M1_SPEED

if __name__ == "__main__":
    # 变量边界（8维）：theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3
    LB = np.array([175.0,  90.0,  0.05,  1.0,  1.0,  2.0, 2.0, 2.0])
    UB = np.array([180.0, 120.0,  8.00,  6.0,  6.0,  5.0, 5.0, 5.0])

    # 运行 Memetic GA（可按机器性能微调参数）
    best_x, best_f, hist = run_memetic_ga(
        LB, UB,
        pop=120, gens=25, elite_rate=0.10,
        cx_rate=0.9, mut_rate=0.15, mut_scale=0.05,
        seed=2025,
        dt_coarse=0.06, dt_fine=0.035,
        sa_elite_rate=0.10, sa_steps=20, sa_alpha=0.9, sa_sigma=0.02
    )

    print("\n=== 最优解（GA+SA） ===")
    names = ["theta(°)","v(m/s)","t_r1(s)","Δt2(s)","Δt3(s)","t_f1(s)","t_f2(s)","t_f3(s)"]
    for n,v in zip(names, best_x):
        print(f"{n:8s} : {v:7.3f}")
    print(f"总有效遮蔽时长 ≈ {best_f:.3f} s")

    # 计算导弹飞到诱饵的时间
    Tmiss = missile_time_to_decoy()

    # ======== 新增：输出投放点、起爆点和有效干扰时长 ========
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = best_x
    rad = np.deg2rad(theta)
    u_dir = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_UAV = v * u_dir

    # 释放时间
    t_r = np.array([t_r1, t_r1 + dtr2, t_r1 + dtr2 + dtr3])
    t_b = t_r + np.array([t_f1, t_f2, t_f3])

    # 投放点 = UAV 初始位置 + V_UAV * 释放时间
    p_release = P_FY1_START + V_UAV * t_r.reshape(-1, 1)

    # 起爆点 = 投放点 + V_UAV * 飞行时间 + 0.5 * g * 飞行时间²
    p_detonate = p_release + V_UAV * np.array([t_f1, t_f2, t_f3]).reshape(-1, 1) \
                 + 0.5 * G_VECTOR * np.array([t_f1**2, t_f2**2, t_f3**2]).reshape(-1, 1)

    # 每个烟雾弹的有效干扰时长（固定为 SMOKE_LIFE，除非在地下爆炸）
    effective_durations = []
    for i in range(3):
        # 有效时间窗：从起爆开始，直到 min(起爆+寿命, 导弹到达诱饵)
        t_on  = max(0.0, t_b[i])
        t_off = min(Tmiss, t_b[i] + SMOKE_LIFE)
        dur = max(0.0, t_off - t_on)
        # 若在地下起爆则置 0
        if p_detonate[i, 2] < 0.0:
            dur = 0.0
        effective_durations.append(dur)

    # 输出表头
    print("\n" + "="*120)
    print(f"{'烟幕干扰弹编号':<12} {'投放点 x(m)':<14} {'投放点 y(m)':<14} {'投放点 z(m)':<14} "
          f"{'起爆点 x(m)':<14} {'起爆点 y(m)':<14} {'起爆点 z(m)':<14} {'有效干扰时长(s)':<14}")
    print("="*120)

    for i in range(3):
        print(f"{i+1:<12} "
              f"{p_release[i,0]:<14.3f} {p_release[i,1]:<14.3f} {p_release[i,2]:<14.3f} "
              f"{p_detonate[i,0]:<14.3f} {p_detonate[i,1]:<14.3f} {p_detonate[i,2]:<14.3f} "
              f"{effective_durations[i]:<14.3f}")

    print("="*120)

    # 可视化
    plot_evolution(hist)
    plot_coverage_timeline(best_x, dt=0.03)
    plot_3d_scene(best_x, dt=0.04, title='3D 场景（最优解示意）')
    animate_multi_bomb(best_x, dt_anim=0.08, title='三弹协同遮蔽动画（最优解）')

    # ======== 输出：每枚烟雾弹的投放点、起爆点、有效干扰时长 ========
    theta, v, t_r1, dtr2, dtr3, t_f1, t_f2, t_f3 = best_x
    rad = np.deg2rad(theta)
    u_dir = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_UAV = v * u_dir

    # 释放时间
    t_r = np.array([t_r1, t_r1 + dtr2, t_r1 + dtr2 + dtr3])
    t_b = t_r + np.array([t_f1, t_f2, t_f3])

    # 投放点
    p_release = P_FY1_START + V_UAV * t_r.reshape(-1, 1)  # shape (3,3)

    # 起爆点
    flight_times = np.array([t_f1, t_f2, t_f3])
    p_detonate = p_release \
                 + V_UAV * flight_times.reshape(-1, 1) \
                 + 0.5 * G_VECTOR * (flight_times ** 2).reshape(-1, 1)

    # 计算每弹有效干扰时长（关键！）
    # 先按窗口口径再算一遍
    coverage_durations = per_bomb_coverage_time(best_x, dt=0.03)

    print("\n" + "="*150)
    print(f"{'烟幕干扰弹编号':<12} {'投放点 x(m)':<14} {'投放点 y(m)':<14} {'投放点 z(m)':<14} "
          f"{'起爆点 x(m)':<14} {'起爆点 y(m)':<14} {'起爆点 z(m)':<14} "
          f"{'有效时间窗(s)':<14} {'遮蔽时长-多点判据(s)':<22}")
    print("="*150)

    for i in range(3):
        # 有效时间窗
        t_on  = max(0.0, t_b[i])
        t_off = min(Tmiss, t_b[i] + SMOKE_LIFE)
        window_durations = max(0.0, t_off - t_on)
        if p_detonate[i, 2] < 0.0:
            window_durations = 0.0

        print(f"{i+1:<12} "
              f"{p_release[i,0]:<14.3f} {p_release[i,1]:<14.3f} {p_release[i,2]:<14.3f} "
              f"{p_detonate[i,0]:<14.3f} {p_detonate[i,1]:<14.3f} {p_detonate[i,2]:<14.3f} "
              f"{window_durations:<14.3f} {coverage_durations[i]:<22.3f}")
    print("="*150)
