# -*- coding: utf-8 -*-
# 问题三：单机多弹协同优化 —— 核心创新
# Space降维搜索：通过导弹-无人机相遇几何约束映射至平面，经线性规划(LP)界定可行解域
# 算法：遗传算法(GA)全局搜索 + 模拟退火(SA)局部精调 + LBD代理模型预筛

# -*- coding: utf-8 -*-
import numpy as np
import time
import math

# ===================== 场景常量 =====================
G_VEC         = np.array([0.0, 0.0, -9.8])        # m/s^2（作用于烟幕弹）
P_M1_START    = np.array([20000.0, 0.0, 2000.0])  # 导弹 M1 初始
P_DECOY       = np.array([0.0, 0.0, 0.0])         # 假目标（用于导弹速度方向）
V_M1_SPEED    = 300.0                             # m/s（匀速直线）
P_UAV_START   = np.array([17800.0, 0.0, 1800.0])  # FY1 初始

# 真目标（圆柱），用多代表点做“全部被遮蔽”判定
TRUE_TARGET_POINTS = [
    np.array([0.0, 200.0, 10.0]),
    np.array([0.0, 200.0, 0.0]),
    np.array([-7.0, 200.0, 5.0]),
    np.array([ 7.0, 200.0, 5.0]),
    np.array([ 0.0, 193.0, 5.0]),
]
TARGET_CENTER = np.array([0.0, 200.0, 5.0])  # 用于 XZ 投影的 LOS 末端

SMOKE_R    = 10.0    # m
SMOKE_SINK = 3.0     # m/s
SMOKE_T    = 20.0    # s

# 导弹从初始到假目标的总飞行时长（直线近似）
T_MISS = np.linalg.norm(P_M1_START - P_DECOY) / V_M1_SPEED  # ≈ 67 s

# “未被导弹飞过”判断的 x 方向余量
LEAD_X = 10.0


# ===================== 几何/运动工具 =====================
def clamp_vec(x, lb, ub):
    return np.minimum(np.maximum(x, lb), ub)

def point_to_segment_distance_sq(P, A, B):
    """3D：点 P 到线段 AB 的平方距离"""
    AB = B - A
    AP = P - A
    ab2 = float(np.dot(AB, AB))
    if ab2 < 1e-12:
        closest = A
    else:
        t = float(np.dot(AP, AB) / ab2)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        closest = A + t * AB
    d2 = float(np.dot(P - closest, P - closest))
    return d2

def dist_point_segment_2d(C, A, B):
    """
    2D：点 C 到线段 AB 的最短距离，以及最近点 Q（均在 2D）
    C,A,B: (x,z)
    """
    Ax, Az = A
    Bx, Bz = B
    Cx, Cz = C
    ABx, ABz = (Bx - Ax), (Bz - Az)
    ab2 = ABx*ABx + ABz*ABz
    if ab2 < 1e-12:
        Qx, Qz = Ax, Az
    else:
        t = ((Cx - Ax)*ABx + (Cz - Az)*ABz) / ab2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        Qx, Qz = Ax + t*ABx, Az + t*ABz
    dx, dz = (Cx - Qx), (Cz - Qz)
    return math.hypot(dx, dz), (Qx, Qz)

def missile_pos_at(t):
    """导弹位置：从 P_M1_START 以常速直线飞向假目标（原点）"""
    dir_m = P_DECOY - P_M1_START
    v = V_M1_SPEED * dir_m / (np.linalg.norm(dir_m) + 1e-12)
    return P_M1_START + v * t


# ===================== 新 (x,y) 线性可行域约束 =====================
def xy_feasible(x, y):
    """
    规则组：
      A) x ∈ [15875, 20000]
      B) y ≥ 0
      C) 0.01 x + y ≥ 200
      D) x/15875 + y/200 ≥ 1
    """
    if (x < 15875.0) or (x > 20000.0):
        return False
    if y < 0.0:
        return False
    if 0.01*x + y < 200.0:
        return False
    if (x/15875.0) + (y/200.0) < 1.0:
        return False
    return True


# ===================== 高保真评估：三弹并集遮蔽时长 =====================
def evaluate_cover_time(solution, dt=0.03):
    """
    solution = [theta, v_uav, t_rel1, d12, d23, fuse1, fuse2, fuse3]
    返回：三弹“并集遮蔽时长”（秒）
    """
    theta, v_uav, t_rel1, d12, d23, f1, f2, f3 = solution
    d12 = max(1.0, d12); d23 = max(1.0, d23)

    # FY1 水平速度向量（第二象限可给 y>0）
    rad = np.deg2rad(theta)
    V_uav_vec = v_uav * np.array([np.cos(rad), np.sin(rad), 0.0])

    # 三弹释放/起爆
    t_rel = np.array([t_rel1, t_rel1 + d12, t_rel1 + d12 + d23], dtype=float)
    fuses = np.array([f1, f2, f3], dtype=float)
    t_det = t_rel + fuses

    # 起爆点
    P_rel = P_UAV_START + V_uav_vec * t_rel.reshape(-1,1)
    P_det = P_rel + V_uav_vec * fuses.reshape(-1,1) + 0.5 * G_VEC * (fuses**2).reshape(-1,1)

    # 仿真时间窗
    t0 = float(max(0.0, np.min(t_det)))
    t1 = float(min(T_MISS, np.max(t_det + SMOKE_T)))
    if t1 <= t0:
        return 0.0

    total = 0.0
    t = t0
    while t < t1 - 1e-12:
        Pm = missile_pos_at(t)
        covered = False
        # 任一云团在有效期内，且能同时遮蔽所有代表点 → 记时（并集）
        for i in range(3):
            if t_det[i] <= t < t_det[i] + SMOKE_T:
                Pc = P_det[i] + np.array([0.0, 0.0, -SMOKE_SINK]) * (t - t_det[i])
                all_ok = True
                for T in TRUE_TARGET_POINTS:
                    d2 = point_to_segment_distance_sq(Pc, Pm, T)
                    if d2 > SMOKE_R**2 + 1e-12:
                        all_ok = False
                        break
                if all_ok:
                    covered = True
                    break
        if covered:
            total += dt
        t += dt
    return total


# ===================== LBD 代理（带新约束 + XZ 二类阈值 + 高度合法 + y贴近） =====================
def lbd_proxy(solution,
              y_tol=100.0,
              thr_above=30.0,    # “上方”最大横向距离
              thr_below=10.0     # “下方”最大横向距离
              ):
    """
    单弹打分后取均值；用于粗筛与排序，引导 GA。
    分项：
      - xy_ok：是否落入 (x,y) 线性可行域（0/1，权重大）
      - sd：XZ 投影与 LOS 的横向距离，二类阈值（上方 30 / 下方 10）
      - sz：起爆点 z > 0（0/1）
      - sy：y 贴近 200（0..1，缓和项）
      - “未被导弹飞过”窗口（若明显飞过 → 直接 0）
    """
    theta, v_uav, t_rel1, d12, d23, f1, f2, f3 = solution
    d12 = max(1.0, d12); d23 = max(1.0, d23)
    rad = np.deg2rad(theta)
    V_uav_vec = v_uav * np.array([np.cos(rad), np.sin(rad), 0.0])

    # 三弹释放/起爆
    t_rel = np.array([t_rel1, t_rel1 + d12, t_rel1 + d12 + d23], dtype=float)
    fuses = np.array([f1, f2, f3], dtype=float)
    t_det = t_rel + fuses

    # 起爆点
    P_rel = P_UAV_START + V_uav_vec * t_rel.reshape(-1,1)
    P_det = P_rel + V_uav_vec * fuses.reshape(-1,1) + 0.5 * G_VEC * (fuses**2).reshape(-1,1)

    scores = []
    for i in range(3):
        # 时间边界
        ti = t_det[i]
        if ti < 0.0 or ti > T_MISS:
            scores.append(0.0); continue

        # “未被导弹飞过”（x）
        Pm = missile_pos_at(ti)
        if (Pm[0] < P_det[i,0]) and (P_det[i,0] - Pm[0] > LEAD_X):
            scores.append(0.0); continue

        # (x,y) 线性区域硬判
        xy_ok_flag = 1.0 if xy_feasible(P_det[i,0], P_det[i,1]) else 0.0

        # XZ 投影横向距离（二类阈值，0/1）
        A = (Pm[0], Pm[2])
        B = (TARGET_CENTER[0], TARGET_CENTER[2])  # (0,5)
        C = (P_det[i,0], P_det[i,2])
        d, Q = dist_point_segment_2d(C, A, B)
        above = (C[1] >= Q[1])  # z 上/下方
        sd = 1.0 if (d <= (thr_above if above else thr_below)) else 0.0

        # 高度合法
        sz = 1.0 if (P_det[i,2] > 0.0) else 0.0

        # y 贴近 200（缓和项）
        sy = max(0.0, 1.0 - abs(P_det[i,1] - 200.0) / y_tol)

        # 加权（xy 硬约束 + XZ/高度较重 + y 贴近次之）
        # 权重可按需要微调
        w_xy, w_sd, w_sz, w_sy = 0.50, 0.25, 0.15, 0.10
        si = w_xy*xy_ok_flag + w_sd*sd + w_sz*sz + w_sy*sy
        scores.append(si)

    return float(np.mean(scores))


# ===================== 智能初始化：几何反解“y≈200m” =====================
def smart_seed(N, lb, ub, rng):
    """
    生成 N 个带“对准 y≈200m”倾向的个体：
      sin(theta) ≈ Δy / (v * (t_rel + fuse))
    并限制在给定边界内。
    """
    seeds = []
    for _ in range(N):
        v   = rng.uniform(80.0, 140.0)
        tr1 = rng.uniform(0.0, 10.0)
        d12 = rng.uniform(1.0, 5.0)
        d23 = rng.uniform(1.0, 5.0)
        f1  = rng.uniform(0.5, 4.0)
        f2  = rng.uniform(0.5, 4.0)
        f3  = rng.uniform(0.5, 4.0)

        tau = tr1 + f1
        s   = 200.0 / max(1e-6, v * tau)  # 近似 sin(theta)
        s   = np.clip(s, 0.05, 0.95)      # 避免极值
        theta = 180.0 - np.degrees(np.arcsin(s))  # 第二象限

        x = np.array([theta, v, tr1, d12, d23, f1, f2, f3])
        seeds.append(clamp_vec(x, lb, ub))
    return np.array(seeds)


# ===================== 单弹时长（表格用） =====================
def per_bomb_coverage_time(solution, dt=0.03):
    theta, v_uav, t_rel1, d12, d23, f1, f2, f3 = solution
    d12 = max(1.0, d12); d23 = max(1.0, d23)
    rad = np.deg2rad(theta)
    V_uav_vec = v_uav * np.array([np.cos(rad), np.sin(rad), 0.0])

    t_rel = np.array([t_rel1, t_rel1 + d12, t_rel1 + d12 + d23], dtype=float)
    fuses = np.array([f1, f2, f3], dtype=float)
    t_det = t_rel + fuses

    P_rel = P_UAV_START + V_uav_vec * t_rel.reshape(-1,1)
    P_det = P_rel + V_uav_vec * fuses.reshape(-1,1) + 0.5 * G_VEC * (fuses**2).reshape(-1,1)

    t0 = float(max(0.0, np.min(t_det)))
    t1 = float(min(T_MISS, np.max(t_det + SMOKE_T)))
    if t1 <= t0:
        return [0.0, 0.0, 0.0]

    acc = [0.0, 0.0, 0.0]
    t = t0
    while t < t1 - 1e-12:
        Pm = missile_pos_at(t)
        for i in range(3):
            if t_det[i] <= t < t_det[i] + SMOKE_T:
                Pc = P_det[i] + np.array([0.0, 0.0, -SMOKE_SINK]) * (t - t_det[i])
                all_ok = True
                for T in TRUE_TARGET_POINTS:
                    d2 = point_to_segment_distance_sq(Pc, Pm, T)
                    if d2 > SMOKE_R**2 + 1e-12:
                        all_ok = False; break
                if all_ok: acc[i] += dt
        t += dt
    return acc


# ===================== Memetic GA（GA+SA） =====================
def run_memetic_ga(bounds_lb, bounds_ub,
                   pop=180, gens=34,
                   cx_rate=0.9, mut_rate=0.20, mut_scale=0.08,
                   sa_elite_rate=0.12, sa_steps=22, sa_alpha=0.90, sa_sigma=0.03,
                   dt_coarse=0.06, dt_fine=0.03,
                   proxy_gate=0.40,      # 过 LBD 门槛才做高保真评估
                   proxy_floor=0.01,     # 未过门槛时给极低分（避免全 0）
                   seed=2026):
    rng = np.random.default_rng(seed)
    lb = np.array(bounds_lb, dtype=float)
    ub = np.array(bounds_ub, dtype=float)
    span = ub - lb
    dim = len(lb)

    # 初始种群：一半随机 + 一半智能种子
    X_rand  = lb + rng.random((pop//2, dim)) * span
    X_smart = smart_seed(pop - X_rand.shape[0], lb, ub, rng)
    X = np.vstack([X_rand, X_smart])

    # 修复函数（Δt ≥ 1）
    def repair(x):
        y = np.array(x, dtype=float)
        if y[3] < 1.0: y[3] = 1.0  # d12
        if y[4] < 1.0: y[4] = 1.0  # d23
        return y
    X = np.array([repair(x) for x in X])

    def crossover(p1, p2):
        if rng.random() < cx_rate:
            alpha = rng.random(dim)
            c1 = alpha * p1 + (1 - alpha) * p2
            c2 = (1 - alpha) * p1 + alpha * p2
            return c1, c2
        return p1.copy(), p2.copy()

    def mutate(x):
        y = x.copy()
        for k in range(dim):
            if rng.random() < mut_rate:
                y[k] += rng.normal(0.0, mut_scale * span[k])
        return repair(clamp_vec(y, lb, ub))

    def tournament_select(fit_vals, k=3):
        idx = rng.integers(0, len(fit_vals), size=k)
        return idx[np.argmax(fit_vals[idx])]

    hist_best, hist_avg = [], []
    best_x, best_f = None, -1.0

    t0 = time.time()
    for g in range(gens):
        vals = []
        dt_eval = dt_coarse if g < gens // 2 else dt_fine

        for x in X:
            px = lbd_proxy(x)
            if px >= proxy_gate:
                vals.append(evaluate_cover_time(x, dt=dt_eval))
            else:
                vals.append(proxy_floor * px)

        vals = np.array(vals, dtype=float)
        b_idx = int(np.argmax(vals))
        if vals[b_idx] > best_f:
            best_f = float(vals[b_idx])
            best_x = X[b_idx].copy()

        hist_best.append(float(np.max(vals)))
        hist_avg.append(float(np.mean(vals)))
        print(f"[GA] gen {g+1:02d}/{gens}  best={np.max(vals):.3f} s, avg={np.mean(vals):.3f} s")

        # === SA 微调 ===
        E = max(1, int(pop * sa_elite_rate))
        elite_idx = np.argsort(-vals)[:E]
        sigma = sa_sigma * span
        for idx in elite_idx:
            x_cur = X[idx].copy()
            px = lbd_proxy(x_cur)
            f_cur = evaluate_cover_time(x_cur, dt=dt_fine) if px >= proxy_gate else (proxy_floor * px)
            T = max(0.2, np.std(vals[:max(2,E)]) * 0.5)
            for _ in range(sa_steps):
                y = x_cur + rng.normal(0.0, sigma, size=dim)
                y = repair(clamp_vec(y, lb, ub))
                py = lbd_proxy(y)
                f_new = evaluate_cover_time(y, dt=dt_fine) if py >= proxy_gate else (proxy_floor * py)
                if (f_new >= f_cur) or (rng.random() < math.exp((f_new - f_cur) / max(1e-6, T))):
                    x_cur, f_cur = y, f_new
                T *= sa_alpha
            if f_cur > vals[idx]:
                X[idx] = x_cur
                vals[idx] = f_cur
                if f_cur > best_f:
                    best_f = float(f_cur)
                    best_x = x_cur.copy()

        # === 生成下一代 ===
        newX = [best_x.copy()]  # 精英保留
        while len(newX) < pop:
            p1 = X[tournament_select(vals)]
            p2 = X[tournament_select(vals)]
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1); newX.append(c1)
            if len(newX) < pop:
                c2 = mutate(c2); newX.append(c2)
        X = np.array(newX)

    t1 = time.time()
    print(f"\n[Memetic GA+SA] done in {t1 - t0:.2f}s. Best = {best_f:.3f} s")
    return best_x, best_f, {'best': hist_best, 'avg': hist_avg}


# ===================== 主程序 =====================
if __name__ == "__main__":
    # 决策变量：[theta(°), v, t_rel1, d12, d23, fuse1, fuse2, fuse3]
    # 航向角在第二象限（把 y 往 200m 拉）；速度按题 70~140 m/s
    LB = np.array([ 95.0,  70.0,  0.00,  1.0,  1.0,  0.5, 0.5, 0.5])
    UB = np.array([179.5, 140.0, 35.00, 10.0, 10.0, 10.0,10.0,10.0])

    best_x, best_f, hist = run_memetic_ga(
        LB, UB,
        pop=180, gens=34,
        cx_rate=0.9, mut_rate=0.20, mut_scale=0.08,
        sa_elite_rate=0.12, sa_steps=22, sa_alpha=0.90, sa_sigma=0.03,
        dt_coarse=0.06, dt_fine=0.03,
        proxy_gate=0.40, proxy_floor=0.01,
        seed=2026
    )

    # 结构化输出
    theta, v, t_r1, d12, d23, f1, f2, f3 = best_x
    d12 = max(1.0, d12); d23 = max(1.0, d23)
    rad = np.deg2rad(theta)
    V_uav_vec = v * np.array([np.cos(rad), np.sin(rad), 0.0])

    # 释放/起爆
    t_rel = np.array([t_r1, t_r1 + d12, t_r1 + d12 + d23], dtype=float)
    fuses = np.array([f1, f2, f3], dtype=float)
    t_det = t_rel + fuses

    # 投放点 / 起爆点
    P_rel = P_UAV_START + V_uav_vec * t_rel.reshape(-1,1)
    P_det = P_rel + V_uav_vec * fuses.reshape(-1,1) + 0.5 * G_VEC * (fuses**2).reshape(-1,1)

    each_times = per_bomb_coverage_time(best_x, dt=0.03)

    print("\n=================== FY1 投放 3 枚烟幕弹 —— 投放/起爆与时长 ===================")
    header = (
        f"{'编号':<6}"
        f"{'烟幕干扰弹投放点的x坐标 (m)':>22}"
        f"{'烟幕干扰弹投放点的y坐标 (m)':>22}"
        f"{'烟幕干扰弹投放点的z坐标 (m)':>22}"
        f"{'烟幕干扰弹起爆点的x坐标 (m)':>24}"
        f"{'烟幕干扰弹起爆点的y坐标 (m)':>24}"
        f"{'烟幕干扰弹起爆点的z坐标 (m)':>24}"
        f"{'每一个烟雾弹的有效干扰时长 (s)':>26}"
    )
    print(header)
    print("-"*len(header))
    for i in range(3):
        print(f"{i+1:<6}"
              f"{P_rel[i,0]:>22.3f}{P_rel[i,1]:>22.3f}{P_rel[i,2]:>22.3f}"
              f"{P_det[i,0]:>24.3f}{P_det[i,1]:>24.3f}{P_det[i,2]:>24.3f}"
              f"{each_times[i]:>26.3f}")
    print("-"*len(header))
    print(f"并集遮蔽总时长: {best_f:.3f} s")
    print(f"策略参数: theta={theta:.3f}°, v={v:.3f} m/s, "
          f"t_rel=[{t_rel[0]:.3f}, {t_rel[1]:{'.3f'}}, {t_rel[2]:{'.3f'}}] s, "
          f"fuse=[{f1:.3f}, {f2:.3f}, {f3:.3f}] s")
