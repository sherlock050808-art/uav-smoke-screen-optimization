# -*- coding: utf-8 -*-
# 问题四：多无人机协同烟幕弹投放（3架无人机 × 1枚弹）
# 12个决策变量，沿用Space降维 + GA+SA组合优化框架

# -*- coding: utf-8 -*-
"""
GA + SA for 3 UAVs (FY1/FY2/FY3) optimizing burst point (x,y,z)
under user-given feasible regions. Fitness = smoke coverage time
against M1 using center-LOS criterion. After GA, verify deliverability
(heading, speed∈[70,140], release time>=0, det time within missile window),
then print heading, speed, burst pos, release pos, per-bomb coverage time.
+ VISUALIZATION using matplotlib.
"""

import numpy as np
import math
import random
from typing import Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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
# ================== Global constants ==================
g = 9.8
SMOKE_R = 10.0
SMOKE_SINK = 3.0
SMOKE_T = 20.0

# missile M1 (flies straight to decoy @ origin)
P_M1_START = np.array([20000.0, 0.0, 2000.0])
P_DECOY    = np.array([0.0, 0.0, 0.0])
V_M1_SPEED = 300.0

def missile_dir():
    d = P_DECOY - P_M1_START
    n = np.linalg.norm(d) + 1e-12
    return d / n

U_M = missile_dir()
T_MISS = np.linalg.norm(P_M1_START - P_DECOY) / V_M1_SPEED

def P_M(t: float) -> np.ndarray:
    return P_M1_START + U_M * (V_M1_SPEED * t)

# true target center (for center-LOS criterion)
TARGET_CENTER = np.array([0.0, 200.0, 5.0])

def point_to_segment_distance(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> float:
    """Euclidean distance from point P to segment AB in 3D."""
    AB = B - A
    ab2 = float(AB @ AB)
    if ab2 < 1e-12:
        closest = A
    else:
        t = float(((P - A) @ AB) / ab2)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        closest = A + t * AB
    return float(np.linalg.norm(P - closest))

# ================== UAVs & feasibility ==================
UAVS = {
    "FY1": {"P0": np.array([17800.0, 0.0, 1800.0])},
    "FY2": {"P0": np.array([12000.0, 1400.0, 1400.0])},
    "FY3": {"P0": np.array([6000.0, -3000.0, 700.0])},
}

def feasible_FY1(x: float, y: float, z: float) -> bool:
    return (
        (y >= 0.0) and (15875.0 <= x <= 20000.0) and (0.01 * x + y <= 200.0) and
        ((x / 15875.0) + (y / 200.0) >= 1.0) and
        ((1980.0 - 0.1 * (20000-x))) <= z <= (2020.0 - 0.1*(20000-x))
    )

def feasible_FY2(x: float, y: float, z: float) -> bool:
    return (
        (y >= 0.0) and (5000.0 <= x <= 14545.2) and
        ((x / 14545.2) + (y / 200.0) <= 1.0) and
        ((x / 5000.0) + (y / 200.0) >= 1.0) and
        ((1980.0 - 0.1 * (20000-x)) <= z <= (2020.0 - 0.1 * (20000-x)))
    )

def feasible_FY3(x: float, y: float, z: float) -> bool:
    return (
        (y >= 0.0) and (0.0 <= x <= 10454.8) and
        ((x / 10454.8) + (y / 200.0) <= 1.0) and
        ((1980.0 - 0.1 * (20000-x)) <= z <= (2020.0 - 0.1 * (20000-x)))
    )

FEAS = {"FY1": feasible_FY1, "FY2": feasible_FY2, "FY3": feasible_FY3}

# ================== Delivery (release & fuse) ==================
def delivery_plan_for_burst(uav_key: str, Pb: np.ndarray) -> Tuple[bool, Optional[float], Optional[float], Optional[np.ndarray], Optional[float], Optional[float], Optional[float]]:
    P0 = UAVS[uav_key]["P0"]
    zu = P0[2]
    if Pb[2] >= zu:
        return (False, None, None, None, None, None, None)

    f = math.sqrt(max(0.0, 2.0 * (zu - Pb[2]) / g))
    dxy = np.array([Pb[0] - P0[0], Pb[1] - P0[1]])
    D = float(np.linalg.norm(dxy))
    if D < 1e-9:
        return (False, None, None, None, None, None, None)

    ux, uy = dxy / D
    heading_deg = math.degrees(math.atan2(uy, ux))

    if f <= 1e-9:
        v = 140.0
    else:
        v = min(140.0, D / f)
    v = max(70.0, v)

    t_det = D / v
    t_rel = t_det - f
    if t_rel < -1e-6:
        return (False, None, None, None, None, None, None)

    if t_det >= T_MISS:
        return (False, None, None, None, None, None, None)

    Prel = P0 + np.array([ux * v * t_rel, uy * v * t_rel, 0.0])
    return (True, heading_deg, v, Prel, t_rel, t_det, f)

# ================== Fitness (coverage time on center-LOS) ==================
def coverage_time_for_burst(Pb: np.ndarray, t_det: float, dt: float = 0.05) -> float:
    if t_det is None:
        return 0.0
    t0 = max(0.0, t_det)
    t1 = min(T_MISS, t_det + SMOKE_T)
    if t1 <= t0:
        return 0.0
    total = 0.0
    t = t0
    while t < t1 - 1e-12:
        Pc = np.array([Pb[0], Pb[1], Pb[2] - SMOKE_SINK * (t - t_det)])
        d = point_to_segment_distance(Pc, P_M(t), TARGET_CENTER)
        if d <= SMOKE_R + 1e-9:
            total += dt
        t += dt
    return total

# ================== Population init (feasible sampling) ==================
def sample_feasible_point(uav_key: str, max_tries: int = 5000) -> Tuple[Optional[np.ndarray], Optional[Tuple]]:
    feas = FEAS[uav_key]
    if uav_key == "FY1":
        Xmin, Xmax = 15875.0, 20000.0
    elif uav_key == "FY2":
        Xmin, Xmax = 5000.0, 14545.2
    else:
        Xmin, Xmax = 0.0, 10454.8

    for _ in range(max_tries):
        x = random.uniform(Xmin, Xmax)
        if uav_key == "FY1":
            y_low = max(0.0, 200.0 * (1.0 - x / 15875.0))
            y_up  = 200.0 - 0.01 * x
        elif uav_key == "FY2":
            y_low = max(0.0, 2000.0 * (1.0 - x / 5000.0))
            y_up  = 200.0 * (1.0 - x / 14545.2)
        else:
            y_low = 0.0
            y_up  = 200.0 * (1.0 - x / 10454.8)

        if y_up < y_low:
            continue

        y = random.uniform(y_low, y_up)
        z_low = 1980.0 - 0.1 * (20000-x)
        z_up  = 2020.0 - 0.1 * (20000-x)
        z = random.uniform(z_low, z_up)

        if not feas(x, y, z):
            continue

        Pb = np.array([x, y, z])
        ok, head, v, Prel, t_rel, t_det, f = delivery_plan_for_burst(uav_key, Pb)
        if not ok:
            continue

        return Pb, (head, v, Prel, t_rel, t_det, f)

    return None, None

# ================== GA + SA for one UAV ==================
def ga_sa_for_uav(
    uav_key: str,
    pop_size: int = 100,
    iters: int = 30,
    elite_sa: int = 10,
    dt: float = 0.05,
    seed: int = 42,
) -> Tuple[Optional[np.ndarray], Optional[Tuple], float]:
    random.seed(seed)
    np.random.seed(seed)

    pop = []
    infos = []
    trials = 0
    while len(pop) < pop_size and trials < 100 * pop_size:
        Pb, info = sample_feasible_point(uav_key)
        trials += 1
        if Pb is None:
            continue
        pop.append(Pb)
        infos.append(info)
    if len(pop) == 0:
        return None, None, 0.0
    pop = np.array(pop)

    def fitness(Pb: np.ndarray, info: Optional[Tuple]) -> Tuple[float, Optional[Tuple]]:
        if info is None:
            ok, head, v, Prel, t_rel, t_det, f = delivery_plan_for_burst(uav_key, Pb)
            if not ok:
                return 0.0, None
            info = (head, v, Prel, t_rel, t_det, f)
        head, v, Prel, t_rel, t_det, f = info
        fit = coverage_time_for_burst(Pb, t_det, dt=dt)
        return fit, info

    fits = []
    new_infos = []
    for Pb, info in zip(pop, infos):
        fval, inf = fitness(Pb, info)
        fits.append(fval)
        new_infos.append(inf)
    fits = np.array(fits)
    infos = new_infos

    def project_feasible(Pb: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple]]:
        x, y, z = Pb
        if uav_key == "FY1":
            x = min(max(x, 15875.0), 20000.0)
            y_low = max(0.0, 200.0 * (1.0 - x / 15875.0))
            y_up  = 200.0 - 0.01 * x
        elif uav_key == "FY2":
            x = min(max(x, 5000.0), 14545.2)
            y_low = max(0.0, 2000.0 * (1.0 - x / 5000.0))
            y_up  = 200.0 * (1.0 - x / 14545.2)
        else:
            x = min(max(x, 0.0), 10454.8)
            y_low = 0.0
            y_up  = 200.0 * (1.0 - x / 10454.8)

        if y_up < y_low:
            return None, None
        y = min(max(y, y_low), y_up)
        z_low = 1980.0 - 0.1 * (20000-x)
        z_up  = 2020.0 - 0.1 * (20000-x)
        z = min(max(z, z_low), z_up)

        if not FEAS[uav_key](x, y, z):
            return None, None
        Pb2 = np.array([x, y, z])
        ok, head, v, Prel, t_rel, t_det, f = delivery_plan_for_burst(uav_key, Pb2)
        if not ok:
            return None, None
        return Pb2, (head, v, Prel, t_rel, t_det, f)

    def simulated_annealing(Pb: np.ndarray, info: Tuple,
                            steps: int = 60,
                            sigma: np.ndarray = np.array([60.0, 15.0, 8.0]),
                            alpha: float = 0.95,
                            T0: float = 1.0) -> Tuple[np.ndarray, Tuple, float]:
        cur = Pb.copy()
        inf = info
        fcur, inf = fitness(cur, inf)
        T = T0
        for _ in range(steps):
            cand = cur + np.random.normal(0.0, sigma)
            cand2, inf2 = project_feasible(cand)
            if cand2 is None:
                T *= alpha
                continue
            fnew, inf2 = fitness(cand2, inf2)
            if (fnew >= fcur) or (random.random() < math.exp((fnew - fcur) / max(1e-6, T))):
                cur, inf, fcur = cand2, inf2, fnew
            T *= alpha
        return cur, inf, fcur

    for it in range(iters):
        elite_idx = np.argsort(-fits)[:min(elite_sa, len(pop))]
        for idx in elite_idx:
            Pb_best, info_best, f_best = pop[idx].copy(), infos[idx], fits[idx]
            Pb_new, info_new, f_new = simulated_annealing(Pb_best, info_best, steps=50)
            if f_new > f_best:
                pop[idx], infos[idx], fits[idx] = Pb_new, info_new, f_new

        w = np.maximum(fits, 1e-9)
        probs = w / np.sum(w)

        new_pop = [pop[i].copy() for i in elite_idx[:5]]
        new_info = [infos[i] for i in elite_idx[:5]]

        while len(new_pop) < len(pop):
            p1 = pop[np.random.choice(len(pop), p=probs)]
            p2 = pop[np.random.choice(len(pop), p=probs)]
            alpha = 0.5
            cmin = np.minimum(p1, p2)
            cmax = np.maximum(p1, p2)
            span = cmax - cmin
            child = np.random.uniform(cmin - alpha * span, cmax + alpha * span)
            child += np.random.normal(0.0, [40.0, 10.0, 6.0])
            child2, info_c = project_feasible(child)
            if child2 is None:
                continue
            new_pop.append(child2)
            new_info.append(info_c)

        pop = np.array(new_pop[:len(pop)])
        infos = new_info[:len(pop)]

        fits = []
        new_infos = []
        for Pb, info in zip(pop, infos):
            fval, inf = fitness(Pb, info)
            fits.append(fval)
            new_infos.append(inf)
        fits = np.array(fits)
        infos = new_infos

        print(f"[{uav_key}] iter {it+1:02d}/{iters}  best={np.max(fits):.3f}s  avg={np.mean(fits):.3f}s")

    bidx = int(np.argmax(fits))
    return pop[bidx], infos[bidx], float(fits[bidx])

# ================== VISUALIZATION ==================
def visualize_results(results: dict):
    """
    Visualize 3D scene and 2D projections.
    """
    fig = plt.figure(figsize=(16, 9))

    # --- 3D Plot ---
    ax3d = fig.add_subplot(121, projection='3d')
    ax3d.set_title("3D 烟雾弹投放与爆炸点")

    # Missile path
    t_vec = np.linspace(0, T_MISS, 100)
    mx = [P_M(t)[0] for t in t_vec]
    my = [P_M(t)[1] for t in t_vec]
    mz = [P_M(t)[2] for t in t_vec]
    ax3d.plot(mx, my, mz, 'r-', label="M1 轨迹", linewidth=2)

    # Target and decoy
    ax3d.scatter(*P_DECOY, color='r', s=80, label="诱饵 (原点)")
    ax3d.scatter(*TARGET_CENTER, color='purple', s=80, label="真实目标")

    # UAVs initial positions
    for uav, data in UAVS.items():
        p0 = data["P0"]
        ax3d.scatter(p0[0], p0[1], p0[2], s=100, marker='^', label=f"{uav} 初始位置")

    # Results: burst and release
    colors = {'FY1': 'blue', 'FY2': 'green', 'FY3': 'orange'}
    for uav, res in results.items():
        if res is None or res[0] is None:
            continue
        Pb, info, cov = res
        Prel = info[2]
        ax3d.scatter(Pb[0], Pb[1], Pb[2], c=colors[uav], s=100, marker='x', label=f"{uav} 爆炸点 (遮蔽 {cov:.1f}s)")
        ax3d.scatter(Prel[0], Prel[1], Prel[2], c=colors[uav], s=60, marker='o', label=f"{uav} 投放点")

        # Draw release trajectory
        ax3d.plot([Prel[0], Pb[0]], [Prel[1], Pb[1]], [Prel[2], Pb[2]],
                  color=colors[uav], linestyle='--', alpha=0.7)

        # Smoke cloud sinking (first few seconds)
        t_det = info[4]
        for dt in np.linspace(0, min(5, SMOKE_T), 5):
            t = t_det + dt
            if t > T_MISS:
                break
            z_sunk = Pb[2] - SMOKE_SINK * dt
            ax3d.scatter(Pb[0], Pb[1], z_sunk, color=colors[uav], s=30, alpha=0.4)

    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.legend(loc='upper left', fontsize='small')
    ax3d.view_init(elev=20, azim=45)

    # --- 2D Projection (X-Y Plane) ---
    ax2d = fig.add_subplot(122)
    ax2d.set_title("XY 平面：可行区域与轨迹")

    # Draw feasible regions
    x_fy1 = np.linspace(15875, 20000, 100)
    y_fy1_low = np.maximum(0.0, 200.0 * (1.0 - x_fy1 / 15875.0))
    y_fy1_up = 200.0 - 0.01 * x_fy1
    ax2d.fill_between(x_fy1, y_fy1_low, y_fy1_up, color='blue', alpha=0.2, label="FY1 可行域")

    x_fy2 = np.linspace(5000, 14545.2, 100)
    y_fy2_low = np.maximum(0.0, 2000.0 * (1.0 - x_fy2 / 5000.0))
    y_fy2_up = 200.0 * (1.0 - x_fy2 / 14545.2)
    ax2d.fill_between(x_fy2, y_fy2_low, y_fy2_up, color='green', alpha=0.2, label="FY2 可行域")

    x_fy3 = np.linspace(0, 10454.8, 100)
    y_fy3_up = 200.0 * (1.0 - x_fy3 / 10454.8)
    ax2d.fill_between(x_fy3, 0, y_fy3_up, color='orange', alpha=0.2, label="FY3 可行域")

    # Missile path (projection)
    ax2d.plot(mx, my, 'r-', linewidth=2, label="M1 路径")
    ax2d.scatter(*P_DECOY[:2], color='r', s=80)
    ax2d.scatter(TARGET_CENTER[0], TARGET_CENTER[1], color='purple', s=80)

    for uav, data in UAVS.items():
        p0 = data["P0"]
        ax2d.scatter(p0[0], p0[1], s=100, marker='^', color=colors[uav])

    for uav, res in results.items():
        if res is None or res[0] is None:
            continue
        Pb, info, cov = res
        Prel = info[2]
        ax2d.scatter(Pb[0], Pb[1], c=colors[uav], s=100, marker='x')
        ax2d.scatter(Prel[0], Prel[1], c=colors[uav], s=60, marker='o')
        ax2d.plot([Prel[0], Pb[0]], [Prel[1], Pb[1]], color=colors[uav], linestyle='--')

    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.legend()
    ax2d.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

# ================== Run and Visualize ==================
def print_result(u: str, res):
    if res is None or res[0] is None:
        print(f"{u}: No feasible solution found.")
        return
    Pb, info, cov = res
    head_deg, v, Prel, t_rel, t_det, f = info
    ang = head_deg % 360.0
    print(f"\n=== {u} 最优方案 ===")
    print(f"航向(°): {ang:.3f}")
    print(f"速度(m/s): {v:.3f}")
    print(f"爆炸(起爆)位置 (x,y,z): ({Pb[0]:.3f}, {Pb[1]:.3f}, {Pb[2]:.3f})")
    print(f"投放(释放)位置 (x,y,z): ({Prel[0]:.3f}, {Prel[1]:.3f}, {UAVS[u]['P0'][2]:.3f})")
    print(f"释放时刻 t_rel = {t_rel:.3f} s, 引信 = {f:.3f} s, 起爆时刻 t_det = {t_det:.3f} s")
    print(f"该弹遮蔽时间(中心LOS) = {cov:.3f} s")

def main():
    results = {}
    res1 = ga_sa_for_uav("FY1", pop_size=100, iters=30, elite_sa=10, dt=0.05, seed=101)
    res2 = ga_sa_for_uav("FY2", pop_size=100, iters=30, elite_sa=10, dt=0.05, seed=202)
    res3 = ga_sa_for_uav("FY3", pop_size=100, iters=30, elite_sa=10, dt=0.05, seed=303)
    results["FY1"] = res1
    results["FY2"] = res2
    results["FY3"] = res3

    print("\n================ 结果汇总 ================")
    tot = 0.0
    for u in ["FY1", "FY2", "FY3"]:
        print_result(u, results.get(u))
        if results.get(u) is not None and results[u][2] is not None:
            tot += results[u][2]
    print(f"\n三弹遮蔽时间（近似求和）：{tot:.3f} s")

    # === Visualization ===
    visualize_results(results)

if __name__ == "__main__":
    main()