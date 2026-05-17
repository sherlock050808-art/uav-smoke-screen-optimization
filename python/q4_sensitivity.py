# -*- coding: utf-8 -*-
# 问题四：多无人机协同敏感性分析
# 对FY2解空间参数(a,b,e)进行敏感性分析，估计可行域体积与最优值的相关性

# -*- coding: utf-8 -*-
"""
FY2 解空间(a,b,e)对最优遮蔽时间的影响 —— 快速敏感性 + 保留绘图
- 不跑 GA/SA；改为在可行域内随机采样候选起爆点(可达性校验)，逐点评估遮蔽时间，取最大值近似“最优值”
- 对 a,b,e 各做 ±10% 乘性噪声敏感性；估计“可行域体积代理”与最优值的相关性
- 每个参数单独绘图：散点 + Rug + 基线 + P05/P50/P95 + 统计框
- 修复：info 统一为 6 元组 (head, v, Prel, t_rel, t_det, f)
"""

import numpy as np
import math, random
import matplotlib.pyplot as plt
from statistics import mean, pstdev
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']   # 中文
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.labelweight'] = 'bold'               # 坐标轴标签加粗
plt.rcParams['axes.titleweight'] = 'bold'               # 标题加粗
plt.rcParams['figure.dpi'] = 100
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.linewidth'] = 0.8
try:
    from scipy.stats import pearsonr
except Exception:
    pearsonr = None  # 如无 scipy，则相关性不计算

# ---------------- 常量与几何 ----------------
g=9.8
SMOKE_R=10.0
SMOKE_SINK=3.0
SMOKE_T=20.0

P_M1_START = np.array([20000.0, 0.0, 2000.0])
P_DECOY    = np.array([0.0, 0.0, 0.0])
V_M1_SPEED = 300.0

TARGET_CENTER = np.array([0.0,200.0,5.0])
P_UAV_FY2     = np.array([12000.0,1400.0,1400.0])

def missile_dir(P0=None):
    if P0 is None: P0 = P_M1_START
    d = P_DECOY - P0
    n = np.linalg.norm(d) + 1e-12
    return d/n

def T_miss(P0=None, v=V_M1_SPEED):
    if P0 is None: P0 = P_M1_START
    return float(np.linalg.norm(P0 - P_DECOY)/v)

U_M0 = missile_dir(P_M1_START)
T_M  = T_miss(P_M1_START, V_M1_SPEED)

def P_M(t):  # 导弹位置
    return P_M1_START + U_M0*(V_M1_SPEED * t)

def point_to_segment_distance(P, A, B):
    AB = B - A
    ab2 = float(AB @ AB)
    if ab2 < 1e-12:
        closest = A
    else:
        tau = float(((P - A) @ AB) / ab2)
        tau = 0.0 if tau<0.0 else (1.0 if tau>1.0 else tau)
        closest = A + tau*AB
    return float(np.linalg.norm(P - closest))

def coverage_time_for_burst(Pb, t_det, dt=0.08, R=SMOKE_R, vs=SMOKE_SINK):
    """中心LOS判定：云团中心到 LOS(M(t)->TARGET_CENTER) 距离 ≤ R 计时。"""
    if t_det is None: return 0.0
    t0 = max(0.0, t_det); t1 = min(T_M, t_det + SMOKE_T)
    if t1 <= t0: return 0.0
    total=0.0; t=t0
    while t < t1 - 1e-12:
        Pc = np.array([Pb[0], Pb[1], Pb[2] - vs*(t - t_det)])
        d  = point_to_segment_distance(Pc, P_M(t), TARGET_CENTER)
        if d <= R + 1e-9: total += dt
        t += dt
    return total

# ---------------- FY2 可行域(a,b,e)与可达性 ----------------
def fy2_feasible(x,y,z, a,b,e):
    return (y>=0.0 and a<=x<=b and (x/14545.2 + y/e)<=1.0 and (x/a + y/e)>=1.0
            and (1980.0 - 0.1*x) <= z <= (2020.0 - 0.1*x))

def delivery_plan_for_burst(Pb, UAV_P=P_UAV_FY2):
    """定高直线；由 Pb 推导引信/释放/时序，检查可达性。统一返回 6 元组 info。"""
    P0 = UAV_P; zu = P0[2]
    if Pb[2] >= zu: return (False,)*7
    f = math.sqrt(max(0.0, 2.0*(zu - Pb[2])/g))
    dxy = np.array([Pb[0]-P0[0], Pb[1]-P0[1]]); D = float(np.linalg.norm(dxy))
    if D < 1e-9: return (False,)*7
    ux, uy = dxy/D
    head_deg = math.degrees(math.atan2(uy, ux))
    v = 140.0 if f<=1e-9 else min(140.0, D/f)
    v = max(70.0, v)
    t_det = D/v
    t_rel = t_det - f
    if t_rel < -1e-6 or t_det >= T_M:  # 必须在导弹时窗内起爆
        return (False,)*7
    Prel = P0 + np.array([ux*v*t_rel, uy*v*t_rel, 0.0])
    return True, head_deg, v, Prel, t_rel, t_det, f

def sample_candidates_fast(a,b,e, N=250, seed=None):
    """在 FY2(a,b,e) 内快速采样 N 个“可达”的起爆点候选（不可达则丢弃）。
       info 统一保存为 6 元组: (head, v, Prel, t_rel, t_det, f)
    """
    rng = np.random.default_rng(seed)
    out = []
    trials = 0
    while len(out) < N and trials < N*40:
        trials += 1
        x = rng.uniform(a,b)
        y_low = max(0.0, e*(1.0 - x/a))
        y_up  = e*(1.0 - x/14545.2)
        if y_up <= y_low: continue
        y = rng.uniform(y_low, y_up)
        z_low = 1980.0 - 0.1*x
        z_up  = 2020.0 - 0.1*x
        z = rng.uniform(z_low, z_up)
        if not fy2_feasible(x,y,z,a,b,e): continue
        Pb = np.array([x,y,z])
        ok, head, v, Prel, t_rel, t_det, f = delivery_plan_for_burst(Pb)
        if not ok: continue
        out.append((Pb, (head, v, Prel, t_rel, t_det, f)))  # 仅 6 项
    return out  # [(Pb, info), ...]

def best_cover_time_by_sampling(a,b,e, N=250, dt=0.08, seed=None):
    """采样法近似最优遮蔽时间：评估候选并取最大值；返回 (best_cov, Pb, info)。"""
    pairs = sample_candidates_fast(a,b,e, N=N, seed=seed)
    if not pairs:
        return 0.0, None, None
    best_cov = -1.0; best = None
    for Pb, info in pairs:
        head, v, Prel, t_rel, t_det, f = info  # 6 项
        cov = coverage_time_for_burst(Pb, t_det, dt=dt)
        if cov > best_cov:
            best_cov = cov; best = (Pb, info)
    return max(0.0, best_cov), (None if best is None else best[0]), (None if best is None else best[1])

# ---------------- 可行域体积代理（非常快的蒙特卡洛） ----------------
def estimate_volume_proxy(a,b,e, samples=8000):
    """体积代理 ≈ E[ y_len(x)*z_len(x) ] * (b-a) ，其中
       y_len = max(0, e*(1 - x/14545.2) - max(0, e*(1 - x/a)) ),
       z_len = (2020 - 0.1x) - (1980 - 0.1x) = 40（恒定），但遇到 y_len<=0 时置零。
    """
    if b <= a or e <= 0: return 0.0
    xs = np.random.uniform(a,b,size=samples)
    y_len = np.maximum(0.0, e*(1.0 - xs/14545.2) - np.maximum(0.0, e*(1.0 - xs/a)))
    z_len = (2020.0 - 0.1*xs) - (1980.0 - 0.1*xs)  # == 40
    eff = (y_len>0).astype(float)
    Vhat = np.mean(y_len * z_len * eff) * (b - a)
    return float(max(0.0, Vhat))

# ---------------- 绘图工具（每个参数一张图） ----------------
def plot_param_scatter(vals, base_cov, title, save_png=False, filename='sens.png'):
    vals = np.asarray(vals, dtype=float)
    runs = len(vals)
    rng = np.random.default_rng(2025)
    jitter = rng.uniform(-0.35, 0.35, size=runs)
    y = jitter

    p05, p50, p95 = np.percentile(vals, [5,50,95])
    mu, sd = float(np.mean(vals)), float(np.std(vals))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    # P05/P50/P95 + Baseline 竖线
    # 在绘图函数 plot_param_scatter 里：
    ax.axvspan(p05, p95, color='#A8DADC', alpha=0.25, label='P05~P95')
    ax.axvline(p05, linestyle=':', linewidth=1.5, label='P05')
    ax.axvline(p50, linestyle='--', linewidth=1.8, label='P50')
    ax.axvline(p95, linestyle=':', linewidth=1.5, label='P95')
    ax.axvline(base_cov, linewidth=2.2, label=f'Baseline={base_cov:.2f}s')
    # 散点 + rug
    ax.scatter(vals, y, s=28)
    ax.plot(vals, np.full_like(vals, -0.48), '|', markersize=10)

    ax.set_title(title)
    ax.set_xlabel('最优遮蔽时间 (s)')
    ax.set_yticks([]); ax.set_ylim(-0.6, 0.6)

    # x 轴留白
    xmin, xmax = float(vals.min()), float(vals.max())
    span = max(0.2, 0.12*(xmax - xmin if xmax > xmin else 1.0))
    ax.set_xlim(xmin - span, xmax + span)

    # 统计框
    txt = f'基线: {base_cov:.3f}s\n均值: {mu:.3f}s\n标准差: {sd:.3f}s'
    ax.text(0.98, 0.98, txt, transform=ax.transAxes, fontsize=11,
            va='top', ha='right', bbox=dict(boxstyle='round,pad=0.35', alpha=0.90))
    ax.legend(loc='upper left', frameon=False, fontsize=10)

    fig.tight_layout()
    if save_png:
        fig.savefig(filename, dpi=170)
    plt.show()

# ---------------- 主流程：单变量±10%敏感性（含绘图） ----------------
def run_sensitivity_fast_with_plots(RUNS=60, NOISE=0.10, N_CAND=250, DT=0.08, seed=2025, save_png=False, prefix='fy2_sens_'):
    rng = np.random.default_rng(seed)
    a0, b0, e0 = 5000.0, 14545.2, 200.0

    base_cov, base_Pb, base_info = best_cover_time_by_sampling(a0,b0,e0, N=N_CAND, dt=DT, seed=seed)
    base_vol = estimate_volume_proxy(a0,b0,e0)
    print(f"[Baseline] best_cover={base_cov:.3f}s, volume≈{base_vol:.3e}")

    all_stats = {}
    for key in ['a','b','e']:
        vals=[]; vols=[]
        for _ in range(RUNS):
            a,b,e = a0,b0,e0
            if key=='a':
                a = float(a0 * rng.uniform(1-NOISE, 1+NOISE))
                if a >= b: a = 0.99*b
            elif key=='b':
                b = float(b0 * rng.uniform(1-NOISE, 1+NOISE))
                if b <= a: b = 1.01*a
            else: # 'e'
                e = float(e0 * rng.uniform(1-NOISE, 1+NOISE))
                if e <= 1e-6: e = 1e-6

            cov, _, _ = best_cover_time_by_sampling(a,b,e, N=N_CAND, dt=DT,
                                                    seed=int(rng.integers(1,10**9)))
            vals.append(cov)
            vols.append(estimate_volume_proxy(a,b,e, samples=4000))

        mu, sd = mean(vals), (pstdev(vals) if len(vals)>1 else 0.0)
        p05, p50, p95 = np.percentile(vals, [5,50,95])
        if pearsonr is not None:
            r, p = pearsonr(vols, vals)
        else:
            r, p = float('nan'), float('nan')

        # 绘图
        title = {
            'a': f'FY2 单变量敏感性：参数 a（x 下界） ±{int(NOISE*100)}%',
            'b': f'FY2 单变量敏感性：参数 b（x 上界） ±{int(NOISE*100)}%',
            'e': f'FY2 单变量敏感性：参数 e（斜不等式分母） ±{int(NOISE*100)}%',
        }[key]
        plot_param_scatter(
            vals, base_cov, title,
            save_png=save_png, filename=f'{prefix}{key}.png'
        )

        print(f"\n[{key}] mean={mu:.3f}s, std={sd:.3f}s, P05={p05:.3f}, P50={p50:.3f}, P95={p95:.3f}")
        print(f"     corr(volume, best) = r={r:.3f}, p={p:.3f}")
        all_stats[key] = {'mean':mu,'std':sd,'p05':p05,'p50':p50,'p95':p95,'r':r,'p':p}

    print("\n=== 简要结论（可写进报告） ===")
    name = {'a':'x下界 a','b':'x上界 b','e':'斜约束分母 e'}
    for k in ['a','b','e']:
        v = all_stats[k]
        print(f"- {name[k]}: 均值 {v['mean']:.3f}s (基线 {base_cov:.3f}s), "
              f"Std {v['std']:.3f}s, 相关 r={v['r']:.3f} (p={v['p']:.3f})")

# ---------------- 入口 ----------------
if __name__ == '__main__':
    # 速度/精度权衡：你可以把 RUNS=40, N_CAND=180, DT=0.10 再提速
    run_sensitivity_fast_with_plots(
        RUNS=60, NOISE=0.10, N_CAND=250, DT=0.08,
        seed=2025, save_png=False, prefix='fy2_sens_'
    )
