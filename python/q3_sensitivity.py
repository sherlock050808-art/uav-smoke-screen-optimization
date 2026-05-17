# -*- coding: utf-8 -*-
# 问题三：单变量敏感性分析
# 对导弹速度、云团下沉速率等关键参数进行±10%敏感性分析，量化各参数对遮蔽时长的影响

import numpy as np
import matplotlib.pyplot as plt

# ===================== 全局美观样式 =====================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']   # 中文
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.labelweight'] = 'bold'               # 坐标轴标签加粗
plt.rcParams['axes.titleweight'] = 'bold'               # 标题加粗
plt.rcParams['figure.dpi'] = 100
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.linewidth'] = 0.8

# ===================== 物理与几何常量（全局可覆盖） =====================
# 重力、初始位置、速度、目标、云团参数等 —— 这些将用于“单变量敏感性”的 params_override
G_VEC         = np.array([0.0, 0.0, -9.8])     # m/s^2
P_M1_START    = np.array([20000.0, 0.0, 2000.0])  # 导弹初始
V_M1_SPEED    = 300.0                          # m/s
P_UAV_START   = np.array([17800.0, 0.0, 1800.0])   # FY1 初始
P_DECOY       = np.array([0.0, 0.0, 0.0])      # 假目标（原点）
# 代表点（采用“上、下、前缘”三点判定，需要三点均被遮挡才算有效）
TRUE_TARGET_POINTS = [
    np.array([0.0, 200.0, 10.0]),  # 顶
    np.array([0.0, 200.0, 0.0]),   # 底
    np.array([0.0, 193.0, 5.0])    # 前缘
]
SMOKE_R       = 10.0   # m   云团半径
SMOKE_SINK    = 3.0    # m/s 云团下沉速度
SMOKE_T       = 20.0   # s   有效遮蔽时间窗


# ===================== 几何工具：点到线段距离（用于遮蔽判定） =====================
def point_to_segment_distance_sq(P, A, B):
    """
    返回点P到线段AB的**平方距离**（避免频繁开方）
    """
    AB = B - A
    AP = P - A
    ab2 = np.dot(AB, AB)
    if ab2 < 1e-12:  # A≈B，退化为点
        return np.dot(P - A, P - A)
    t = np.dot(AP, AB) / ab2
    t = np.clip(t, 0.0, 1.0)
    closest = A + t * AB
    d2 = np.dot(P - closest, P - closest)
    return d2


# ===================== 主评估函数：三弹并集遮蔽时长 =====================
def evaluate_cover_time(solution, dt=0.03, params_override=None):
    """
    评估三枚烟幕弹的**并集遮蔽时长**。
    solution: [theta, v_uav, t_rel1, d12, d23, fuse1, fuse2, fuse3]
      - theta: FY1 航向角（度，x轴正向为0度，逆时针）
      - v_uav: FY1 速度（m/s）
      - t_rel1: 第1枚投放时刻（s）
      - d12: 第2枚与第1枚的间隔 ≥ 1s
      - d23: 第3枚与第2枚的间隔 ≥ 1s
      - fuse_k: 第k枚引信时间（s）
    dt: 时间离散步长（s）
    params_override: 可选字典，覆盖全局参数（用于敏感性分析）
      支持 key：'G_VEC','SMOKE_R','SMOKE_SINK','SMOKE_T',
                 'P_M1_START','V_M1_SPEED','P_UAV_START'
    """
    # 读取全局并按需覆盖
    G = params_override.get('G_VEC', G_VEC) if params_override else G_VEC
    Pm0 = params_override.get('P_M1_START', P_M1_START) if params_override else P_M1_START
    Vm1_speed = params_override.get('V_M1_SPEED', V_M1_SPEED) if params_override else V_M1_SPEED
    Puav0 = params_override.get('P_UAV_START', P_UAV_START) if params_override else P_UAV_START
    smoke_r = params_override.get('SMOKE_R', SMOKE_R) if params_override else SMOKE_R
    smoke_sink = params_override.get('SMOKE_SINK', SMOKE_SINK) if params_override else SMOKE_SINK
    smoke_T = params_override.get('SMOKE_T', SMOKE_T) if params_override else SMOKE_T

    # 解码策略
    theta, v_uav, t_rel1, d12, d23, fuse1, fuse2, fuse3 = solution
    t_rel2 = t_rel1 + max(d12, 1.0)  # 至少间隔1s
    t_rel3 = t_rel2 + max(d23, 1.0)

    # FY1 飞行速度向量（水平等高直线）
    rad = np.deg2rad(theta)
    dir_xy = np.array([np.cos(rad), np.sin(rad), 0.0])
    V_uav_vec = v_uav * dir_xy

    # 各弹：投放点 / 起爆点 / 起爆时刻
    t_rels = [t_rel1, t_rel2, t_rel3]
    fuses  = [fuse1, fuse2, fuse3]

    det_points = []
    det_times  = []
    for k in range(3):
        t_rel_k = t_rels[k]
        tf_k = fuses[k]
        # 投放点（等高直线）
        P_rel_k = Puav0 + V_uav_vec * t_rel_k
        # 起爆时刻
        t_det_k = t_rel_k + tf_k
        # 起爆点（初速度=V_uav_vec，自由落体）
        P_det_k = P_rel_k + V_uav_vec * tf_k + 0.5 * G * (tf_k**2)
        det_points.append(P_det_k)
        det_times.append(t_det_k)

    # 导弹方向（直指原点）
    dir_m = P_DECOY - Pm0
    V_m1_vec = Vm1_speed * dir_m / (np.linalg.norm(dir_m) + 1e-12)

    # 模拟时间窗：从最早起爆到最晚起爆 + 有效期
    t0 = min(det_times)
    t1 = max(det_times) + smoke_T
    total = 0.0
    # 循环时间
    t = t0
    while t < t1:
        Pm = Pm0 + V_m1_vec * t  # t 时刻导弹
        # 若任意一枚在有效期内且同时遮蔽三代表点，则记时
        occluded_any = False
        for k in range(3):
            tk = det_times[k]
            if tk <= t < tk + smoke_T:
                # 云团球心
                Pc = det_points[k] + np.array([0.0, 0.0, -smoke_sink]) * (t - tk)
                # 三点必须全部被遮蔽
                all_blocked = True
                for T in TRUE_TARGET_POINTS:
                    d2 = point_to_segment_distance_sq(Pc, Pm, T)
                    if d2 > smoke_r**2:
                        all_blocked = False
                        break
                if all_blocked:
                    occluded_any = True
                    break
        if occluded_any:
            total += dt
        t += dt
    return total


# ===================== 有效性检验：步长收敛 =====================
def validity_checks(solution):
    dts  = [0.08, 0.06, 0.04, 0.03, 0.02]
    vals = [evaluate_cover_time(solution, dt=d) for d in dts]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(dts, vals, 'o-', lw=2, color='#284B63')
    ax.invert_xaxis()
    ax.set_xlabel('时间步长 Δt (s)')
    ax.set_ylabel('并集遮蔽时长 (s)')
    ax.set_title('离散步长收敛性检验')
    ax.grid(True, alpha=0.3)

    # 像素偏移标注，避免“漂太远”
    for x, y in zip(dts, vals):
        ax.annotate(f'{y:.3f}', xy=(x, y),
                    xytext=(0, 8), textcoords='offset points',
                    ha='center', va='bottom', fontsize=9)

    ymin, ymax = min(vals), max(vals)
    ypad = max(0.05, 0.12 * (ymax - ymin if ymax > ymin else 1.0))
    ax.set_ylim(ymin - ypad, ymax + ypad)

    fig.tight_layout()
    plt.show()

    print(f'[有效性结论] Δt 收敛性：Δt=0.03 → 0.02 的差值 = {abs(vals[-2]-vals[-1]):.3f} s；'
          f'建议阈值 < 0.2 s 视为收敛。')


# ===================== 单图美化辅助 =====================
def _beautify_axes(ax, title, xlabel='并集遮蔽时长 (s)', ylabel='次数'):
    ax.set_title(title, fontsize=14, pad=10)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=6)
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

def _stats_textbox(ax, vals, baseline=None):
    mean = np.mean(vals); std = np.std(vals)
    p05, p50, p95 = np.percentile(vals, [5, 50, 95])
    lines = [
        f'均值: {mean:.3f} s',
        f'标准差: {std:.3f} s',
        # f'P5/P50/P95: {p05:.3f}/{p50:.3f}/{p95:.3f} s'
    ]
    if baseline is not None:
        lines.insert(0, f'基线: {baseline:.3f} s')
    txt = '\n'.join(lines)
    ax.text(0.98, 0.98, txt,
            transform=ax.transAxes,
            fontsize=11, va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.9, edgecolor='lightgray'))


# ===================== 单变量敏感性（每个参数一张图） =====================
def single_param_sensitivity_separate_figs(
    solution,
    runs=200,
    noise=0.10,
    dt_eval=0.03,
    save_png=False,
    out_prefix='sens_'
):
    """
    单变量原则：一次只对一个参数加入 ±noise 的乘性（或坐标单轴）扰动，
    其他参数保持 baseline 不变。每个参数单独出散点图。
    可视化元素：
      - 抖动散点（避免重叠）
      - 基线竖线（Baseline）
      - p05~P95 分位阴影带 + P50 虚线
      - 底部 rug 标记
      - 右上角统计信息框（基线/均值/标准差）
    """
    baseline = evaluate_cover_time(solution, dt=dt_eval)

    def sampler_scalar(global_key, pretty_name):
        def _sampler():
            scale = np.random.uniform(1-noise, 1+noise)
            return {global_key: globals()[global_key] * scale}, pretty_name
        return _sampler

    def sampler_gz():
        scale = np.random.uniform(1-noise, 1+noise)
        return ({'G_VEC': np.array([0.0, 0.0, G_VEC[2]*scale])}, '重力 g_z')

    def sampler_point(vec_key, pretty_name, idx, axis_name):
        base = globals()[vec_key]
        def _sampler():
            scale = np.random.uniform(1-noise, 1+noise)
            v = base.copy(); v[idx] = base[idx] * scale
            return ({vec_key: v}, f'{pretty_name}[{axis_name}]')
        return _sampler

    # 待测列表（10个）
    samplers = [
        sampler_scalar('V_M1_SPEED', '导弹速度'),
        sampler_scalar('SMOKE_SINK', '云团下沉速率'),
        sampler_scalar('SMOKE_R',    '云团有效半径'),
        sampler_gz,
        sampler_point('P_UAV_START', '无人机初始位置', 0, 'x坐标'),
        sampler_point('P_UAV_START', '无人机初始位置', 1, 'y坐标'),
        sampler_point('P_UAV_START', '无人机初始位置', 2, 'z坐标'),
        sampler_point('P_M1_START',  '导弹初始位置',   0, 'x坐标'),
        sampler_point('P_M1_START',  '导弹初始位置',   1, 'y坐标'),
        sampler_point('P_M1_START',  '导弹初始位置',   2, 'z坐标'),
    ]

    rng = np.random.default_rng(2025)

    for gen_sampler in samplers:
        vals = []
        for _ in range(runs):
            params_override, pretty_name = gen_sampler()
            v = evaluate_cover_time(solution, dt=dt_eval, params_override=params_override)
            vals.append(v)
        vals = np.array(vals)

        # 统计量
        mean = np.mean(vals); std = np.std(vals)
        p05, p50, p95 = np.percentile(vals, [5, 50, 95])

        # 抖动散点位置（y 轴用零线附近的随机抖动；隐藏 y 轴）
        jitter = rng.uniform(-0.35, 0.35, size=runs)
        y = jitter

        # 画图
        fig, ax = plt.subplots(figsize=(9, 4.6))

        # 分位区间阴影 & 中位数
        ax.axvspan(p05, p95, color='#A8DADC', alpha=0.25, label='p05~P95')
        ax.axvline(p50, color='#1D3557', linestyle='--', lw=1.8, label=f'P50={p50:.2f}s')

        # 基线
        ax.axvline(baseline, color='#FF6F61', lw=2.2, label=f'Baseline={baseline:.2f}s')

        # 抖动散点
        ax.scatter(vals, y, s=30, color='#457B9D', alpha=0.85,
                   edgecolor='white', linewidth=0.6, zorder=3, label='样本')

        # 底部 rug 标记
        ax.plot(vals, np.full_like(vals, -0.48), '|', color='#6EC6FF', alpha=0.8, markersize=10)

        # 轴与标题
        _beautify_axes(
            ax,
            title=f'单变量敏感性：{pretty_name}  ',
            xlabel='并集遮蔽时长 (s)',
            ylabel=''
        )
        ax.set_yticks([])                         # 隐藏 y 轴刻度
        ax.set_ylim(-0.6, 0.6)                    # 压扁成条带，便于横向比较

        # x 轴留白（避免点贴边）
        xmin, xmax = vals.min(), vals.max()
        span = max(0.2, 0.12*(xmax - xmin if xmax > xmin else 1.0))
        ax.set_xlim(xmin - span, xmax + span)

        # 统计框
        ax.text(0.98, 0.98,
                f'基线: {baseline:.3f} s\n均值: {mean:.3f} s\n标准差: {std:.3f} s',
                transform=ax.transAxes, fontsize=11, va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.92, edgecolor='lightgray'))

        ax.legend(loc='upper left', frameon=False, fontsize=11)

        fig.tight_layout()
        if save_png:
            safe_name = pretty_name.replace(' ', '_')
            fig.savefig(f'{out_prefix}{safe_name}_scatter.png', dpi=170)
        plt.show()



# ===================== 主程序：用你的种子解做检验 =====================
if __name__ == '__main__':
    # 你给的最优解（第三问三弹协同）
    seed_solution = [179.498, 107.721, 0.054,  2.661,  2.304, 3.186,  4.404, 5.000]

    # 1) 基线遮蔽时长
    base_ct = evaluate_cover_time(seed_solution, dt=0.03)
    print(f'[Baseline] 并集遮蔽时长 = {base_ct:.3f} s (dt=0.03s)')

    # 2) 有效性检验：离散步长收敛
    validity_checks(seed_solution)

    # 3) 单变量敏感性分析：每个参数出一张图（更易读）
    print("\n【单变量敏感性：逐个参数加噪声，其余保持不变（单图输出）】")
    single_param_sensitivity_separate_figs(
        seed_solution,
        runs=200,          # 每个参数蒙特卡洛样本数
        noise=0.10,        # ±10% 噪声
        dt_eval=0.03,      # 与 baseline 同步
        save_png=False,    # 如需保存图改 True
        out_prefix='sens_' # PNG 文件前缀
    )
