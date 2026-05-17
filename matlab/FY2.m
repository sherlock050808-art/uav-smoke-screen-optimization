%% 可行解扫描 + 3D 可视化（FY1→M1；新增 x–y 线性区域约束）
clear; clc; close all;

%% ===== 场景常量 =====
g          = [0, 0, -9.8];                 % m/s^2
P_M1_start = [20000, 0, 2000];             % 导弹初始
P_decoy    = [0, 0, 0];                    % 假目标
v_m1       = 300.0;                        % 导弹速度
P_uav0     = [12000, 0, 1400];             % FY1 初始
targetC    = [0, 200, 5];                  % 真目标代表点（LOS 终点）

% —— XZ 贴近阈值（上/下方两档）
thr_above  = 30.0;     % 上方容差（m）
thr_below  = 10.0;     % 下方容差（m）

%% ===== 导弹速度向量（直飞假目标） =====
dir_m   = (P_decoy - P_M1_start);
dir_m   = dir_m / (norm(dir_m) + 1e-12);
V_m_vec = v_m1 * dir_m;

% 导弹位置函数（允许 t 外推）
missile_pos = @(t) P_M1_start + V_m_vec .* t;

%% ===== 新的 x–y 线性区域约束 =====
x_min_req  = 5000.0;
x_max_req  = 14545.2;
xy_ok = @(x,y) (x >= x_min_req) & (x <= x_max_req) & ...
               (y >= 0) & ...
               (x/5000.0 + y/200.0 >= 1.0) & ...
               (x/14545.2 + y/200.0 <= 1.0);

%% ===== 扫描网格设置（可按需调粗细）=====
theta_list = linspace(100, 178, 18);    % 航向角（度）
v_list     = 70:10:140;                 % UAV 速度
t_rel_list = 0:2.5:30;                  % 释放时刻（s）
fuse_list  = 0.5:0.5:8.0;               % 引信延时（s）

%% ===== 扫描可行解 =====
Pc_feas = [];           % 可行起爆点 [N x 3]
meta    = [];           % [theta, v, t_rel, t_fuse, t_det]
keep_t  = [];
count   = 0;

fprintf('🔍 开始扫描可行解（仅用 XZ 贴近 + z>0 + 新 x–y 约束）...\n');

for th = theta_list
    rad = deg2rad(th);
    dir_uav = [cos(rad), sin(rad), 0];
    for v = v_list
        Vuav = v * dir_uav;  % UAV 水平速度向量
        for tr = t_rel_list
            Prel = P_uav0 + Vuav * tr;  % 释放点
            for fu = fuse_list
                t_det = tr + fu;
                % 起爆点（水平匀速 + 自由落体）
                Pdet = Prel + Vuav * fu + 0.5 * g * fu^2;

                % 约束D：高度合法（z>0）
                if Pdet(3) <= 0
                    continue;
                end

                % —— 新的 x–y 线性区域约束
                if ~xy_ok(Pdet(1), Pdet(2))
                    continue;
                end

                % —— XZ 平面贴近 LOS（二分类阈值）
                Pm = missile_pos(t_det);
                A = [Pm(1),          Pm(3)];   % 导弹 (x,z)
                B = [targetC(1),     targetC(3)];   % 目标 (0,5)
                C = [Pdet(1),        Pdet(3)];  % 起爆 (x,z)

                [d, Q]   = pointSegDistXZ(C, A, B);
                is_above = (C(2) >= Q(2));      % z 比较“上/下方”

                if is_above
                    sd_ok = (d <= thr_above);
                else
                    sd_ok = (d <= thr_below);
                end
                if ~sd_ok
                    continue;
                end

                % —— 全部通过：记录
                count = count + 1;
                Pc_feas(count, :) = Pdet;
                meta(count, :)    = [th, v, tr, fu, t_det];
                keep_t(count, 1)  = t_det;
            end
        end
    end
end

fprintf('✅ 扫描完成：共找到 %d 个可行起爆点。\n', size(Pc_feas, 1));

%% ===== 3D 可视化 =====
figure('Position',[80,80,1120,760], 'Color','w', ...
       'Name','FY1→M1 可行起爆点（含新 x–y 区域约束）', 'NumberTitle','off');
set(gcf, 'Renderer', 'opengl'); hold on; grid on; box on;

% 1) 导弹飞行路径（取一段可视范围）
t_vis = linspace(0, 70, 300);  % 这里不强制时间窗，仅用于画轨迹
Mline = P_M1_start + t_vis(:) * V_m_vec;
plot3(Mline(:,1), Mline(:,2), Mline(:,3), '-', ...
    'Color',[0 0.45 0.7], 'LineWidth', 3, 'DisplayName', '导弹飞行路径');

% 2) 可行起爆点（按 y 着色）
if ~isempty(Pc_feas)
    scatter3(Pc_feas(:,1), Pc_feas(:,2), Pc_feas(:,3), 36, Pc_feas(:,2), ...
        'filled', 'MarkerFaceAlpha', 0.85, 'MarkerEdgeColor','none', ...
        'DisplayName', '可行起爆点（按Y着色）');
    cb = colorbar; cb.Label.String = 'Y 坐标 (m)'; cb.Label.FontSize = 11;
else
    text(0.5, 0.95, '未找到可行起爆点（请适当放宽阈值或加粗网格）', ...
        'Units','normalized','HorizontalAlignment','center', ...
        'Color',[0.8 0.2 0.2], 'FontWeight','bold');
end

% 3) 在 z=0 平面绘制新的 x–y 约束边界
xx = linspace(x_min_req, x_max_req, 250);
y_lo = max(0, 200*(1 - xx/5000.0));      % 下界：y>=0 与 x/5000+y/200>=1 的合并（对 x≥5000 其实为 0）
y_hi = 200*(1 - xx/14545.2);             % 上界：x/14545.2 + y/200 <= 1
y_hi(y_hi < 0) = 0;

% 填充可行带
patch([xx, fliplr(xx)], [y_lo, fliplr(y_hi)], zeros(1, numel(xx)*2), ...
      [0.85 0.92 0.98], 'FaceAlpha', 0.55, 'EdgeColor','none', ...
      'DisplayName','x–y 线性可行带（z=0投影）');

% 边界线
plot3(xx, y_lo, zeros(size(xx)), 'm-', 'LineWidth',1.5, ...
      'DisplayName','x/5000+y/200=1 与 y=0（合并下界）');
plot3(xx, y_hi, zeros(size(xx)), 'g-', 'LineWidth',1.5, ...
      'DisplayName','x/14545.2+y/200=1（上界）');

% x 范围竖线
plot3([x_min_req x_min_req], [0 max(y_hi)*1.05], [0 0], 'r--', 'LineWidth',1.2, ...
      'DisplayName','x=5000');
plot3([x_max_req x_max_req], [0 max(y_hi)*1.05], [0 0], 'r--', 'LineWidth',1.2, ...
      'DisplayName','x=14545.2');

% 4) 关键点
scatter3(targetC(1), targetC(2), targetC(3), 120, 'r', 'd', 'filled');
text(targetC(1), targetC(2), targetC(3)+60, '真目标', 'FontSize',11, ...
     'HorizontalAlignment','center', 'Color','r');

scatter3(P_decoy(1), P_decoy(2), P_decoy(3), 80, 'm', 'p', 'filled');
text(P_decoy(1), P_decoy(2), P_decoy(3)+100, '假目标', 'FontSize',10, ...
     'HorizontalAlignment','center', 'Color','m');

scatter3(P_uav0(1), P_uav0(2), P_uav0(3), 80, [0.2 0.6 0.2], '^', 'filled');
text(P_uav0(1), P_uav0(2), P_uav0(3)+120, 'FY1 起点', 'FontSize',10, ...
     'HorizontalAlignment','center', 'Color',[0.2 0.6 0.2]);

% 5) 少量 LOS（可选，仅示意）
if ~isempty(keep_t)
    losColor = [0.95 0.55 0.15];
    idxShow = unique(round(linspace(1, numel(keep_t), min(6, numel(keep_t)))));
    for k = 1:numel(idxShow)
        t_det_k = keep_t(idxShow(k));
        A3 = missile_pos(t_det_k);
        B3 = targetC;
        if k == 1
            plot3([A3(1) B3(1)], [A3(2) B3(2)], [A3(3) B3(3)], '--', ...
                  'Color', losColor, 'LineWidth', 1.5, 'DisplayName', '若干时刻的 LOS');
        else
            h = plot3([A3(1) B3(1)], [A3(2) B3(2)], [A3(3) B3(3)], '--', ...
                      'Color', losColor, 'LineWidth', 1.5);
            h.Annotation.LegendInformation.IconDisplayStyle = 'off';
        end
    end
end

% 6) 轴与视角
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title({'\bf FY1→M1 可行起爆点（含新 x–y 线性区域约束）'; ...
       '约束：x\in[5000,14545.2], y\ge0, x/5000+y/200\ge1, x/14545.2+y/200\le1'}, ...
       'FontWeight','bold');
view(45, 22); axis tight; grid on; box on;
set(gca, 'GridLineStyle','--', 'GridAlpha',0.4);
lgd = legend('show'); lgd.Location = 'northeast'; lgd.Box = 'on';
drawnow;

%% 线性可行带 + 导弹轨迹 + 随机散点( z 随导弹 z(x) 变化 ) —— 无参数扫描版
clear; clc; close all;

%% ===== 场景常量 =====
P_M1_start = [20000, 0, 2000];   % 导弹初始
P_decoy    = [0, 0, 0];          % 假目标
v_m1       = 300.0;              % 导弹速度
P_uav0     = [12000, 1400, 1400];   % FY1 位置(仅标注，不参与撒点)
targetC    = [0, 200, 5];        % 真目标(仅标注)

%% ===== 导弹直线轨迹参数化 & z(x) 函数 =====
dir_m   = (P_decoy - P_M1_start);
dir_m   = dir_m / (norm(dir_m) + 1e-12);
V_m_vec = v_m1 * dir_m;

% z(x) 与导弹轨迹一致：沿起点(20000,2000)到(0,0)的直线做线性插值
slope_zx = (P_decoy(3)    - P_M1_start(3)) / (P_decoy(1)    - P_M1_start(1));   % = 2000/20000 = 0.1
z_from_x = @(x) P_M1_start(3) + slope_zx * (x - P_M1_start(1));

%% ===== x–y 线性可行带(投影在 z=0) =====
% 约束：
%   x ∈ [5000, 14545.2]
%   y ≥ 0
%   x/5000 + y/200 ≥ 1
%   x/14545.2 + y/200 ≤ 1
x_min_req = 5000.0;
x_max_req = 14545.2;

xx   = linspace(x_min_req, x_max_req, 1000);
y_lo = max(0, 200*(1 - xx/5000.0));     % 实际对 x≥5000 该下界=0
y_hi = 200*(1 - xx/14545.2);            % 上界
y_hi(y_hi < 0) = 0;

%% ===== 在可行带上随机撒点（z 由 z(x) 给出）=====
N_pts = 2000;                                     % 想更密就加大
x_samp = x_min_req + (x_max_req - x_min_req) * rand(N_pts,1);

% 为每个 x_samp 计算其对应的上界 y_hi(x)
% 用插值拿到 y_hi(x)，下界恒为 0
y_hi_samp = interp1(xx, y_hi, x_samp, 'linear', 'extrap');
y_hi_samp(y_hi_samp < 0) = 0;

% 在 [0, y_hi(x)] 内均匀采样 y
y_samp = y_hi_samp .* rand(N_pts,1);

% z 跟随导弹轨迹 z(x)
z_samp = z_from_x(x_samp);

%% ===== 画图 =====
figure('Position',[80,80,1150,780], 'Color','w', ...
       'Name','线性可行带 + 导弹轨迹 + 随机散点(z随导弹z(x))', 'NumberTitle','off');
set(gcf, 'Renderer','opengl'); hold on; grid on; box on;

% 1) 导弹飞行轨迹（仅为参照）
t_vis  = linspace(0, 70, 300);
Mline  = P_M1_start + t_vis(:) .* V_m_vec;
plot3(Mline(:,1), Mline(:,2), Mline(:,3), '-', ...
    'Color',[0 0.45 0.7], 'LineWidth', 3, 'DisplayName','导弹飞行轨迹');

% 2) 可行带填充（投影在 z=0）
mask = y_hi >= y_lo;
if any(mask)
    x_fill = [xx(mask), fliplr(xx(mask))];
    y_fill = [y_lo(mask), fliplr(y_hi(mask))];
    z_fill = zeros(1, numel(x_fill));
    patch(x_fill, y_fill, z_fill, [0.85 0.92 0.98], ...
          'FaceAlpha', 0.55, 'EdgeColor','none', ...
          'DisplayName','x–y 线性可行带（z=0 投影）');
end

% 3) 边界线（z=0）
plot3(xx, y_lo, zeros(size(xx)), 'm-', 'LineWidth',1.5, ...
      'DisplayName','下界：max(0, 200*(1 - x/5000))');
plot3(xx, y_hi, zeros(size(xx)), 'g-', 'LineWidth',1.5, ...
      'DisplayName','上界：200*(1 - x/14545.2)');

% x 边界（竖线）
ymax_line = max([y_hi(:); 0]) * 1.05 + 10;
plot3([x_min_req x_min_req], [0 ymax_line], [0 0], 'r--', 'LineWidth',1.2, 'DisplayName','x = 5000');
plot3([x_max_req x_max_req], [0 ymax_line], [0 0], 'r--', 'LineWidth',1.2, 'DisplayName','x = 14545.2');

% 4) 随机散点（z 按导弹 z(x)），按 z 着色
sc = scatter3(x_samp, y_samp, z_samp, 8, z_samp, 'filled', ...
              'MarkerFaceAlpha', 0.8, 'MarkerEdgeColor','none', ...
              'DisplayName','可行带随机散点（z~导弹z(x)）');
cb = colorbar; cb.Label.String = 'z 高度 (m)'; cb.Label.FontSize = 11;

% 5) 关键点标注：FY1、假目标、真目标
scatter3(P_uav0(1), P_uav0(2), P_uav0(3), 120, [0.2 0.6 0.2], '^', 'filled', ...
         'DisplayName','FY1 位置');
text(P_uav0(1), P_uav0(2), P_uav0(3)+120, 'FY1', 'FontSize',10, ...
     'Color',[0.2 0.6 0.2], 'HorizontalAlignment','center');

scatter3(P_decoy(1), P_decoy(2), P_decoy(3), 90, 'm', 'p', 'filled', ...
         'DisplayName','假目标');
text(P_decoy(1), P_decoy(2), P_decoy(3)+120, '假目标', 'FontSize',10, ...
     'Color','m', 'HorizontalAlignment','center');

scatter3(targetC(1), targetC(2), targetC(3), 90, 'r', 'd', 'filled', ...
         'DisplayName','真目标');
text(targetC(1), targetC(2), targetC(3)+120, '真目标', 'FontSize',10, ...
     'Color','r', 'HorizontalAlignment','center');

% 6) 轴与视角
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title({'\bf 可行带随机散点（z 与导弹轨迹一致） + 导弹轨迹 + FY1 位置'; ...
       '约束：x\in[5000,14545.2], y\in[0, 200(1-x/14545.2)]'}, 'FontWeight','bold');
view(45, 22); axis tight; grid on; box on;
set(gca, 'GridLineStyle','--', 'GridAlpha',0.4);
lgd = legend('show'); lgd.Location = 'northeast'; lgd.Box = 'on';

%% ===== 新约束下：线性可行带 + 导弹轨迹 + 随机散点（z 随导弹 z(x) 变化）=====
clear; clc; close all;

%% ===== 场景常量 =====
P_M1_start = [20000, 0, 2000];   % 导弹初始位置
P_decoy    = [0, 0, 0];          % 假目标
v_m1       = 300.0;              % 导弹速度
P_uav0     = [6000, -3000, 700]; % FY1 位置（仅用于标注）
targetC    = [0, 200, 5];        % 真目标（仅用于标注）

%% ===== 导弹直线轨迹参数化 & z(x) 函数 =====
dir_m   = (P_decoy - P_M1_start);
dir_m   = dir_m / (norm(dir_m) + 1e-12);
V_m_vec = v_m1 * dir_m;

% z(x) 关系：导弹沿直线从 (20000, 2000) 到 (0, 0)
slope_zx = (P_decoy(3) - P_M1_start(3)) / (P_decoy(1) - P_M1_start(1)); % = -2000 / 20000 = -0.1
z_from_x = @(x) P_M1_start(3) + slope_zx * (x - P_M1_start(1));         % z = 2000 - 0.1*(x - 20000)

%% ===== 新的 x–y 线性可行带定义 =====
% 约束：
%   x ∈ [0, 10454.8]
%   y ≥ 0
%   x/10454.8 + y/200 ≤ 1
x_min_req = 0.0;
x_max_req = 10454.8;

% 构造 x 网格用于绘图
xx = linspace(x_min_req, x_max_req, 1000);

% 计算 y 的上界：由 x/10454.8 + y/200 <= 1 推出 y <= 200*(1 - x/10454.8)
y_hi = 200 * (1 - xx / 10454.8);
y_hi(y_hi < 0) = 0;  % 安全截断

% 下界为 y = 0
y_lo = zeros(size(xx));

%% ===== 在新可行带内随机撒点（z 由导弹 z(x) 给出）=====
N_pts = 1000;  % 可调密度
x_samp = x_min_req + (x_max_req - x_min_req) * rand(N_pts, 1);

% 插值得到每个 x_samp 对应的 y 上界
y_hi_samp = interp1(xx, y_hi, x_samp, 'linear', 'extrap');
y_hi_samp(y_hi_samp < 0) = 0;

% 在 [0, y_hi(x)] 内均匀采样 y
y_samp = y_hi_samp .* rand(N_pts, 1);

% z 跟随导弹轨迹 z(x)
z_samp = z_from_x(x_samp);

%% ===== 3D 可视化 =====
figure('Position', [80, 80, 1150, 780], ...
       'Color', 'w', ...
       'Name', '新约束：x∈[0,10454.8], y≥0, x/10454.8+y/200≤1', ...
       'NumberTitle', 'off');
set(gcf, 'Renderer', 'opengl');
hold on; grid on; box on;

% 1) 导弹飞行轨迹
t_vis = linspace(0, 70, 300);
Mline = P_M1_start + t_vis(:) * V_m_vec;
plot3(Mline(:,1), Mline(:,2), Mline(:,3), '-', ...
    'Color', [0 0.45 0.7], 'LineWidth', 3, 'DisplayName', '导弹飞行轨迹');

% 2) x–y 可行带填充（投影在 z=0）
patch([xx, fliplr(xx)], [y_lo, fliplr(y_hi)], zeros(1, 2*numel(xx)), ...
    [0.85 0.92 0.98], 'FaceAlpha', 0.55, 'EdgeColor', 'none', ...
    'DisplayName', 'x–y 新可行带（z=0 投影）');

% 3) 边界线（z=0）
plot3(xx, y_hi, zeros(size(xx)), 'g-', 'LineWidth', 1.8, ...
      'DisplayName', '上界：x/10454.8 + y/200 = 1');
plot3(xx, y_lo, zeros(size(xx)), 'k-', 'LineWidth', 1.2, ...
      'DisplayName', '下界：y = 0');

% x 范围竖线
ymax_line = max(y_hi) * 1.1;
plot3([x_min_req x_min_req], [0 ymax_line], [0 0], 'r--', 'LineWidth', 1.3, 'DisplayName', 'x = 0');
plot3([x_max_req x_max_req], [0 ymax_line], [0 0], 'r--', 'LineWidth', 1.3, 'DisplayName', 'x = 10454.8');

% 4) 随机散点（z 按导弹 z(x)），按 z 着色
scatter3(x_samp, y_samp, z_samp, 9, z_samp, 'filled', ...
         'MarkerFaceAlpha', 0.85, 'MarkerEdgeColor', 'none', ...
         'DisplayName', '可行带随机散点（z~导弹z(x)）');
cb = colorbar;
cb.Label.String = '高度 Z (m)';
cb.Label.FontSize = 11;

% 5) 关键点标注
% FY1
scatter3(P_uav0(1), P_uav0(2), P_uav0(3), 120, [0.2 0.6 0.2], '^', 'filled');
text(P_uav0(1), P_uav0(2), P_uav0(3)+120, 'FY1', 'FontSize', 10, ...
     'Color', [0.2 0.6 0.2], 'HorizontalAlignment', 'center');

% 假目标
scatter3(P_decoy(1), P_decoy(2), P_decoy(3), 90, 'm', 'p', 'filled');
text(P_decoy(1), P_decoy(2), P_decoy(3)+120, '假目标', 'FontSize', 10, ...
     'Color', 'm', 'HorizontalAlignment', 'center');

% 真目标
scatter3(targetC(1), targetC(2), targetC(3), 90, 'r', 'd', 'filled');
text(targetC(1), targetC(2), targetC(3)+120, '真目标', 'FontSize', 10, ...
     'Color', 'r', 'HorizontalAlignment', 'center');

% 6) 轴与视角
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title({'\bf 新约束：随机散点分布（z 跟随导弹轨迹）'; ...
       '约束：x\in[0,10454.8], y\ge0, x/10454.8+y/200\le1'}, ...
       'FontWeight', 'bold');
view(45, 22);
axis tight;
grid on; box on;
set(gca, 'GridLineStyle', '--', 'GridAlpha', 0.4);

% 图例
lgd = legend('show');
lgd.Location = 'northeast';
lgd.Box = 'on';
lgd.FontSize = 9;

drawnow;

fprintf('✅ 新约束下的理想起爆面散点图绘制完成。\n');