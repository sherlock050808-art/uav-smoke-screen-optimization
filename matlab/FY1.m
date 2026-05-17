%% 可行解扫描 + 3D 散点可视化（FY1→M1，按最新 (x,y) 约束）
clear; clc; close all;

%% ===== 场景常量 =====
g          = [0, 0, -9.8];                    % 重力加速度 (m/s^2)
P_M1_start = [20000, 0, 2000];                 % 导弹初始
P_decoy    = [0, 0, 0];                        % 假目标（导弹飞向点）
v_m1       = 300.0;                            % 导弹速度
P_uav0     = [17800, 0, 1800];                 % FY1 初始
targetC    = [0, 200, 5];                      % 真目标参考点（LOS 终点）
T_miss     = norm(P_M1_start - P_decoy) / v_m1;

% —— 其它几何筛选参数
lead_x     = 10.0;     % “导弹是否已飞过”判定阈值（x 方向余量）
thr_above  = 30.0;     % XZ：起爆点在 LOS “上方”时允许的最大距离
thr_below  = 10.0;     % XZ：起爆点在 LOS “下方”时允许的最大距离

%% ===== 新的 (x,y) 线性约束（你最新给定的版本）=====
x_min_req  = 15875.0;
x_max_req  = 20000.0;
xy_ok = @(x,y) (x >= x_min_req) & (x <= x_max_req) & ...
               (y >= 0) & ...
               (0.01*x + y <= 200) & ...
               ((x/15875) + (y/200) >= 1);

%% ===== 导弹运动 =====
dir_m   = (P_decoy - P_M1_start);
dir_m   = dir_m / (norm(dir_m)+1e-12);
V_m_vec = v_m1 * dir_m;
missile_pos = @(t) P_M1_start + V_m_vec .* t;

%% ===== 参数网格（可按需调细/加粗）=====
theta_list = linspace(100, 178, 16);    % 航向角（°）
v_list     = 80:15:140;                 % FY1 速度
t_rel_list = 0:2.5:25;                  % 释放时刻
fuse_list  = 0.5:0.75:6.5;              % 引信延时

%% ===== 扫描可行解 =====
Pc_feas = [];           % 可行起爆点 [N x 3]
meta    = [];           % 对应参数 [theta, v, t_rel, fuse, t_det]
keep_t  = [];           % 可行解对应起爆时刻
count   = 0;

fprintf('🔍 开始扫描可行解...\n');

for th = theta_list
    rad = th * pi/180;                 % 用 pi/180 兼容低版本
    dir_uav = [cos(rad), sin(rad), 0]; % FY1 水平方向
    
    for v = v_list
        Vuav = v * dir_uav;            % FY1 速度向量
        
        for tr = t_rel_list
            Prel = P_uav0 + Vuav * tr; % 释放点
            
            for fu = fuse_list
                t_det = tr + fu;       % 起爆时刻
                if t_det < 0 || t_det > T_miss
                    continue;
                end

                % 起爆点：水平匀速 + 垂向自由落体
                Pdet = Prel + Vuav * fu + 0.5 * g * fu^2;

                % 约束A：未被导弹“飞过”（x 方向）
                Pm = missile_pos(t_det);
                if (Pm(1) < Pdet(1)) && (Pdet(1) - Pm(1) > lead_x)
                    continue;  % 导弹已明显越过起爆点的 x，错过遮蔽窗口
                end

                % 约束B：最新的 (x,y) 多重线性约束
                if ~xy_ok(Pdet(1), Pdet(2))
                    continue;
                end

                % 约束C：XZ 平面横向距离（二类阈值）
                % 取当前时刻的 LOS（导弹→真目标），在 XZ 平面上做点到线段距离
                A = [Pm(1), targetC(3) + 0*(Pm(3)-targetC(3))]; %#ok<NASGU>
                % 这里 B 就是 (0,5)，A 用实际导弹 z: 
                A = [Pm(1), Pm(3)];
                B = [targetC(1), targetC(3)];   % = (0, 5)
                C = [Pdet(1), Pdet(3)];         % 起爆点 XZ
                [d, Q] = pointSegDistXZ(C, A, B);

                % 上/下方判断：C.z >= Q.z 视为“上方”
                is_above = (C(2) >= Q(2));
                if is_above
                    sd_ok = (d <= thr_above);
                else
                    sd_ok = (d <= thr_below);
                end
                if ~sd_ok
                    continue;
                end

                % 约束D：高度合法（不能在地下）
                if Pdet(3) <= 0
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
figure('Position',[80,80,1100,760], 'Color','w', ...
       'Name','FY1→M1 可行起爆点 (最新 x,y 约束版)', 'NumberTitle','off');
set(gcf, 'Renderer','opengl'); hold on; grid on; box on;

% 1) 导弹飞行路径
tline = linspace(0, T_miss, 300);
Mline = P_M1_start + tline(:) * V_m_vec;
plot3(Mline(:,1), Mline(:,2), Mline(:,3), '-', 'Color',[0 0.45 0.7], ...
      'LineWidth', 3, 'DisplayName', '导弹飞行路径');

% 2) 可行起爆点（按 y 着色）
if ~isempty(Pc_feas)
    scatter3(Pc_feas(:,1), Pc_feas(:,2), Pc_feas(:,3), 36, Pc_feas(:,2), ...
        'filled', 'MarkerFaceAlpha', 0.85, 'MarkerEdgeColor','none', ...
        'DisplayName', '可行起爆点（按Y着色）');
    cb = colorbar; cb.Label.String = 'Y 坐标 (m)'; cb.Label.FontSize = 11;
end

% 3) 在 z=0 平面画 (x,y) 约束边界，便于直观理解
xx = linspace(x_min_req, x_max_req, 200);
y_lineB = zeros(size(xx));                 % y = 0   （B 下界）
y_lineC = 200 - 0.01*xx;                   % 0.01x + y = 200  （C 上界）
y_lineD = 200*(1 - xx/15875);              % x/15875 + y/200 = 1  （D 下界）

plot3(xx, y_lineB, zeros(size(xx)), 'k-', 'LineWidth',1.5, 'DisplayName','y = 0');
plot3(xx, y_lineC, zeros(size(xx)), 'm-', 'LineWidth',1.5, 'DisplayName','0.01x + y = 200');
plot3(xx, y_lineD, zeros(size(xx)), 'g-', 'LineWidth',1.5, 'DisplayName','x/15875 + y/200 = 1');

% x 边界
ycap = max([y_lineC(:); y_lineD(:); 0]) + 10;
plot3([x_min_req x_min_req],[0 ycap],[0 0], 'r--','LineWidth',1.2,'DisplayName','x=15875');
plot3([x_max_req x_max_req],[0 ycap],[0 0], 'r--','LineWidth',1.2,'DisplayName','x=20000');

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

% 5) 展示若干时刻的 LOS（导弹→真目标）
if ~isempty(keep_t)
    losColor = [0.95 0.55 0.15];
    idxShow  = unique(round(linspace(1, numel(keep_t), min(6, numel(keep_t))))); % 最多 6 条
    for k = 1:numel(idxShow)
        t_det = keep_t(idxShow(k));
        A3 = missile_pos(t_det);
        B3 = targetC;
        if k == 1
            plot3([A3(1) B3(1)], [A3(2) B3(2)], [A3(3) B3(3)], '--', ...
                  'Color', losColor, 'LineWidth', 1.5, ...
                  'DisplayName', '若干时刻的 LOS');
        else
            h = plot3([A3(1) B3(1)], [A3(2) B3(2)], [A3(3) B3(3)], '--', ...
                      'Color', losColor, 'LineWidth', 1.5);
            h.Annotation.LegendInformation.IconDisplayStyle = 'off';
        end
    end
end

% 6) 轴与视角
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title({'\bf FY1→M1 可行起爆点（最新 (x,y) 约束）'; ...
       'A: x\in[15875,20000], B: y\ge0, C: 0.01x+y\le200, D: x/15875+y/200\ge1'}, ...
       'FontWeight','bold');
view(45, 22); axis tight; grid on; box on;
set(gca, 'GridLineStyle','--', 'GridAlpha',0.4);

lgd = legend('show'); lgd.Location = 'northeast'; lgd.Box = 'on';
drawnow;


