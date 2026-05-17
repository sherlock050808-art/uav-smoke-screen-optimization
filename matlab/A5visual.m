%% UAV × Missiles 3D Overview (Styled: Match A5question.m)
% 复刻 A5question.m 的可视化风格：白底、OpenGL、虚线网格、直接标注、不用图例
clear; clc; close all;

% ---- 全局样式 ----
set(0,'DefaultFigureColor','w');
set(0,'DefaultAxesFontName','Microsoft YaHei');
set(0,'DefaultTextFontName','Microsoft YaHei');

%% ---- 常量与场景 ----
g = 9.8;
SMOKE_R = 10;          % 烟幕球半径
H_tgt   = 10;          % 真目标高度
R_tgt   = 7;           % 真目标半径

P_decoy = [0 0 0];            % 假目标
P_tgt_c = [0 200 5];          % 真目标圆柱下底圆心（略高于地面）

% 导弹（以 300 m/s 直指假目标）
M(1).name = 'M1'; M(1).P0 = [20000 0 2000];   M(1).v = 300;
M(2).name = 'M2'; M(2).P0 = [19000 600 2100]; M(2).v = 300;
M(3).name = 'M3'; M(3).P0 = [18000 -600 1900]; M(3).v = 300;

% 无人机初始位置信息
U(1).name = 'FY1'; U(1).P0 = [17800 0 1800];
U(2).name = 'FY2'; U(2).P0 = [12000 1400 1400];
U(3).name = 'FY3'; U(3).P0 = [6000 -3000 700];
U(4).name = 'FY4'; U(4).P0 = [11000 2000 1800];
U(5).name = 'FY5'; U(5).P0 = [13000 -2000 1300];

% 飞行/投放数据：航向(°)、速度、[t_release, 引信时间]
U(1).hdg = 177.059; U(1).v = 78.603;  U(1).bombs = [0.000 2.554];
U(2).hdg = 221.991; U(2).v = 140.000; U(2).bombs = [6.038 8.296; 7.038 7.849];
U(3).hdg = 151.886; U(3).v = 140.000; U(3).bombs = [36.736 11.762];
U(4).hdg = 233.569; U(4).v = 140.000; U(4).bombs = [4.142 13.045];
U(5).hdg = 104.128; U(5).v = 140.000; U(5).bombs = [11.965 2.994];

% 已知首弹起爆点（与仿真结果一致）
knownPdet = struct( ...
    'FY1', [17599.534  10.298 1768.045], ...
    'FY2', [10508.511  57.464 1062.774], ...
    'FY3', [   11.422 199.533   22.133], ...
    'FY4', [ 9571.134  64.126  966.208], ...
    'FY5', [12488.830  30.876 1256.082] );

%% ---- 轨迹与点位预计算 ----
% 颜色：导弹统一 MATLAB 蓝（与 A5question.m 一致），UAV 各异
uavC = [ ...
    0.2 0.6 0.2; ...  % FY1 绿
    0.8 0.3 0.3; ...  % FY2 红
    0.3 0.3 0.7; ...  % FY3 蓝
    0.7 0.5 0.1; ...  % FY4 橙棕
    0.5 0.1 0.5 ];    % FY5 紫
misC = repmat([0.0 0.45 0.7],3,1);

% 导弹：直线飞向假目标
for k = 1:3
    d = P_decoy - M(k).P0;
    L = norm(d);
    M(k).u = d / max(L,1e-12);
    M(k).T = L / M(k).v;
    tt = linspace(0, M(k).T, 180)';
    M(k).traj = M(k).P0 + M(k).v * tt .* M(k).u;
end

% 无人机路径与投放/起爆点
for i = 1:numel(U)
    ui = U(i);
    udir = [cosd(ui.hdg), sind(ui.hdg), 0];
    U(i).udir = udir;

    if isempty(ui.bombs)
        t_rel = 0; t_f = 0;
    else
        t_rel = ui.bombs(:,1);
        t_f   = ui.bombs(:,2);
    end
    t_end = max(t_rel) + 5;
    tt = linspace(0, t_end, 160)';                % 稍密一点更顺滑

    % UAV 轨迹
    U(i).traj = ui.P0 + ui.v * tt .* udir;

    % 释放点
    Prel = ui.P0 + ui.v * t_rel .* udir;

    % 起爆点：释放后平飞 + 重力下落
    gravity_drop = -0.5 * g * (t_f.^2);
    Pdet = Prel + ui.v * t_f .* udir + [zeros(length(t_f),2), gravity_drop(:)];

    % 覆盖已知的首弹起爆点（与仿真一致）
    if isfield(knownPdet, ui.name) && ~isempty(Pdet)
        Pdet(1,:) = knownPdet.(ui.name);
    end

    U(i).Prel = Prel;
    U(i).Pdet = Pdet;
end

%% ---- 图形：严格复刻 A5question.m 的风格（无图例，直接标注） ----
fig = figure('Color','w','Position',[80 80 1200 800], ...
             'Renderer','opengl','Name','UAV-烟幕对空地导弹防护（3D 总览）','NumberTitle','off');
ax = axes('Parent',fig); hold(ax,'on'); box(ax,'on'); grid(ax,'on');
ax.GridAlpha = 0.4; ax.GridLineStyle = '--'; ax.LineWidth = 1.1;
xlabel(ax,'X (m)','FontSize',11,'FontWeight','bold');
ylabel(ax,'Y (m)','FontSize',11,'FontWeight','bold');
zlabel(ax,'Z (m)','FontSize',11,'FontWeight','bold');
title(ax,'UAV-烟幕对空地导弹防护（3D 总览）','FontWeight','bold','FontSize',14);

% —— 放大 3D 轴面占比（压缩外边距），无图例 —— 
set(ax,'Position',[0.06 0.08 0.90 0.86]);

%% 1) 真目标（圆柱）
[nc,~] = deal(80, 2);
[xx, yy, zz] = cylinder(R_tgt, nc);
zz = zz * H_tgt;
xx = xx + P_tgt_c(1);
yy = yy + P_tgt_c(2);
zz = zz + P_tgt_c(3);
surf(ax, xx, yy, zz, 'FaceColor',[1 0 0], 'EdgeColor','none', 'FaceAlpha',0.18, 'HandleVisibility','off');
% 上下盖
th = linspace(0, 2*pi, 120);
fill3(ax, R_tgt*cos(th)+P_tgt_c(1), R_tgt*sin(th)+P_tgt_c(2), 0*th+P_tgt_c(3), ...
      [1 0 0],'EdgeColor','none','FaceAlpha',0.18,'HandleVisibility','off');
fill3(ax, R_tgt*cos(th)+P_tgt_c(1), R_tgt*sin(th)+P_tgt_c(2), 0*th+P_tgt_c(3)+H_tgt, ...
      [1 0 0],'EdgeColor','none','FaceAlpha',0.18,'HandleVisibility','off');
text(ax, P_tgt_c(1), P_tgt_c(2)+25, P_tgt_c(3)+H_tgt+5, '真目标', ...
    'Color','r','FontSize',11,'HorizontalAlignment','center','FontWeight','bold');

%% 2) 假目标
scatter3(ax, P_decoy(1), P_decoy(2), P_decoy(3), 90, 'm', 'p', 'filled', 'LineWidth',1.8);
text(ax, P_decoy(1), P_decoy(2), P_decoy(3)+100, '假目标', ...
     'Color','m','FontSize',11,'HorizontalAlignment','center','FontWeight','bold');

%% 3) 导弹轨迹（统一 MATLAB 蓝）
for k = 1:3
    pk = M(k).traj;
    plot3(ax, pk(:,1), pk(:,2), pk(:,3), '-', 'LineWidth', 2.6, 'Color', misC(k,:), 'HandleVisibility','off');
    % 起点标注
    text(ax, pk(1,1), pk(1,2), pk(1,3)+100, M(k).name, ...
        'Color',misC(k,:), 'FontSize',11, 'HorizontalAlignment','center', 'FontWeight','bold');
end
% “导弹轨迹”说明（角落小标签）
text(ax, -500, -500, 80, '导弹轨迹', 'Color',[0 0.45 0.7], 'FontSize',10, ...
    'HorizontalAlignment','center', 'BackgroundColor',[1 1 1 0.6], 'EdgeColor','k');

%% 4) 无人机轨迹、投放与起爆（球体示意）
for i = 1:numel(U)
    c  = uavC(i,:);
    tr = U(i).traj;

    % UAV 路径
    plot3(ax, tr(:,1), tr(:,2), tr(:,3), '-', 'LineWidth',2.2, 'Color',c, 'HandleVisibility','off');

    % 起始点（▲）
    scatter3(ax, U(i).P0(1), U(i).P0(2), U(i).P0(3), 60, c, '^', ...
             'filled','MarkerEdgeColor','k','LineWidth',1.2,'HandleVisibility','off');
    text(ax, U(i).P0(1), U(i).P0(2), U(i).P0(3)+100, U(i).name, ...
        'Color',c,'FontSize',11,'HorizontalAlignment','center','FontWeight','bold');

    % 释放点（▼）
    if ~isempty(U(i).Prel)
        scatter3(ax, U(i).Prel(:,1), U(i).Prel(:,2), U(i).Prel(:,3), 50, 'v', ...
            'filled', 'MarkerFaceColor',c, 'MarkerEdgeColor','k', 'LineWidth',1.2, 'HandleVisibility','off');
        % 仅首个释放点标注“投放”
        text(ax, U(i).Prel(1,1), U(i).Prel(1,2), U(i).Prel(1,3)+80, '投放', ...
            'Color',c,'FontSize',9,'HorizontalAlignment','center');
    end

    % 起爆点（★）+ 烟幕球
    if ~isempty(U(i).Pdet)
        scatter3(ax, U(i).Pdet(:,1), U(i).Pdet(:,2), U(i).Pdet(:,3), 75, '*', ...
                 'MarkerEdgeColor',c, 'LineWidth',1.5, 'MarkerFaceColor','none', 'HandleVisibility','off');
        for j = 1:size(U(i).Pdet,1)
            [sx,sy,sz] = sphere(28);
            surf(ax, SMOKE_R*sx + U(i).Pdet(j,1), ...
                     SMOKE_R*sy + U(i).Pdet(j,2), ...
                     SMOKE_R*sz + U(i).Pdet(j,3), ...
                'FaceAlpha',0.15, 'EdgeColor','none', 'FaceColor',c, 'HandleVisibility','off');
        end
        % 仅首个起爆点标注“起爆”
        text(ax, U(i).Pdet(1,1), U(i).Pdet(1,2), U(i).Pdet(1,3)+80, '起爆', ...
            'Color',c,'FontSize',9,'HorizontalAlignment','center');
    end
end

% “UAV路径”说明（角落小标签）
text(ax, 15000, -3500, 2200, 'UAV路径', 'FontSize',11, 'Color',[0.2 0.2 0.8], ...
     'FontWeight','bold', 'HorizontalAlignment','center', 'BackgroundColor',[1 1 1 0.6]);

%% ---- 视角与比例 ----
% 轴范围（按所有轨迹/起爆点自动取）
allX = []; allY = []; allZ = [];
for k = 1:3
    allX = [allX; M(k).traj(:,1)]; allY = [allY; M(k).traj(:,2)]; allZ = [allZ; M(k).traj(:,3)];
end
for i = 1:5
    allX = [allX; U(i).traj(:,1)]; allY = [allY; U(i).traj(:,2)]; allZ = [allZ; U(i).traj(:,3)];
    if ~isempty(U(i).Pdet)
        allX = [allX; U(i).Pdet(:,1)]; allY = [allY; U(i).Pdet(:,2)]; allZ = [allZ; U(i).Pdet(:,3)];
    end
end
pad = 400;
xlim(ax, [min(allX)-pad, max(allX)+pad]);
ylim(ax, [min(allY)-pad, max(allY)+pad]);
zlim(ax, [0, max(allZ)+200]);

% 视觉风格与 A5question.m 一致
view(ax, 45, 22);
daspect(ax, [1 1 0.30]);   % 压缩 Z 提升景深
axis(ax,'tight');
axis(ax,'vis3d');

drawnow;
disp('✅ 3D 总览图已生成（风格与 A5question.m 一致，无图例）。');
