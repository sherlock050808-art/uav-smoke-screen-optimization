%% A5question.m
% 15 组 “FY? → M?” 可行起爆点 可视化（按给定 a_F, a_M 数据）
% - 动态判定上/下界（谁的 a 大谁是上界）
% - z(x) 与导弹直线轨迹一致（正斜率）
% - 标题：FY? → M? 可行起爆点
% - 图例公式自动替换数值
clear; clc; close all;

%% ===== 场景固定量 =====
P_decoy   = [0, 0, 0];            % 假目标
targetC   = [0, 200, 5];          % 真目标代表点（标注用）
v_missile = 300.0;

% 导弹初始位置
P_M = struct( ...
    'M1',[20000,   0, 2000], ...
    'M2',[19000, 600, 2100], ...
    'M3',[18000,-600, 1900] ...
);

% 无人机位置（仅用于标注）
P_FY = struct( ...
    'FY1',[17800,    0, 1800], ...
    'FY2',[12000, 1400, 1400], ...
    'FY3',[ 6000,-3000,  700], ...
    'FY4',[11000, 2000, 1800], ...
    'FY5',[13000,-2000, 1300] ...
);

%% ===== a_F / a_M 数据表（m?/f?） =====
% 说明：FYk ↔ fk，Mk ↔ mk
A = struct();

% m1
A.m1.f1 = struct('aF',18554.90,'aM',15875.00);
A.m1.f2 = struct('aF',14745.10,'aM', 5000.00);
A.m1.f3 = struct('aF',10803.92,'aM',-6250.00);
A.m1.f4 = struct('aF',14088.24,'aM', 3125.00);
A.m1.f5 = struct('aF',15401.96,'aM', 6875.00);

% m2
A.m2.f1 = struct('aF',11898.04,'aM',32850.00);
A.m2.f2 = struct('aF', 8088.24,'aM',21975.00);
A.m2.f3 = struct('aF', 4147.06,'aM',10725.00);
A.m2.f4 = struct('aF', 7431.37,'aM',20100.00);
A.m2.f5 = struct('aF', 8745.10,'aM',23850.00);

% m3
A.m3.f1 = struct('aF',12344.12,'aM',31712.50);
A.m3.f2 = struct('aF', 8534.31,'aM',20837.50);
A.m3.f3 = struct('aF', 4593.14,'aM', 9587.50);
A.m3.f4 = struct('aF', 7877.45,'aM',18962.50);
A.m3.f5 = struct('aF', 9191.18,'aM',22712.50);

%% ===== 主循环：3 (导弹) × 5 (FY) = 15 张图 =====
missiles = {'M1','M2','M3'};
fys      = {'FY1','FY2','FY3','FY4','FY5'};
fs_keys  = {'f1','f2','f3','f4','f5'};

for im = 1:numel(missiles)
    Mname = missiles{im};
    P_M0  = P_M.(Mname);                 % 该导弹起点
    for jf = 1:numel(fys)
        FYname = fys{jf};
        P_FY0  = P_FY.(FYname);          % 该 UAV 位置
        fkey   = fs_keys{jf};            % 对应 f1..f5

        % 取 aF,aM
        aF = A.(['m' Mname(2)]).(fkey).aF;
        aM = A.(['m' Mname(2)]).(fkey).aM;

        % 画一张
        plot_one_fig(Mname, FYname, aF, aM, P_M0, P_FY0, P_decoy, targetC, v_missile, @z_from_x);
    end
end

disp('✅ 全部 15 张图已生成。');

%% ======= 工具函数们 ===========================================
function z = z_from_x(P_M0, x)
% 沿导弹直线轨迹从 (x0, z0) 线性到 (0,0) 的正斜率： z(x) = (z0/x0) * x
    x0 = P_M0(1);
    z0 = P_M0(3);
    if abs(x0) < 1e-9
        z = 0*x;
    else
        z = (z0/x0) .* x;
    end
end

function plot_one_fig(M_name, FY_name, aF, aM, P_M0, P_FY0, P_decoy, targetC, v_missile, z_fun)
% 一张 “FY? → M? 可行起爆点” 图
    set(0,'DefaultFigureColor','w');

    % 导弹速度向量与示意轨迹
    Vm    = v_missile * (P_decoy - P_M0) / (norm(P_decoy - P_M0) + 1e-12);
    t_vis = linspace(0, 70, 300);
    Mline = P_M0 + t_vis(:) .* Vm;

    % x 轴范围（负 a 的情况用正的那条决定可视上限）
    xmax = max([aF, aM, 0]);
    if xmax < 1e-6, xmax = 1; end
    xx = linspace(0, xmax, 900);

    % 两条直线（投影在 z=0）
    yF = 200*(1 - xx./aF);
    yM = 200*(1 - xx./aM);
    yF = max(yF,0); yM = max(yM,0);

    % 谁的 a 大谁是上界
    if aF >= aM
        y_up  = yF;  y_low = yM;
        lbl_up  = sprintf('上界：x/%.2f + y/200 = 1', aF);
        lbl_low = sprintf('下界：x/%.2f + y/200 = 1', aM);
    else
        y_up  = yM;  y_low = yF;
        lbl_up  = sprintf('上界：x/%.2f + y/200 = 1', aM);
        lbl_low = sprintf('下界：x/%.2f + y/200 = 1', aF);
    end

    % 有效区
    mask     = (y_up >= y_low);
    xx_eff   = xx(mask);
    y_up_eff = y_up(mask);
    y_lo_eff = y_low(mask);

    % 在可行带内随机撒点（作为可行起爆点）
    N_pts  = 1800;
    x_samp = []; y_samp = []; z_samp = [];
    if ~isempty(xx_eff)
        xL = xx_eff(1); xR = xx_eff(end);
        if xR > xL
            x_samp = xL + (xR - xL) * rand(N_pts,1);
            y_hi_s = interp1(xx, y_up,  x_samp, 'linear','extrap');
            y_lo_s = interp1(xx, y_low, x_samp, 'linear','extrap');
            y_hi_s = max(y_hi_s, 0); y_lo_s = max(y_lo_s, 0);
            span   = max(y_hi_s - y_lo_s, 0);
            y_samp = y_lo_s + span .* rand(N_pts,1);
            z_samp = arrayfun(@(x) z_fun(P_M0, x), x_samp);
        else
            % 退化：只有单点，给少量示意点
            x0 = xL;
            y_hi = max(0, interp1(xx, y_up,  x0, 'linear','extrap'));
            y_lo = max(0, interp1(xx, y_low, x0, 'linear','extrap'));
            if y_hi >= y_lo
                k = 60;
                x_samp = repmat(x0, k, 1);
                y_samp = y_lo + (y_hi - y_lo) * rand(k,1);
                z_samp = arrayfun(@(x) z_fun(P_M0, x), x_samp);
            end
        end
    end

    % ===== 画图 =====
    figure('Position',[80,80,1120,760], 'Name',[FY_name '→' M_name ' 可行起爆点'], 'NumberTitle','off');
    set(gcf,'Renderer','opengl'); hold on; grid on; box on;

    % 导弹轨迹
    plot3(Mline(:,1), Mline(:,2), Mline(:,3), '-', ...
        'Color',[0 0.45 0.7], 'LineWidth', 3, 'DisplayName','导弹飞行轨迹');

    % 可行带（z=0 投影）
    if ~isempty(xx_eff)
        patch([xx_eff, fliplr(xx_eff)], [y_lo_eff, fliplr(y_up_eff)], ...
              zeros(1, numel(xx_eff)*2), ...
              [0.85 0.92 0.98], 'FaceAlpha', 0.60, 'EdgeColor','none', ...
              'DisplayName','x–y 可行带（z=0 投影）');

        plot3(xx, y_up,  zeros(size(xx)), 'g-', 'LineWidth',1.8, 'DisplayName', lbl_up);
        plot3(xx, y_low, zeros(size(xx)), 'm-', 'LineWidth',1.8, 'DisplayName', lbl_low);
    else
        warning('%s→%s：可行带为空（几何上两线无交叠）。', FY_name, M_name);
        text(0.5,0.92,'可行带为空', 'Units','normalized', ...
            'HorizontalAlignment','center','Color',[0.85 0.2 0.2], 'FontWeight','bold');
    end

    % 可行起爆点（散点）
    if ~isempty(x_samp)
        scatter3(x_samp, y_samp, z_samp, 10, z_samp, 'filled', ...
                 'MarkerFaceAlpha',0.85, 'MarkerEdgeColor','none', ...
                 'DisplayName','可行起爆点');
        cb = colorbar; cb.Label.String = '高度 Z (m)'; cb.Label.FontSize = 11;
    end

    % 关键点
    scatter3(P_FY0(1), P_FY0(2), P_FY0(3), 120, [0.2 0.6 0.2], '^', 'filled', 'DisplayName', FY_name);
    text(P_FY0(1), P_FY0(2), P_FY0(3)+120, FY_name, 'FontSize',10, ...
         'Color',[0.2 0.6 0.2], 'HorizontalAlignment','center');

    scatter3(P_decoy(1), P_decoy(2), P_decoy(3), 90, 'm', 'p', 'filled', 'DisplayName','假目标');
    text(P_decoy(1), P_decoy(2), P_decoy(3)+120, '假目标', 'FontSize',10, ...
         'Color','m', 'HorizontalAlignment','center');

    scatter3(targetC(1), targetC(2), targetC(3), 90, 'r', 'd', 'filled', 'DisplayName','真目标');
    text(targetC(1), targetC(2), targetC(3)+120, '真目标', 'FontSize',10, ...
         'Color','r', 'HorizontalAlignment','center');

    % 轴与标题
    xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
    title([FY_name ' \rightarrow ' M_name ' 可行起爆点'], 'FontWeight','bold');

    view(45,22); axis tight; grid on; box on;
    set(gca,'GridLineStyle','--','GridAlpha',0.4);
    lgd = legend('show'); lgd.Location = 'northeast'; lgd.Box = 'on'; lgd.FontSize = 9;
end
