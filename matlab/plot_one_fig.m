function plot_one_fig(M_name, FY_name, aF, aM, P_M0, P_FY0, P_decoy, targetC, v_missile, z_fun)
    % 构造导弹速度向量 & 轨迹
    Vm    = v_missile * (P_decoy - P_M0) / (norm(P_decoy - P_M0) + 1e-12);
    t_vis = linspace(0, 70, 300);
    Mline = P_M0 + t_vis(:) .* Vm;

    % x 轴范围
    xmax = max([aF, aM, 0]);
    if xmax < 1e-6, xmax = 1; end
    xx = linspace(0, xmax, 900);

    % 上下界（投影在 z=0），解析式，无插值
    y_up  = 200*(1 - xx./aF);   % F: y <= 200(1 - x/aF)
    y_low = 200*(1 - xx./aM);   % M: y >= 200(1 - x/aM)
    y_up  = max(y_up,  0);
    y_low = max(y_low, 0);

    % 有效区：y_low <= y_up
    mask = (y_up >= y_low);
    xx_eff   = xx(mask);
    y_up_eff = y_up(mask);
    y_lo_eff = y_low(mask);

    % 随机散点（z 由导弹 z(x) 给出）——直接用解析式计算上下界
    N_pts = 1200;
    x_samp = []; y_samp = []; z_samp = [];

    if ~isempty(xx_eff)
        x_min_eff = xx_eff(1);
        x_max_eff = xx_eff(end);

        if x_max_eff > x_min_eff
            % 在有效横向区间均匀取样
            x_samp = x_min_eff + (x_max_eff - x_min_eff) * rand(N_pts,1);

            % 直接用解析式算各自的 y 上下界
            y_hi_s = max(0, 200*(1 - x_samp./aF));
            y_lo_s = max(0, 200*(1 - x_samp./aM));

            span   = max(y_hi_s - y_lo_s, 0);
            y_samp = y_lo_s + span .* rand(N_pts,1);

            % z 同样用解析式 z_fun(P_M0, x)
            z_samp = arrayfun(@(x) z_fun(P_M0, x), x_samp);
        else
            % 仅一个 x 点的退化情况：给极少量散点
            x0 = x_min_eff;
            y_hi = max(0, 200*(1 - x0/aF));
            y_lo = max(0, 200*(1 - x0/aM));
            if y_hi >= y_lo
                k = 50;  % 少量点避免视觉误导
                x_samp = repmat(x0, k, 1);
                y_samp = y_lo + (y_hi - y_lo) * rand(k,1);
                z_samp = arrayfun(@(x) z_fun(P_M0, x), x_samp);
            end
        end
    end

    % === 绘图 ===
    figure('Position',[80,80,1120,760], 'Color','w', ...
           'Name',[FY_name '→' M_name ' 可行起爆点'], 'NumberTitle','off');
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

        % 数值替换的标签
        lbl_up  = sprintf('上界：x/%.2f + y/200 = 1', aF);
        lbl_low = sprintf('下界：x/%.2f + y/200 = 1', aM);
        plot3(xx, y_up,  zeros(size(xx)), 'g-', 'LineWidth', 1.6, 'DisplayName', lbl_up);
        plot3(xx, y_low, zeros(size(xx)), 'm-', 'LineWidth', 1.6, 'DisplayName', lbl_low);
    else
        text(0.5,0.92,'该参数下可行带为空（y_{low} > y_{up}）', ...
            'Units','normalized','Color',[0.85 0.2 0.2], ...
            'HorizontalAlignment','center','FontWeight','bold');
    end

    % 散点（重命名为“可行起爆点”）
    if ~isempty(x_samp)
        scatter3(x_samp, y_samp, z_samp, 10, z_samp, 'filled', ...
                 'MarkerFaceAlpha', 0.85, 'MarkerEdgeColor','none', ...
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

    % 坐标与标题
    xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
    title([FY_name ' \rightarrow ' M_name ' 可行起爆点'], 'FontWeight','bold');

    view(45,22); axis tight; grid on; box on;
    set(gca,'GridLineStyle','--','GridAlpha',0.4);
    lgd = legend('show'); lgd.Location = 'northeast'; lgd.Box = 'on'; lgd.FontSize = 9;
end
