%% ===== 工具函数：点到线段（XZ 平面）最短距离 =====
function [d, Q] = pointSegDistXZ(C, A, B)
% C, A, B 均为 1x2 向量 (x,z)
    AB = B - A;
    AC = C - A;
    ab2 = AB(1)^2 + AB(2)^2;
    if ab2 < 1e-12
        Q = A;
        d = norm(C - A);
    else
        t = (AC(1)*AB(1) + AC(2)*AB(2)) / ab2;
        t = max(0, min(1, t));
        Q = A + t * AB;
        d = norm(C - Q);
    end
end