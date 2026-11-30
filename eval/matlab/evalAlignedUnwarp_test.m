function [relres_T,T,t_T, relres_T_w,T_w,t_T_w] = evalAlignedUnwarp_test(y, vx, vy)
    g = imgradient(y);
    g = g / max(g(:));
    % align
    [T, ~] = alignLD(g, vx, vy);
    [T_w, ~] = alignLD_w(g, vx, vy);

    [xx, yy] = meshgrid(1 : size(vx, 2), 1 : size(vy, 1));

    vx_T = T(1, 1) .* (xx + vx) + T(3, 1) - xx;
    vy_T = T(2, 2) .* (yy + vy) + T(3, 2) - yy;

    vx_T_w = T_w(1, 1) .* (xx + vx) + T_w(3, 1) - xx;
    vy_T_w = T_w(2, 2) .* (yy + vy) + T_w(3, 2) - yy;

    g = imresize(g, size(vx));

    % 根据 T 计算 relres
    vx_T = g .* vx_T;
    vy_T = g .* vy_T;
    t_T  = sqrt(vx_T.^2 + vy_T.^2);
    relres_T  = mean(t_T (:));

    % 根据 T_w 计算 relres
    vx_T_w = g .* vx_T_w;
    vy_T_w = g .* vy_T_w;
    t_T_w = sqrt(vx_T_w.^2 + vy_T_w.^2);
    relres_T_w = mean(t_T_w(:));
end