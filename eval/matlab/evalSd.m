function [sd,sd_row,sd_col] = evalSd(y, vx, vy)
    [gx, gy] = imgradientxy(y,'sobel');
%    % Resize gradients to match the size of vx and vy
    gx = imresize(gx, size(vx)); % Resize gx for column computations
    gy = imresize(gy, size(vx)); % Resize gy for row
    eplison=1e-8;

    gx = abs(gx); % Take absolute value, used for column computations
    gx = gx / max(gx(:)); % Normalize to [0, 1]
    gy = abs(gy); % Take absolute value, used for row computations
    gy = gy / max(gy(:)); % Normalize to [0, 1]

    % Row-wise computations using gy
    row_weighted_mean = sum(vy .*gy , 2) ./ (sum(gy, 2)+eplison);  % Weighted mean (row-wise)
    row_weighted_mean = repmat(row_weighted_mean, 1, size(vy, 2));
    row_weighted_std = gy .* abs(vy - row_weighted_mean);

    % Column-wise computations using gx
    col_weighted_mean = sum(vx .* gx, 1) ./(sum(gx, 1)+eplison);  % Weighted mean (column-wise)
    col_weighted_mean = repmat(col_weighted_mean, size(vx, 1), 1);
    col_weighted_std = gx .*abs(vx - col_weighted_mean);

    sd = sqrt(row_weighted_std.^2 + col_weighted_std.^2);
    sd = mean(sd(:));
    sd_row = mean(row_weighted_std(:));
    sd_col = mean(col_weighted_std(:));

end


