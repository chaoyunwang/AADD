function [row_weighted_std,col_weighted_std,gxy_copy,gx_copy,gy_copy] = evalLinestraightness(y, vx, vy)
    % Load and preprocess the image
%    y = rgb2gray(imread(y));  % Convert the ground truth image to grayscale
%
%    y = imresize(y, size(vx)); % Resize gx for column computations

    gxy=imgradient(y);
    gxy=gxy/max(gxy(:));
    gxy_copy=gxy;

%    gx=gxy;
%    gy=gxy;

    [gx, gy] = imgradientxy(y,'sobel');
%    %    % Normalize gradients to [0, 1]
%
%%    % Resize gradients to match the size of vx and vy
    gx = imresize(gx, size(vx)); % Resize gx for column computations
    gy = imresize(gy, size(vx)); % Resize gy for row
    eplison=1e-8;
%    %edge set 0
%    gx(:, [1, end]) = 0; % gx 左右边缘两列设置为 0
%    gy([1, end], :) = 0; % gy 上下边缘两行设置为 0
%
%
%    %resize,normalize
    gx = abs(gx); % Take absolute value, used for column computations
    gx = gx / max(gx(:)); % Normalize to [0, 1]
    gy = abs(gy); % Take absolute value, used for row computations
    gy = gy / max(gy(:)); % Normalize to [0, 1]
    gx_copy=gx;
    gy_copy=gy;

    % Row-wise computations using gy
    row_weighted_mean = sum(vy .*gy , 2) ./ (sum(gy, 2)+eplison);  % Weighted mean (row-wise)
    row_weighted_mean = repmat(row_weighted_mean, 1, size(vy, 2));
    row_weighted_std = gy .* abs(vy - row_weighted_mean);

    % Column-wise computations using gx
    col_weighted_mean = sum(vx .* gx, 1) ./(sum(gx, 1)+eplison);  % Weighted mean (column-wise)
    col_weighted_mean = repmat(col_weighted_mean, size(vx, 1), 1);
    col_weighted_std = gx .*abs(vx - col_weighted_mean);

%    sd = sqrt(row_weighted_std.^2 + col_weighted_std.^2);
%    sd = mean(sd(:));


%    row_weighted_mean = sum(vx .*gy , 2) ./ (sum(gy, 2)+eplison);  % Weighted mean (row-wise)
%    row_weighted_mean = repmat(row_weighted_mean, 1, size(vx, 2));
%    row_weighted_std = gy .* abs(vx - row_weighted_mean);
%
%    % Column-wise computations using gx
%    col_weighted_mean = sum(vy .* gx, 1) ./(sum(gx, 1)+eplison);  % Weighted mean (column-wise)
%    col_weighted_mean = repmat(col_weighted_mean, size(vy, 1), 1);
%    col_weighted_std = gx .*abs(vy - col_weighted_mean);
end