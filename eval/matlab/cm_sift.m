%function [vx, vy,ximg,rimg] = evalFlow(gtimg, dewarpimg)
%    % Add SIFTflow path
%    % https://people.csail.mit.edu/celiu/SIFTflow/
%    % Change the path to your SIFTflow folder
%    addpath(genpath('./SIFTflow'));
%
%    % Step 1: 读取 Ground Truth 图像和对齐图像
%    fprintf('Reading images...\n');
%    rimg = rgb2gray(imread(gtimg));  % Ground Truth 图像
%    ximg = rgb2gray(imread(dewarpimg)); % 对齐后的图像
%
%    % 打印原始图像大小
%    fprintf('Original Ground Truth image size: [%d, %d]\n', size(rimg, 1), size(rimg, 2));
%    fprintf('Original Dewarped image size: [%d, %d]\n', size(ximg, 1), size(ximg, 2));
%
%    % Step 2: 调整 Ground Truth 图像大小
%    fprintf('Resizing Ground Truth image...\n');
%    [rh, rw, ~] = size(rimg);
%    scale = sqrt(598400 / (rh * rw));
%    rimg = imresize(rimg, scale, 'bicubic'); % 按目标像素数缩放
%    [rh, rw, ~] = size(rimg); % 获取缩放后的大小
%    fprintf('Resized Ground Truth image size: [%d, %d]\n', rh, rw);
%
%    % Step 3: 调整 Dewarped 图像大小以匹配 Ground Truth 图像
%    fprintf('Resizing Dewarped image to match Ground Truth size...\n');
%    ximg = imresize(ximg, [rh rw], 'bicubic'); % 将 Dewarped 图像调整为和 Ground Truth 相同大小
%    fprintf('Resized Dewarped image size: [%d, %d]\n', size(ximg, 1), size(ximg, 2));
%
%    % Step 4: 计算 SIFT Flow
%    fprintf('Computing SIFT Flow...\n');
%    [vx, vy] = siftFlow(rimg, ximg); % 计算光流
%
%    % 打印光流大小
%    fprintf('SIFT Flow vx size: [%d, %d]\n', size(vx, 1), size(vx, 2));
%    fprintf('SIFT Flow vy size: [%d, %d]\n', size(vy, 1), size(vy, 2));
%
%    % Step 5: 返回 vx 和 vy
%    fprintf('SIFT Flow computation complete.\n');
%end

function [vx, vy,ximg,rimg] = evalFlow(gtimg, dewarpimg)
    addpath(genpath('./SIFTflow'));

    rimg = rgb2gray(imread(gtimg));  % Ground Truth 图像
    [rh, rw, ~] = size(rimg);
    rimg = imresize(rimg, sqrt(598400 / (rh * rw)), 'bicubic'); % 按目标像素数缩放
    [rh, rw, ~] = size(rimg); % 获取缩放后的大小

    ximg = rgb2gray(imread(dewarpimg)); % 对齐后的图像
    ximg = imresize(ximg, [rh rw], 'bicubic'); % 将 Dewarped 图像调整为和 Ground Truth 相同大小
    [vx, vy] = siftFlow(rimg,ximg); % 计算光流
end

