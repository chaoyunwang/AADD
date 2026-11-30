function [res] = evalScriptUVDoc(gtdir, imdir, verbose)
% add LD path
% https://people.csail.mit.edu/celiu/SIFTflow/
% change the path to your SIFTflow folder
addpath(genpath('./SIFTflow'));

res = cell(100, 1);

for k = 0 : 99
    rimg = rgb2gray(imread(sprintf('%s', gtdir)));
    t = zeros(8);
    if isfile(sprintf('%s/noise_%d.png', imdir, k))
        if verbose
            fprintf('Running %d \n', k)
        end
        ximg = rgb2gray(imread(sprintf('%s/noise_%d.png', imdir, k)));
        [rh,rw,~]=size(rimg);
        rimg=imresize(rimg,sqrt(598400/(rh*rw)),'bicubic');
        [rh,rw,~]=size(rimg);
        ximg=imresize(ximg,[rh rw],'bicubic');
        
        [vx, vy] = siftFlow(rimg, ximg);

%        flow_file=sprintf('E:/code_dewarp/UVDoc-main/Figure_aad_robust/flow/noise_%d.mat', k);
%        data = load(flow_file);
%        flow1_down = data.flow1_down;
%        vx = flow1_down(:, :, 1);  % x 方向的光流
%        vy = flow1_down(:, :, 2);  % y 方向的光流
%        vx = double(vx);  % 将 vx 转换为 double 类型
%        vy = double(vy);  % 将 vy 转换为 double 类型


        [ad,adw] = evalAlignedUnwarp(rimg, vx, vy);

        [sd,sd_row,sd_col]= evalSd(rimg, vx, vy);

        [ms,ld] = evalUnwarp(ximg, rimg, vx, vy);

        t = [k, ms,ld,ad,adw,sd,sd_row,sd_col];
    else
        t = [k, -1, -1, -1,-1,-1,-1,-1];
        fprintf('%s - Not file\n', sprintf('%s/noise_%d.png', imdir, k))
    end

    res{k + 1} = t;
end
res = cell2mat(res);

save(sprintf('%s/individual_res.txt', imdir), 'res', '-ascii');
end