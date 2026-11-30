function [vx,vy] = siftFlow(im1_path, im2_path)
    addpath(genpath('./SIFTflow'));
    % 读取图像
    im1 = rgb2gray(imread(im1_path));
    im2 =  rgb2gray(imread(im2_path));

    % 调整图像大小
    [rh, rw] = size(im1);
    scale_factor = sqrt(598400 / (rh * rw));  % 计算缩放比例
    im1 = imresize(im1, scale_factor, 'bicubic');  % 缩放第一张图像
    [rh, rw] = size(im1);  % 获取缩放后的尺寸
    im2 = imresize(im2, [rh, rw], 'bicubic');  % 缩放第二张图像到相同尺寸
    %UNTITLED3 Summary of this function goes here
    %   Detailed explanation goes here
    im1=imresize(imfilter(im1,fspecial('gaussian',7,1.),'same','replicate'),0.5,'bicubic');
    im2=imresize(imfilter(im2,fspecial('gaussian',7,1.),'same','replicate'),0.5,'bicubic');
    
    im1=im2double(im1);
    im2=im2double(im2);
    
    cellsize=3;
    gridspacing=1;

    sift1 = mexDenseSIFT(im1,cellsize,gridspacing);
    sift2 = mexDenseSIFT(im2,cellsize,gridspacing);

    SIFTflowpara.alpha=2*255;
    SIFTflowpara.d=40*255;
    SIFTflowpara.gamma=0.005*255;
    SIFTflowpara.nlevels=4;
    SIFTflowpara.wsize=2;
    SIFTflowpara.topwsize=10;
    SIFTflowpara.nTopIterations = 60;
    SIFTflowpara.nIterations= 30;
    
    [vx,vy,~]=SIFTflowc2f(sift1,sift2,SIFTflowpara);
end
    
    