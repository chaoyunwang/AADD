function [mean_ms, mean_ld, mean_ad,mean_sd] = evalScriptDocReal(gtdir, imdir, verbose)
% add LD path
% https://people.csail.mit.edu/celiu/SIFTflow/
% change the path to your SIFTflow folder
addpath(genpath('./SIFTflow'));

res = cell(50, 1);

for k = 1 : 50
    if ~isfile(sprintf('%s/%d.png', gtdir, k))
        fprintf('%s - Not file (ref/input)\n', sprintf('%s/%d.png', gtdir, k))
        t = zeros(4, 6);
        t(1, :) = [k, 1, -1, -1, -1,-1];
        t(2, :) = [k, 2, -1, -1, -1,-1];
        t(3, :) = [k, 2, -1, -1, -1,-1];
        t(4, :) = [k, 2, -1, -1, -1,-1];
        res{k} = t;
        continue
    end
    rimg = rgb2gray(imread(sprintf('%s/%d.png', gtdir, k)));
    t = zeros(4, 6);
    for m = 1 : 4
        if isfile(sprintf('%s/%d_%d.png', imdir, k, m))
            if verbose
                fprintf('Running %d_%d ... ', k,m)
            end
%            [rh,rw,~]=size(rimg);
%            rimg=imresize(rimg,sqrt(598400/(rh*rw)),'bicubic');
%            [rh,rw,~]=size(rimg);
%
%            ximg = rgb2gray(imread(sprintf('%s/%d_%d.png', imdir, k, m)));
%            ximg=imresize(ximg,[rh rw],'bicubic');

            ximg = rgb2gray(imread(sprintf('%s/%d_%d.png', imdir, k, m)));
            [rh,rw,~]=size(rimg);
            rimg=imresize(rimg,sqrt(598400/(rh*rw)),'bicubic');
            [rh,rw,~]=size(rimg);
            ximg=imresize(ximg,[rh rw],'bicubic');

            [vx, vy] = siftFlow(rimg, ximg);
            ad = evalAlignedUnwarp(rimg, vx, vy);

            sd= evalSd(rimg, vx, vy);

            [ms, ld] = evalUnwarp(ximg,rimg, vx, vy);

            t(m, :) = [k, m, ad, ms, ld, sd];
        else
            t(m, :) = [k, m, -1, -1, -1,-1];
            fprintf('%s - Not file\n', sprintf('%s/%d_%d.png', imdir, k, m))
        end

    end
    res{k} = t;



end
res = cell2mat(res);
valres = res(res(:, 3) > 0, :);
avg = mean(valres, 1);

mean_ms = avg(4);
mean_ld = avg(5);
mean_ad = avg(3);
mean_sd = avg(6);

res = cat(1, res, avg);

save(sprintf('%s/individual_res.txt', imdir), 'res', '-ascii');
end