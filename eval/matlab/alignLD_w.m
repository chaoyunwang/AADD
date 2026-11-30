function [T, relres] = alignLD_w(g, vx, vy)
    % Function to align LD with weights included in optimization
    % g is directly used as weights (not thresholded)
    g = imresize(g, size(vx)); % Resize g to match vx and vy dimensions
    [xx1, yy1] = meshgrid(1 : size(g, 2), 1 : size(g, 1));
    xx2 = xx1 + vx;
    yy2 = yy1 + vy;

    % Flatten coordinates
    xx1 = xx1(:);
    yy1 = yy1(:);
    xx2 = xx2(:);
    yy2 = yy2(:);
    g = g(:); % Use g directly as weights

    % Filter out zero-weight points
    validIdx = g > 0;
    xx1 = xx1(validIdx);
    yy1 = yy1(validIdx);
    xx2 = xx2(validIdx);
    yy2 = yy2(validIdx);
    w = g(validIdx); % Extract weights for valid points

    % Construct weighted A and B matrices
    t = [xx2, zeros(size(xx2, 1), 1)];
    A1 = reshape(t', 1, [])';
    t = [zeros(size(yy2, 1), 1), yy2];
    A2 = reshape(t', 1, [])';
    A3 = repmat([1; 0], size(xx2, 1), 1);
    A4 = repmat([0; 1], size(xx2, 1), 1);
    A = [A1, A2, A3, A4];
    B = reshape([xx1, yy1]', 1, [])';

    % Apply weights to A and B
    W = spdiags(repelem(sqrt(w), 2), 0, size(A, 1), size(A, 1)); % Diagonal weight matrix
    A = W * A;
    B = W * B;

    % Solve weighted least squares
    [x, ~, relres] = lsqr(A, B);

    % Construct affine transformation matrix
    T = zeros(3);
    T(1) = x(1);
    T(5) = x(2);
    T(3) = x(3);
    T(6) = x(4);
    T(end) = 1;
end
