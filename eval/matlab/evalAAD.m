function [aad, aad_h, aad_v] = evalAAD(y, vx, vy)
%EVALAAD Compute Axis-Aligned Distortion (AAD) and horizontal/vertical components.
%   Wrapper around evalSd matching Paper Eq. (10)-(13).
    [aad, aad_h, aad_v] = evalSd(y, vx, vy);
end
