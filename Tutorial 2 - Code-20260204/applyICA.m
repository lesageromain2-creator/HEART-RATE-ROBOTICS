function [signalOut, components] = applyICA(rgbNorm, componentIndex)
%%%%%%%%%%%%%%%%%%%%%%%%%
% [signalOut, components] = applyICA(rgbNorm, componentIndex)
%
% Task: Separate independent sources from normalized RGB using ICA (FastICA-style).
%       The pulse signal is typically in component 2 (green-related).
%
% Inputs:
%   - rgbNorm: Nx3 matrix, normalized R,G,B temporal signals (zero mean, unit variance)
%   - componentIndex: 1, 2, or 3 to force which component to return; or [] to auto-select
%                     (auto = component with max power in HR band, usually 2)
%
% Outputs:
%   - signalOut: Nx1 signal used for spectral analysis (pulse-like)
%   - components: Nx3 matrix, the three ICA components
%
% Author: ECAM LaSalle / Poh et al. methodology
%%%%%%%%%%%%%%%%%%%%%%%%%

if nargin < 2
    componentIndex = [];
end

X = rgbNorm;
N = size(X, 1);
% Center
X = X - mean(X, 1);
% Whiten: Z = W_white * X', Z is 3 x N
C = cov(X);
[U, D] = eig(C);
D = max(D, 1e-10 * eye(3));
W_white = U * diag(1 ./ sqrt(diag(D))) * U';
Z = (W_white * X')';  % N x 3, then we work with Z' = 3 x N
Z = Z';

% FastICA (deflation) with g = tanh (w as column vector 3x1)
W_ica = zeros(3, 3);
Z_work = Z;

for comp = 1:3
    w = randn(3, 1);
    w = w / norm(w);
    for iter = 1:200
        y = w' * Z_work;   % 1 x N
        g = tanh(y);
        gprime = 1 - g.^2;
        wnew = (Z_work * g') / N - mean(gprime) * w;  % 3x1 - 3x1
        % Orthogonalize to previously found components
        if comp > 1
            wnew = wnew - (W_ica(1:comp-1, :)' * (W_ica(1:comp-1, :) * wnew));
        end
        wnew = wnew / (norm(wnew) + 1e-10);
        if norm(wnew - w) < 1e-6
            break
        end
        w = wnew;
    end
    W_ica(comp, :) = w';
    % Deflate: remove projection of Z on w
    Z_work = Z_work - w * (w' * Z_work);
end

% Sources: S = W_ica * (W_white * X'), 3 x N
S = W_ica * (W_white * X');
components = S';  % N x 3

% Select output signal
if ~isempty(componentIndex) && isscalar(componentIndex) && componentIndex >= 1 && componentIndex <= 3
    signalOut = components(:, componentIndex);
else
    % Auto-select: component with max power in [0.75, 4] Hz
    fs = 15;
    n = size(components, 1);
    nhalf = floor(n/2) + 1;
    f = (0:nhalf-1) * (fs / n);
    mask = (f >= 0.75 & f <= 4);
    if sum(mask) < 2
        signalOut = components(:, 2);
        return
    end
    pow = zeros(1, 3);
    for k = 1:3
        Y = fft(components(:, k), n);
        power = abs(Y(1:nhalf)).^2;
        pow(k) = sum(power(mask));
    end
    [~, idx] = max(pow);
    signalOut = components(:, idx);
end

end
