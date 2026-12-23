function [T, err] = sinkhorn_uniform(K, tol, max_iter)
% SINKHORN_UNIFORM Sinkhorn scaling onto uniform marginals.
    if nargin < 2, tol = 1e-9; end
    if nargin < 3, max_iter = 500; end
    n = size(K, 1);
    target = 1.0 / n;
    u = ones(n, 1);
    v = ones(n, 1);
    err = inf;
    for it = 1:max_iter
        u = target ./ max(K * v, 1e-300);
        v = target ./ max(K' * u, 1e-300);
        T = bsxfun(@times, bsxfun(@times, K, u), v');
        err = max(max(abs(sum(T, 2) - target)), max(abs(sum(T, 1)' - target)));
        if err <= tol
            break;
        end
    end
end
