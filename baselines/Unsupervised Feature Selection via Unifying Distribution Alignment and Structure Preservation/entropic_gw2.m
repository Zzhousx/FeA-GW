function [val, err] = entropic_gw2(C, D, eps_reg, max_iter, tol)
% ENTROPIC_GW2 Entropic Gromov-Wasserstein squared distortion via Sinkhorn PGD.
    if nargin < 3, eps_reg = 0.1; end
    if nargin < 4, max_iter = 200; end
    if nargin < 5, tol = 1e-9; end

    n = size(C, 1);
    p = ones(n, 1) / n;
    T = ones(n, n) / (n * n);
    c_const = (C .^ 2) * p;
    d_const = (D .^ 2) * p;
    base = bsxfun(@plus, c_const, d_const');
    err = 0.0;

    for it = 1:max_iter
        M = base - 2.0 * (C * T * D);
        L = -M / eps_reg;
        L = L - max(L(:));
        [T_new, err] = sinkhorn_uniform(exp(L), 1e-9, 500);
        if norm(T_new - T, 'fro') <= tol
            T = T_new;
            break;
        end
        T = T_new;
    end
    M_final = base - 2.0 * (C * T * D);
    val = sum(sum(M_final .* T));
end
