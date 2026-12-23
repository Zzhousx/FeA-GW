function [best_idx, losses, worst_err] = RGWD(Xs_raw, seed, rate, sigma, eps_reg, n_candidates)
% RGWD Random feature subset evaluation via entropic kernel-GW distortion (Cao et al., 2025).
    if nargin < 3, rate = 0.15; end
    if nargin < 4, sigma = 1.0; end
    if nargin < 5, eps_reg = 0.1; end

    V = numel(Xs_raw);
    N = size(Xs_raw{1}, 1);
    blocks = cell(1, V);
    for v = 1:V
        Xv = double(Xs_raw{v});
        sd = std(Xv, 1, 1);
        Xv = Xv(:, sd > 0);
        lo = min(Xv, [], 1);
        span = max(Xv, [], 1) - lo;
        blocks{v} = bsxfun(@rdivide, bsxfun(@minus, Xv, lo), span);
    end
    Z_all = horzcat(blocks{:});
    d = size(Z_all, 2);

    if N >= 10000
        n_sel = floor(N / 5);
    else
        n_sel = floor(7 * N / 10);
    end
    if nargin < 6 || isempty(n_candidates)
        if N >= 1440
            n_candidates = 100;
        else
            n_candidates = 500;
        end
    end

    rng(seed, 'twister');
    perm = randperm(N, n_sel);
    Z = Z_all(perm, :);
    C = build_kernel_cost(Z, sigma);

    K = ceil(rate * d);
    losses = zeros(1, n_candidates);
    best_loss = inf;
    best_idx = 1:K;
    worst_err = 0.0;

    for c = 1:n_candidates
        idx = sort(randperm(d, K));
        D = build_kernel_cost(Z(:, idx), sigma);
        [val, err] = entropic_gw2(C, D, eps_reg, 200, 1e-9);
        losses(c) = val;
        worst_err = max(worst_err, err);
        if val < best_loss
            best_loss = val;
            best_idx = idx;
        end
    end
end
