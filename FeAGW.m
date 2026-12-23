function res = FeAGW(Xs_raw, opts)
% FEAGW Feature-Adaptive Gromov-Wasserstein unsupervised multi-view feature selection.
%
% Inputs:
%   Xs_raw : 1 x V cell array of N x d_v view matrices
%   opts   : optional parameter struct (see core/default_params.m)
%
% Output:
%   res    : struct with fields W, A, z, T, P, keep, d, scores, order, hist, iterations

    cfg = default_params();
    if nargin >= 2 && isstruct(opts)
        fnames = fieldnames(opts);
        for i = 1:numel(fnames)
            cfg.(fnames{i}) = opts.(fnames{i});
        end
    end

    [Xs_std, keep, ~] = preprocess_views(Xs_raw);
    V = numel(Xs_std);
    Xs_cos = cell(1, V);
    for v = 1:V
        rn = sqrt(sum(Xs_std{v} .^ 2, 2));
        rn(rn == 0) = 1.0;
        Xs_cos{v} = bsxfun(@rdivide, Xs_std{v}, rn);
    end
    [Xs, ~, d, lo, hi] = preprocess_views(Xs_cos);
    N = size(Xs{1}, 1);
    M = cfg.M;

    pairs = nchoosek(1:V, 2);
    V2 = size(pairs, 1);
    if isempty(cfg.gw)
        cfg.gw = double(M) / double(V2);
    end
    cfg.beta = cfg.lam ./ sqrt(d);
    cfg.etaT = 1.0 / (2.0 * cfg.gw + 2.0 * cfg.rho + cfg.eps);

    W = cell(1, V);
    for v = 1:V
        W{v} = ones(d(v), 1) / sqrt(d(v));
    end
    A = init_anchors(Xs, d, M, cfg.seed, cfg.kmeans_iters);
    z = ones(M, 1) / M;
    T = cell(1, V2);
    for p_idx = 1:V2
        T{p_idx} = ones(M, M) / (M * M);
    end

    Ds    = cell(1, V);
    Chs   = cell(1, V);
    norms = zeros(1, V);
    for v = 1:V
        Ds{v} = weighted_dist(Xs{v}, A{v}, W{v});
        Cv = anchor_signature(Ds{v});
        norms(v) = norm(Cv, 'fro');
        Chs{v} = Cv / norms(v);
    end

    P = update_P(Ds, d, cfg.tau);
    etaW = repmat(cfg.eta0, 1, V);
    etaA = repmat(cfg.eta0, 1, V);

    hist = zeros(1, cfg.iters + 1);
    hist(1) = eval_objective(Ds, Chs, W, z, T, P, pairs, d, cfg, N);
    actual_iters = 0;

    for t = 1:cfg.iters
        T = update_T(T, Chs, z, pairs, cfg);
        P = update_P(Ds, d, cfg.tau);
        for v = 1:V
            [W, Ds, Chs, norms, etaW(v)] = update_w( ...
                v, Xs, W, A, Ds, Chs, norms, z, T, P, pairs, d, etaW(v), cfg);
        end
        for v = 1:V
            [A, Ds, Chs, norms, etaA(v)] = update_a( ...
                v, Xs, W, A, Ds, Chs, norms, z, T, P, pairs, d, lo{v}, hi{v}, etaA(v), cfg);
        end
        z = update_z(T, M, cfg);

        actual_iters = t;
        hist(t + 1) = eval_objective(Ds, Chs, W, z, T, P, pairs, d, cfg, N);
        if abs(hist(t) - hist(t + 1)) <= cfg.tol * max(1.0, abs(hist(t + 1)))
            break;
        end
    end
    hist = hist(1 : actual_iters + 1);

    score_cells = cell(1, V);
    p_col = sum(P, 1)';
    for v = 1:V
        mse_k = (sum(Xs{v} .^ 2, 1) - 2.0 * sum(Xs{v} .* (P * A{v}), 1) ...
            + sum(bsxfun(@times, A{v} .^ 2, p_col), 1)) / N;
        bk = max(1.0 - mse_k(:), 0.0);
        bs = sort(bk, 'descend');
        k_top = max(1, ceil(cfg.top_ratio * numel(bs)));
        bar_b = max(mean(bs(1:k_top)), 1e-6);
        score_cells{v} = sqrt(d(v) * bar_b) * W{v};
    end
    scores = vertcat(score_cells{:});
    [~, order] = sort(scores, 'descend');

    res = struct();
    res.W          = W;
    res.A          = A;
    res.z          = z;
    res.T          = T;
    res.P          = P;
    res.Ds         = Ds;
    res.Chs        = Chs;
    res.norms      = norms;
    res.keep       = keep;
    res.d          = d;
    res.scores     = scores;
    res.order      = order;
    res.hist       = hist;
    res.iterations = actual_iters;
    res.cfg        = cfg;
    res.pairs      = pairs;
end
