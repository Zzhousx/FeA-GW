% 合成多视图基准特征权重对比实验（图 3）

warning off;
viz_dir   = fileparts(mfilename('fullpath'));
repo_root = fileparts(viz_dir);
addpath(repo_root);
addpath(fullfile(repo_root, 'core'));
addpath(fullfile(repo_root, 'utils'));

dir_ce   = fullfile(repo_root, 'baselines', 'Consistency-Exclusivity Guided Unsupervised Multi-View Feature Selection');
dir_jmv  = fullfile(repo_root, 'baselines', 'Joint Multi-View Unsupervised Feature Selection and Graph Learning');
dir_afrc = fullfile(repo_root, 'baselines', 'Linear Complexity Multi-View Unsupervised Feature Selection via Anchor-Based Feature Relationship Construction');
dir_rgwd = fullfile(repo_root, 'baselines', 'Unsupervised Feature Selection via Unifying Distribution Alignment and Structure Preservation');
dir_fsdk = fullfile(repo_root, 'baselines', 'Fast Sparse Discriminative K-Means for Unsupervised Feature Selection');

n_rep = 20;
N_syn = 300;
C_syn = 5;
d_v   = 31;
D     = 3 * d_v;
k_syn = ceil(0.15 * D);

true_mask = false(1, D);
for v = 1:3
    true_mask((v - 1) * d_v + (1:5)) = true;
end

% 生成 20 组合成多视图数据
datasets_syn = cell(1, n_rep);
for r = 1:n_rep
    rng(1000 + r, 'twister');
    y_shared = repelem((1:C_syn)', N_syn / C_syn);
    Z_shared = randn(C_syn, 5) * 2.5;
    Xs_syn = cell(1, 3);
    for v = 1:3
        A_sh = randn(5, 5);
        X_sh = Z_shared(y_shared, :) * A_sh + 0.35 * randn(N_syn, 5);
        y_conf = randi(C_syn, N_syn, 1);
        Z_conf = randn(C_syn, 5) * 2.5;
        X_cf = Z_conf(y_conf, :) + 0.35 * randn(N_syn, 5);
        X_ns = randn(N_syn, 20);
        X_lc = 1e-4 * randn(N_syn, 1);
        Xs_syn{v} = [X_sh, X_cf, X_ns, X_lc];
    end
    datasets_syn{r} = Xs_syn;
end

methods = {'FeAGW', 'CEUMFS', 'JMVFG', 'AFRC', 'RGWD', 'FSDK'};
W_all = struct();
H_all = struct();
for mi = 1:numel(methods)
    W_all.(methods{mi}) = zeros(n_rep, D);
    H_all.(methods{mi}) = zeros(n_rep, 1);
end

% FeA-GW
opts = default_params();
opts.kmeans_iters = 50;
for r = 1:n_rep
    Xs_syn = datasets_syn{r};
    opts.seed = r - 1;
    res = FeAGW(Xs_syn, opts);
    sc = zeros(1, D);
    offset = 0;
    for v = 1:3
        tmp = zeros(1, d_v);
        tmp(res.keep{v}) = res.scores(offset + (1:res.d(v)))';
        offset = offset + res.d(v);
        sc((v - 1) * d_v + (1:d_v)) = tmp;
    end
    W_all.FeAGW(r, :) = sc / max(max(sc), 1e-12);
    [~, ord] = sort(sc, 'descend');
    H_all.FeAGW(r) = sum(true_mask(ord(1:k_syn)));
end

% CE-UMFS
addpath(dir_ce);
param.gamma1 = 1; param.beta = 1e4; param.lambda1 = 1; param.lambda2 = 0.1;
param.beta2 = 1; param.v = 3; param.t = 2; param.k = 10; param.n = N_syn;
param.c = C_syn; param.NITER = 15;
options.NeighborMode = 'KNN'; options.k = 5; options.WeightMode = 'HeatKernel'; options.t = 10;
for r = 1:n_rep
    Xs_syn = datasets_syn{r};
    X_ce = cell(1, 3);
    for v = 1:3
        X_ce{v} = zscore(double(Xs_syn{v}));
    end
    rng(r - 1, 'twister');
    [U, ~, ~] = CE(X_ce, param, options);
    for v = 1:3
        U{v} = U{v}';
    end
    Wmat = DataConcatenate(U)';
    sc = vecnorm(Wmat, 2, 2)';
    W_all.CEUMFS(r, :) = sc / max(max(sc), 1e-12);
    [~, ord] = sort(sc, 'descend');
    H_all.CEUMFS(r) = sum(true_mask(ord(1:k_syn)));
end
rmpath(dir_ce);

% JMVFG
addpath(dir_jmv);
for r = 1:n_rep
    Xs_syn = datasets_syn{r};
    X_j = cell(1, 3);
    for v = 1:3
        X_j{v} = zscore(double(Xs_syn{v}));
    end
    rng(r - 1, 'twister');
    [ranking, ~, ~] = JMVFG(X_j, 1, 1, 1e-3, C_syn);
    top_k = ranking(1:k_syn);
    W_all.JMVFG(r, top_k) = 1.0;
    H_all.JMVFG(r) = sum(true_mask(top_k));
end
rmpath(dir_jmv);

% AFRC
addpath(dir_afrc);
for r = 1:n_rep
    Xs_syn = datasets_syn{r};
    [Xs_a, keep_a, dims_a] = preprocess_afrc(Xs_syn);
    [scores_a, ~, ~] = AFRC(Xs_a, r - 1, 0.04, 100, 0.01);
    sc = zeros(1, D);
    offset = 0;
    for v = 1:3
        tmp = zeros(1, d_v);
        tmp(keep_a{v}) = scores_a(offset + (1:dims_a(v)))';
        offset = offset + dims_a(v);
        sc((v - 1) * d_v + (1:d_v)) = tmp;
    end
    W_all.AFRC(r, :) = sc / max(max(sc), 1e-12);
    [~, ord] = sort(sc, 'descend');
    H_all.AFRC(r) = sum(true_mask(ord(1:k_syn)));
end
rmpath(dir_afrc);

% RGWD
addpath(dir_rgwd);
for r = 1:n_rep
    Xs_syn = datasets_syn{r};
    [best_idx, ~, ~] = RGWD(Xs_syn, r - 1, 0.15, 1.0, 0.1, 200);
    W_all.RGWD(r, best_idx) = 1.0;
    H_all.RGWD(r) = sum(true_mask(best_idx));
end
rmpath(dir_rgwd);

% FSDK
addpath(genpath(dir_fsdk));
for r = 1:n_rep
    Xs_syn = datasets_syn{r};
    XX = [zscore(Xs_syn{1}), zscore(Xs_syn{2}), zscore(Xs_syn{3})];
    sc = run_fsdk_woodbury(XX, C_syn, 100, 1, r - 1);
    W_all.FSDK(r, :) = sc / max(max(sc), 1e-12);
    [~, ord] = sort(sc, 'descend');
    H_all.FSDK(r) = sum(true_mask(ord(1:k_syn)));
end
rmpath(genpath(dir_fsdk));

res_dir = fullfile(viz_dir, 'results');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end
save(fullfile(res_dir, 'synthetic_weights.mat'), 'W_all', 'H_all', 'true_mask', 'methods', '-v7');

function score = run_fsdk_woodbury(XX, c, gamma_p, p_use, seed)
    rng(seed, 'twister');
    Xt = XX';
    [d_f, n_f] = size(Xt);
    Xt = Xt - mean(Xt, 2);
    Ymat = zeros(n_f, c);
    for ii = 1:n_f
        Ymat(ii, randperm(c, 1)) = 1;
    end
    G = Ymat * (Ymat' * Ymat + eps * eye(c))^(-0.5);
    u_diag = ones(d_f, 1);
    prev_obj = inf;
    for iter = 1:30
        b = (G' * ones(n_f, 1)) ./ n_f;
        invD = 1.0 ./ (gamma_p * u_diag + eps);
        invDX = bsxfun(@times, Xt, invD);
        M_small = eye(n_f) + Xt' * invDX;
        W = invDX * (M_small \ G);
        row_sq = sum(W .^ 2, 2);
        u_diag = (0.5 * p_use) ./ ((row_sq .^ (1 - 0.5 * p_use)) + eps);
        twopnormw = row_sq .^ (0.5 * p_use);
        [Ymat, ~, ~] = updateY(Xt, W, b, Ymat, c, 20);
        G = Ymat * (Ymat' * Ymat + eps * eye(c))^(-0.5);
        obj = norm(Xt' * W + ones(n_f, 1) * b' - G, 'fro')^2 + gamma_p * sum(twopnormw);
        if iter > 2 && abs(obj - prev_obj) < 1e-3
            break;
        end
        prev_obj = obj;
    end
    score = sum(W .^ 2, 2)';
end
