% FashionMNIST 28x28 像素视图特征权重对比实验（图 4）

warning off;
viz_dir   = fileparts(mfilename('fullpath'));
repo_root = fileparts(viz_dir);
addpath(repo_root);
addpath(fullfile(repo_root, 'core'));
addpath(fullfile(repo_root, 'utils'));

dir_ce   = fullfile(repo_root, 'baselines', 'Consistency-Exclusivity Guided Unsupervised Multi-View Feature Selection');
dir_afrc = fullfile(repo_root, 'baselines', 'Linear Complexity Multi-View Unsupervised Feature Selection via Anchor-Based Feature Relationship Construction');
dir_rgwd = fullfile(repo_root, 'baselines', 'Unsupervised Feature Selection via Unifying Distribution Alignment and Structure Preservation');
dir_fsdk = fullfile(repo_root, 'baselines', 'Fast Sparse Discriminative K-Means for Unsupervised Feature Selection');

S_fm = load(fullfile(repo_root, 'datasets', 'FashionMNIST_MultiView_Cell.mat'));
y_fm = double(S_fm.Y(:));
[~, ~, y_fm] = unique(y_fm);

% 分层抽样 3000 样本（每类 300 张）
rng(42, 'twister');
idx_sub = [];
for cl = 1:10
    ic = find(y_fm == cl);
    idx_sub = [idx_sub; ic(randperm(numel(ic), 300))]; %#ok<AGROW>
end
N_sub = numel(idx_sub);
V_fm  = numel(S_fm.X);
Xs_fm = cell(1, V_fm);
for v = 1:V_fm
    Mv = double(S_fm.X{v});
    Xs_fm{v} = Mv(idx_sub, :);
end
fm_mean_img = mean(Xs_fm{1}, 1);

n_seeds = 5;
FM_W = struct();
FM_W.FeAGW  = zeros(n_seeds, 784);
FM_W.CEUMFS = zeros(n_seeds, 784);
FM_W.AFRC   = zeros(n_seeds, 784);
FM_W.RGWD   = zeros(n_seeds, 784);
FM_W.FSDK   = zeros(n_seeds, 784);

% FeA-GW
opts = default_params();
opts.kmeans_iters = 10;
for s = 1:n_seeds
    opts.seed = s - 1;
    res = FeAGW(Xs_fm, opts);
    w1 = zeros(1, 784);
    w1(res.keep{1}) = res.W{1}';
    if norm(w1, 2) > 0, w1 = w1 / norm(w1, 2); end
    FM_W.FeAGW(s, :) = w1;
end

% CE-UMFS（前三个视图由 CE.m 内部转置）
addpath(dir_ce);
X_ce = cell(1, V_fm);
for v = 1:V_fm
    Xv_z = zscore(double(Xs_fm{v}));
    if v <= 3
        X_ce{v} = Xv_z;
    else
        X_ce{v} = Xv_z';
    end
end
param.gamma1 = 1; param.beta = 1e4; param.lambda1 = 1; param.lambda2 = 0.1;
param.beta2 = 1; param.v = V_fm; param.t = 2; param.k = 10; param.n = N_sub;
param.c = 10; param.NITER = 15;
options.NeighborMode = 'KNN'; options.k = 5; options.WeightMode = 'HeatKernel'; options.t = 10;
for s = 1:n_seeds
    rng(s - 1, 'twister');
    [U, ~, ~] = CE(X_ce, param, options);
    w1 = vecnorm(U{1}, 2, 2)';
    if norm(w1, 2) > 0, w1 = w1 / norm(w1, 2); end
    FM_W.CEUMFS(s, :) = w1;
end
rmpath(dir_ce);

% AFRC
addpath(dir_afrc);
[Xs_a, keep_a, dims_a] = preprocess_afrc(Xs_fm);
for s = 1:n_seeds
    [scores_a, ~, ~] = AFRC(Xs_a, s - 1, 0.04, 100, 0.01);
    w1 = zeros(1, 784);
    w1(keep_a{1}) = scores_a(1:dims_a(1))';
    if norm(w1, 2) > 0, w1 = w1 / norm(w1, 2); end
    FM_W.AFRC(s, :) = w1;
end
rmpath(dir_afrc);

% RGWD（视图 1 像素子集选择频率）
addpath(dir_rgwd);
rng(42, 'twister');
idx_rg = [];
for cl = 1:10
    ic = find(y_fm(idx_sub) == cl);
    idx_rg = [idx_rg; ic(randperm(numel(ic), 100))]; %#ok<AGROW>
end
Xs_rg = cell(1, V_fm);
for v = 1:V_fm
    Xs_rg{v} = Xs_fm{v}(idx_rg, :);
end
for s = 1:n_seeds
    [best_idx, ~, ~] = RGWD(Xs_rg, s - 1, 0.15, 1.0, 0.1, 100);
    sel_v1 = best_idx(best_idx <= 784);
    FM_W.RGWD(s, sel_v1) = 1.0;
end
rmpath(dir_rgwd);

% FSDK
addpath(genpath(dir_fsdk));
XX_fm = zscore(double(Xs_fm{1}));
for s = 1:n_seeds
    w1 = run_fsdk_woodbury(XX_fm, 10, 100, 1, s - 1);
    if norm(w1, 2) > 0, w1 = w1 / norm(w1, 2); end
    FM_W.FSDK(s, :) = w1;
end
rmpath(genpath(dir_fsdk));

res_dir = fullfile(viz_dir, 'results');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end
save(fullfile(res_dir, 'fmnist_weights.mat'), 'FM_W', 'fm_mean_img', '-v7');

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
