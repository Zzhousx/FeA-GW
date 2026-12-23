% Quick demo of FeA-GW on MSRC-v1 (15% feature budget).

clear; clc;
repo_root = fileparts(mfilename('fullpath'));
addpath(repo_root);
addpath(fullfile(repo_root, 'core'));
addpath(fullfile(repo_root, 'utils'));

dataset_name = 'MSRC-v1';
select_rate  = 0.15;

[Xs, y] = load_dataset(dataset_name);
opts = default_params();

tic;
res = FeAGW(Xs, opts);
elapsed = toc;

[acc, nmi, K] = evaluate_clustering(Xs, res.keep, res.d, res.order, y, select_rate, opts.seed);
fprintf('[FeA-GW | %s | K=%d | iters=%d | time=%.2fs] ACC = %.2f%%, NMI = %.2f%%\n', ...
    dataset_name, K, res.iterations, elapsed, acc, nmi);
