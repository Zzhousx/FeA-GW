%% Main entry script for CAHR (Song et al., Pattern Recognition 2024)
% Paper: Clean Affinity Matrix Induced Hyper-Laplacian Regularization
%        for Unsupervised Multi-View Feature Selection
%
% Usage in MATLAB:
%   Set `data_root` and `dataset_name`, then run `main`.

clear; clc; warning off;
addpath(genpath(fileparts(mfilename('fullpath'))));

%% Configuration
data_root    = '../../datasets';     % Change to your dataset folder
dataset_name = 'MSRC-v1';        % {'MSRC-v1','ORL','COIL-20','Animal','ALOI'}
select_rates = [0.05, 0.10, 0.15, 0.20, 0.25];
num_runs     = 20;

%% Load and normalize views (Features x Samples)
[X_raw, Y, c] = load_benchmark(data_root, dataset_name);
V = numel(X_raw);
n = size(X_raw{1}, 1);
X = cell(1, V);
XX = [];
dd = zeros(1, V);
for v = 1:V
    Xv = zscore(double(X_raw{v}));
    X{v} = Xv';
    dd(v) = size(X{v}, 1);
    XX = [XX; X{v}]; %#ok<AGROW>
end

param.lambda1 = 1e-6;
param.lambda2 = 1e-6;
param.lambda4 = 1;
param.v       = V;
param.n       = n;
param.c       = c;
param.dd      = dd;
param.NITER   = 50;

options.NeighborMode = 'KNN';
options.k            = 5;
options.WeightMode   = 'HeatKernel';
options.t            = 10;

%% Run CAHR (DCFS.m)
rng(5489, 'twister');
tic;
[U, ~, ~, ~, ~, ~, ~, ~, ~, ~] = DCFS(X, param, options);
elapsed = toc;

for v = 1:V
    U{v} = U{v}';
end
W = DataConcatenate(U)';
d = size(XX, 1);
w = vecnorm(W, 2, 2);
[~, feat_idx] = sort(w, 'descend');

%% Downstream K-means evaluation
fprintf('[CAHR | %s | time=%.2fs]\n', dataset_name, elapsed);
for rate = select_rates
    k_sel = ceil(rate * d);
    Xw = XX(feat_idx(1:k_sel), :);
    metrics = zeros(num_runs, 3);
    for r = 1:num_runs
        pred = kmeans(Xw', c, 'Start', 'plus', 'MaxIter', 300, 'Replicates', 20, 'EmptyAction', 'singleton');
        res = ClusteringMeasure(Y, pred);
        metrics(r, :) = res(1:3);
    end
    fprintf('  rate=%.2f (K=%d) | ACC=%.2f+/-%.2f | NMI=%.2f+/-%.2f | ARI=%.2f+/-%.2f\n', ...
        rate, k_sel, ...
        100*mean(metrics(:,1)), 100*std(metrics(:,1)), ...
        100*mean(metrics(:,2)), 100*std(metrics(:,2)), ...
        100*mean(metrics(:,3)), 100*std(metrics(:,3)));
end
