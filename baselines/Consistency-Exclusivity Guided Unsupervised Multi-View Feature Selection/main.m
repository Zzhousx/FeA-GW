%% Main entry script for CE-UMFS (Zhou et al., IEEE TMM 2024)
% Paper: Consistency-Exclusivity Guided Unsupervised Multi-View Feature Selection
%
% Usage in MATLAB:
%   Set `data_root` and `dataset_name`, then run `main`.

clear; clc; warning off;
addpath(genpath(fileparts(mfilename('fullpath'))));

%% Configuration
data_root    = '../../datasets';     % Change to your dataset folder
dataset_name = 'MSRC-v1';        % {'MSRC-v1','ORL','COIL-20','Animal','ALOI','FashionMNIST'}
select_rates = [0.05, 0.10, 0.15, 0.20, 0.25];
num_runs     = 20;

%% Load and normalize views
[X_raw, Y, c] = load_benchmark(data_root, dataset_name);
V = numel(X_raw);
n = size(X_raw{1}, 1);
X = cell(1, V);
for v = 1:V
    X{v} = zscore(double(X_raw{v}))';   % Features x Samples
end

param.gamma1  = 1;
param.beta    = 1e4;
param.lambda1 = 1;
param.lambda2 = 0.1;
param.beta2   = 1;
param.v       = V;
param.t       = 2;
param.k       = 10;
param.n       = n;
param.c       = c;
param.NITER   = 15;

options.NeighborMode = 'KNN';
options.k            = 5;
options.WeightMode   = 'HeatKernel';
options.t            = 10;

%% Run CE-UMFS (CE.m)
rng(5489, 'twister');
tic;
[U, consenX, ~] = CE(X, param, options);
elapsed = toc;

for v = 1:V
    U{v} = U{v}';
end
W = DataConcatenate(U)';
XX = consenX';
d = size(XX, 1);
w = vecnorm(W, 2, 2);
[~, feat_idx] = sort(w, 'descend');

%% Downstream K-means evaluation
fprintf('[CE-UMFS | %s | time=%.2fs]\n', dataset_name, elapsed);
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
