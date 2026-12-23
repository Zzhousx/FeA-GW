%% Main entry script for UKMFS (Hu et al., IEEE TNNLS 2025)
% Paper: Unsupervised Kernel-Based Multi-View Feature Selection with
%        Robust Self-Representation and Binary Hashing
%
% Usage in MATLAB:
%   Set `data_root` and `dataset_name`, then run `main`.

clear; clc; warning off;
addpath(genpath(fileparts(mfilename('fullpath'))));

%% Configuration
data_root    = '../../datasets';     % Change to your dataset folder
dataset_name = 'MSRC-v1';        % {'MSRC-v1','ORL','COIL-20','Animal','ALOI'}
select_rates = [0.05, 0.10, 0.15, 0.20, 0.25];
alpha_param  = 10;
beta_param   = 1e3;
gamma_param  = 1e3;
sigma_param  = 1e3;
num_runs     = 20;

%% Load and standardize views
[X_raw, Y, c] = load_benchmark(data_root, dataset_name);
V = numel(X_raw);
X = cell(1, V);
XX = [];
for v = 1:V
    X{v} = zscore(double(X_raw{v}));    % Samples x Features
    XX = [XX; X{v}']; %#ok<AGROW>
end
r_bits = c * 2;

%% Run UKMFS (MVUHFS.m)
rng(5489, 'twister');
tic;
[U, ~, ~, ~] = MVUHFS(X, r_bits, alpha_param, beta_param, gamma_param, sigma_param);
elapsed = toc;

for v = 1:V
    U{v} = U{v}';
end
W = DataConcatenate(U)';
d = size(XX, 1);
w = vecnorm(W, 2, 2);
[~, feat_idx] = sort(w, 'descend');

%% Downstream K-means evaluation
fprintf('[UKMFS | %s | time=%.2fs]\n', dataset_name, elapsed);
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
