%% Main entry script for JMVFG (Fang et al., Information Fusion 2023)
% Paper: Joint Multi-View Unsupervised Feature Selection and Graph Learning
%
% Usage in MATLAB:
%   Set `data_root` and `dataset_name`, then run `main`.

clear; clc; warning off;
addpath(genpath(fileparts(mfilename('fullpath'))));

%% Configuration
data_root    = '../../datasets';     % Change to your dataset folder
dataset_name = 'MSRC-v1';        % {'MSRC-v1','ORL','COIL-20','Animal','ALOI'}
select_rates = [0.05, 0.10, 0.15, 0.20, 0.25];
eta_param    = 1;
gamma_param  = 1;
beta_param   = 1e-3;
num_runs     = 20;

%% Load and normalize views (Features x Samples expected by JMVFG.m)
[X_raw, Y, c] = load_benchmark(data_root, dataset_name);
V = numel(X_raw);
X = cell(1, V);
XX = [];
for v = 1:V
    Xv = zscore(double(X_raw{v}));  % Samples x Features
    X{v} = Xv';                     % Features x Samples
    XX = [XX; X{v}]; %#ok<AGROW>
end
d = size(XX, 1);

%% Run JMVFG feature selection
rng(5489, 'twister');
tic;
[feat_idx, ~, ~] = JMVFG(X, eta_param, gamma_param, beta_param, c);
elapsed = toc;

%% Downstream K-means evaluation across feature budgets
fprintf('[JMVFG | %s | time=%.2fs]\n', dataset_name, elapsed);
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
