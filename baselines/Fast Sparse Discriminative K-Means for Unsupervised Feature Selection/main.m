%% Main entry script for FSDK (Nie et al., IEEE TNNLS 2023)
% Paper: Fast Sparse Discriminative K-Means for Unsupervised Feature Selection
%
% Usage in MATLAB:
%   Set `data_root` to the directory containing the benchmark .mat files,
%   choose `dataset_name` from {'MSRC-v1','ORL','COIL-20','Animal','ALOI','FashionMNIST'},
%   and run `main`.

clear; clc; warning off;
addpath(genpath(fileparts(mfilename('fullpath'))));

%% Configuration
data_root    = '../../datasets';     % Change to your dataset folder
dataset_name = 'MSRC-v1';        % {'MSRC-v1','ORL','COIL-20','Animal','ALOI','FashionMNIST'}
select_rate  = 0.15;             % 15% global feature budget
gamma_param  = 100;              % Reference default regularization parameter
p_param      = 100;              % Reference default sparse parameter
num_runs     = 20;               % Number of K-means evaluation runs

%% Load and standardize multi-view data
[X, Y, c] = load_benchmark(data_root, dataset_name);
XX = [];
for v = 1:numel(X)
    Xv = zscore(double(X{v}));   % Samples x Features
    XX = [XX, Xv]; %#ok<AGROW>
end
d = size(XX, 2);
s_num = ceil(select_rate * d);

%% Run FSDK feature selection
rng(5489, 'twister');
tic;
[WW, ~, ~, ~, ~, ~] = FSDK(XX, Y, s_num, gamma_param, p_param);
elapsed = toc;

%% Downstream K-means evaluation
metrics = zeros(num_runs, 3);
for r = 1:num_runs
    pred = kmeans(WW', c, 'Start', 'plus', 'MaxIter', 300, 'Replicates', 20, 'EmptyAction', 'singleton');
    res = ClusteringMeasure(Y, pred);
    metrics(r, :) = res(1:3);
end

fprintf('[FSDK | %s | rate=%.2f | time=%.2fs]\n', dataset_name, select_rate, elapsed);
fprintf('  ACC: %.2f +/- %.2f\n', 100*mean(metrics(:,1)), 100*std(metrics(:,1)));
fprintf('  NMI: %.2f +/- %.2f\n', 100*mean(metrics(:,2)), 100*std(metrics(:,2)));
fprintf('  ARI: %.2f +/- %.2f\n', 100*mean(metrics(:,3)), 100*std(metrics(:,3)));
