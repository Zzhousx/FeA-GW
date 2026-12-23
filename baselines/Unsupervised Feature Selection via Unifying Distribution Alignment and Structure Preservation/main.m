% Entry script for RGWD (Cao et al., 2025).

clear; clc;
this_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(this_dir));
addpath(fullfile(repo_root, 'utils'));
addpath(this_dir);

data_dir = fullfile(repo_root, 'datasets');
dataset_name = 'MSRC-v1';
select_rate = 0.15;
sigma = 1.0;
eps_reg = 0.1;
seeds = 0:19;

[Xs_raw, y] = load_dataset(dataset_name, data_dir);
[~, keep, dims] = preprocess_views(Xs_raw);

accs = zeros(1, numel(seeds));
nmis = zeros(1, numel(seeds));
for i = 1:numel(seeds)
    s = seeds(i);
    [best_idx, ~, ~] = RGWD(Xs_raw, s, select_rate, sigma, eps_reg);
    order = [best_idx(:); setdiff((1:sum(dims))', best_idx(:), 'stable')];
    [accs(i), nmis(i), ~] = evaluate_clustering(Xs_raw, keep, dims, order, y, select_rate, s);
end

fprintf('[RGWD | %s | rate=%.2f] ACC: %.2f +/- %.2f | NMI: %.2f +/- %.2f\n', ...
    dataset_name, select_rate, mean(accs), std(accs), mean(nmis), std(nmis));
