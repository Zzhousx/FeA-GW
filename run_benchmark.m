% Multi-dataset and multi-seed benchmark script for FeA-GW.

clear; clc;
repo_root = fileparts(mfilename('fullpath'));
addpath(repo_root);
addpath(fullfile(repo_root, 'core'));
addpath(fullfile(repo_root, 'utils'));

data_dir = fullfile(repo_root, 'datasets');
datasets = {'MSRC-v1', 'ORL', 'COIL-20'};   % Add 'Animal', 'ALOI', 'FashionMNIST' once downloaded
rates    = [0.15];                           % Use [0.05 0.10 0.15 0.20 0.25] for feature-rate curves
seeds    = 0:19;

out_dir = fullfile(repo_root, 'results');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
out_csv = fullfile(out_dir, 'feagw_results.csv');
fid = fopen(out_csv, 'w');
fprintf(fid, 'dataset,seed,rate,K,iterations,final_F,runtime_s,ACC,NMI\n');

for di = 1:numel(datasets)
    ds = datasets{di};
    [Xs, y] = load_dataset(ds, data_dir);
    opts = default_params();
    if strcmp(ds, 'FashionMNIST')
        cur_seeds = 0:min(4, max(seeds));
        opts.kmeans_iters = 10;
    else
        cur_seeds = seeds;
        opts.kmeans_iters = 50;
    end

    acc_mat = zeros(numel(cur_seeds), numel(rates));
    nmi_mat = zeros(numel(cur_seeds), numel(rates));
    for si = 1:numel(cur_seeds)
        s = cur_seeds(si);
        opts.seed = s;
        t0 = tic;
        res = FeAGW(Xs, opts);
        elap = toc(t0);
        for ri = 1:numel(rates)
            [acc, nmi, K] = evaluate_clustering(Xs, res.keep, res.d, res.order, y, rates(ri), s);
            acc_mat(si, ri) = acc;
            nmi_mat(si, ri) = nmi;
            fprintf(fid, '%s,%d,%.2f,%d,%d,%.6f,%.3f,%.4f,%.4f\n', ...
                ds, s, rates(ri), K, res.iterations, res.hist(end), elap, acc, nmi);
        end
    end

    for ri = 1:numel(rates)
        fprintf('%-12s | rate=%.2f | ACC = %5.2f +/- %4.2f | NMI = %5.2f +/- %4.2f\n', ...
            ds, rates(ri), mean(acc_mat(:, ri)), std(acc_mat(:, ri)), ...
            mean(nmi_mat(:, ri)), std(nmi_mat(:, ri)));
    end
end
fclose(fid);
