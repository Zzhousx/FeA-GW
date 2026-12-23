function [X_views, Y, c] = load_benchmark(data_root, dataset_name)
%LOAD_BENCHMARK Load one of the six multi-view benchmark .mat files.
%   Returns X_views as a 1xV cell array of (N x d_v) double matrices,
%   Y as an (N x 1) column label vector, and c as the number of classes.

    switch dataset_name
        case 'MSRC-v1'
            S = load(resolve_mat(data_root, {'MSRC_V1_5views.mat'}));
            X_views = S.X;
            Y = S.Y(:);
        case 'ORL'
            S = load(resolve_mat(data_root, {'ORL_mtv.mat'}));
            X_views = cell(1, numel(S.X));
            for i = 1:numel(S.X), X_views{i} = double(S.X{i}'); end
            Y = S.gt(:);
        case 'COIL-20'
            S = load(resolve_mat(data_root, {'Coil20.mat'}));
            X_views = cell(1, numel(S.data));
            for i = 1:numel(S.data), X_views{i} = double(S.data{i}'); end
            Y = S.label(:);
        case 'Animal'
            S = load(resolve_mat(data_root, {'Animal.mat', fullfile('large-scale','Animal.mat')}));
            X_views = cell(1, numel(S.X));
            for i = 1:numel(S.X), X_views{i} = double(S.X{i}'); end
            Y = S.gt(:);
        case 'ALOI'
            S = load(resolve_mat(data_root, {'ALOI3v.mat', fullfile('large-scale','ALOI3v.mat')}));
            X_views = cell(1, numel(S.X));
            for i = 1:numel(S.X), X_views{i} = double(S.X{i}); end
            Y = S.truth(:);
        case 'FashionMNIST'
            S = load(resolve_mat(data_root, {'FashionMNIST_MultiView_Cell.mat'}));
            X_views = cell(1, numel(S.X));
            for i = 1:numel(S.X), X_views{i} = double(S.X{i}'); end
            Y = S.Y(:);
        otherwise
            error('Unknown dataset: %s', dataset_name);
    end
    for i = 1:numel(X_views)
        X_views{i} = double(X_views{i});
    end
    c = numel(unique(Y));
end

function p = resolve_mat(root, candidates)
    for i = 1:numel(candidates)
        cand = fullfile(root, candidates{i});
        if exist(cand, 'file')
            p = cand;
            return;
        end
    end
    error('Dataset file not found under %s. Place the .mat files in data_root.', root);
end
