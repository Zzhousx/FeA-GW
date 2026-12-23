function [Xs, y] = load_dataset(name, data_dir)
% LOAD_DATASET Load one of the six multi-view benchmark datasets.
    if nargin < 2 || isempty(data_dir)
        this_dir = fileparts(mfilename('fullpath'));
        data_dir = fullfile(fileparts(this_dir), 'datasets');
    end

    switch name
        case 'MSRC-v1'
            S = load(find_mat(data_dir, {'MSRC_V1_5views.mat'}));
            Xs = orient_views(S.X, false);
            y = double(S.Y(:));
        case 'ORL'
            S = load(find_mat(data_dir, {'ORL_mtv.mat'}));
            Xs = orient_views(S.X, true);
            y = double(S.gt(:));
        case 'COIL-20'
            S = load(find_mat(data_dir, {'Coil20.mat'}));
            Xs = orient_views(S.data, true);
            y = double(S.label(:));
        case 'Animal'
            S = load(find_mat(data_dir, {'Animal.mat', fullfile('large-scale', 'Animal.mat')}));
            Xs = orient_views(S.X, true);
            y = double(S.gt(:));
        case 'ALOI'
            S = load(find_mat(data_dir, {'ALOI3v.mat', fullfile('large-scale', 'ALOI3v.mat')}));
            Xs = orient_views(S.X, false);
            y = double(S.truth(:));
        case 'FashionMNIST'
            S = load(find_mat(data_dir, {'FashionMNIST_MultiView_Cell.mat'}));
            Xs = orient_views(S.X, false);
            y = double(S.Y(:));
        otherwise
            error('Unknown dataset: %s', name);
    end
    [~, ~, y] = unique(y);
end

function fpath = find_mat(root, candidates)
    for i = 1:numel(candidates)
        p = fullfile(root, candidates{i});
        if exist(p, 'file') == 2
            fpath = p;
            return;
        end
    end
    error('Dataset file not found in %s (expected: %s)', root, strjoin(candidates, ', '));
end

function Xs = orient_views(cell_views, do_transpose)
    V = numel(cell_views);
    Xs = cell(1, V);
    for v = 1:V
        M = double(cell_views{v});
        if do_transpose
            M = M';
        end
        Xs{v} = M;
    end
end
