function [acc, nmi, K] = evaluate_clustering(Xs_raw, keep, d, order, y, rate, seed)
% EVALUATE_CLUSTERING Select global top-K standardized features and evaluate via K-means.
    [Xs, ~] = preprocess_views(Xs_raw);
    H_all = horzcat(Xs{:});
    K = ceil(rate * sum(d));
    H_sel = H_all(:, order(1:K));

    C = max(y);
    if nargin >= 7 && ~isempty(seed)
        rng(100 * seed, 'twister');
    end
    pred = kmeans(H_sel, C, 'Start', 'plus', 'MaxIter', 300, 'Replicates', 20, 'EmptyAction', 'singleton');

    acc = 100.0 * hungarian_acc(y, pred);
    nmi = 100.0 * nmi_score(y, pred);
end
