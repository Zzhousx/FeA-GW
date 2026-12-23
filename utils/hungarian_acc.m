function acc = hungarian_acc(y_true, y_pred)
% HUNGARIAN_ACC Clustering accuracy via optimal linear assignment.
    [~, ~, yt] = unique(y_true(:));
    [~, ~, yp] = unique(y_pred(:));
    K = max(max(yt), max(yp));
    W = accumarray([yp, yt], 1, [K, K]);
    cost = max(W(:)) - W;
    pairs = matchpairs(cost, max(cost(:)) + 1);
    matched = 0;
    for i = 1:size(pairs, 1)
        matched = matched + W(pairs(i, 1), pairs(i, 2));
    end
    acc = matched / numel(yt);
end
