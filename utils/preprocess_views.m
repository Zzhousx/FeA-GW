function [Xs, keep, d, lo, hi] = preprocess_views(Xs_raw)
% PREPROCESS_VIEWS Remove zero-variance columns and standardize with divisor N.
    V = numel(Xs_raw);
    Xs   = cell(1, V);
    keep = cell(1, V);
    d    = zeros(1, V);
    lo   = cell(1, V);
    hi   = cell(1, V);
    for v = 1:V
        Xv = double(Xs_raw{v});
        sd = std(Xv, 1, 1);
        kv = sd > 0;
        keep{v} = kv;
        Xv = Xv(:, kv);
        mu = mean(Xv, 1);
        sd = sd(kv);
        Xv = bsxfun(@rdivide, bsxfun(@minus, Xv, mu), sd);
        Xs{v} = Xv;
        d(v)  = size(Xv, 2);
        lo{v} = min(Xv, [], 1);
        hi{v} = max(Xv, [], 1);
    end
end
