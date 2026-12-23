function [Xs, keep, dims] = preprocess_afrc(Xs_raw)
% PREPROCESS_AFRC Discard constant columns and standardize each view.
    V = numel(Xs_raw);
    Xs = cell(1, V);
    keep = cell(1, V);
    dims = zeros(1, V);
    for v = 1:V
        Xv = double(Xs_raw{v});
        sd = std(Xv, 1, 1);
        kv = sd > 0;
        keep{v} = kv;
        Xv = Xv(:, kv);
        Xv = bsxfun(@rdivide, bsxfun(@minus, Xv, mean(Xv, 1)), sd(kv));
        Xs{v} = Xv;
        dims(v) = size(Xv, 2);
    end
end
