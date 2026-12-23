function D = weighted_dist(X, A, w)
% WEIGHTED_DIST Weighted squared sample-to-anchor distance matrix.
    w = w(:);
    x2w = (X .^ 2) * w;
    a2w = ((A .^ 2) * w)';
    D = bsxfun(@plus, x2w, a2w) - 2.0 * (bsxfun(@times, X, w') * A');
end
