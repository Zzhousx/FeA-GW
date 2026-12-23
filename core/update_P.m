function P = update_P(Ds, d, tau)
% UPDATE_P Closed-form sample-to-anchor assignment matrix P.
    V = numel(Ds);
    Dbar = zeros(size(Ds{1}));
    for v = 1:V
        Dbar = Dbar + Ds{v} / sqrt(d(v));
    end
    L = -Dbar / tau;
    L = bsxfun(@minus, L, max(L, [], 2));
    P = exp(L);
    P = bsxfun(@rdivide, P, sum(P, 2));
end
