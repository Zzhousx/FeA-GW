function Q = gw_cost(Cu, Cv, T)
% GW_COST Linearized Gromov-Wasserstein contraction Q(T).
    p = sum(T, 2);
    q = sum(T, 1)';
    Q = bsxfun(@plus, (Cu .^ 2) * p, ((Cv .^ 2) * q)') - 2.0 * (Cu * T * Cv);
end
