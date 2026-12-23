function T = update_T(T, Chs, z, pairs, cfg)
% UPDATE_T Entropic mirror-descent updates for pairwise couplings T^(u,v).
    V2 = size(pairs, 1);
    for p_idx = 1:V2
        u = pairs(p_idx, 1);
        v = pairs(p_idx, 2);
        Tu = T{p_idx};
        Cu = Chs{u};
        Cv = Chs{v};
        for step = 1:cfg.Ng
            p_vec = sum(Tu, 2);
            q_vec = sum(Tu, 1)';
            gT = 2.0 * cfg.gw * gw_cost(Cu, Cv, Tu) ...
                + cfg.rho * bsxfun(@plus, log(p_vec ./ z), log(q_vec ./ z)') ...
                + cfg.eps * log(Tu);
            L = log(Tu) - cfg.etaT * gT;
            L = L - max(L(:));
            Tu = exp(L);
            Tu = Tu / sum(Tu(:));
        end
        T{p_idx} = Tu;
    end
end
