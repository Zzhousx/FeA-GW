function [A, Ds, Chs, norms, eta_v] = update_a(v, Xs, W, A, Ds, Chs, norms, z, T, P, pairs, d, lo_v, hi_v, eta_v, cfg)
% UPDATE_A Semi-implicit backtracking update for view anchors a^(v).
    N = size(Xs{v}, 1);
    [~, Gm] = gw_grad(v, Ds, Chs, norms, T, pairs, cfg.gw);
    Xv = Xs{v};
    av = A{v};
    wv = W{v};
    ga = -2.0 * bsxfun(@times, Gm' * Xv - bsxfun(@times, av, sum(Gm, 1)'), wv');
    Nm = sum(P, 1)';
    xbar = bsxfun(@rdivide, P' * Xv, max(Nm, 1e-300));
    kappa = (2.0 * cfg.alpha / (N * sqrt(d(v)))) * (Nm * wv');

    F0 = eval_objective(Ds, Chs, W, z, T, P, pairs, d, cfg, N);
    eta = min(2.0 * eta_v, cfg.eta_max);
    while true
        om = (eta * kappa) ./ (1.0 + eta * kappa);
        an = om .* xbar + (1.0 - om) .* (av - eta * ga);
        an = bsxfun(@max, bsxfun(@min, an, hi_v), lo_v);
        Dv_new = weighted_dist(Xv, an, wv);
        Cv_new = anchor_signature(Dv_new);
        nv_new = norm(Cv_new, 'fro');
        if nv_new == 0
            F_new = inf;
        else
            Ds_tmp = Ds;   Ds_tmp{v}  = Dv_new;
            Chs_tmp = Chs; Chs_tmp{v} = Cv_new / nv_new;
            F_new = eval_objective(Ds_tmp, Chs_tmp, W, z, T, P, pairs, d, cfg, N);
        end
        if F_new <= F0 - 0.5 * cfg.sigma * sum((an(:) - av(:)) .^ 2) || eta < 1e-14
            break;
        end
        eta = eta * cfg.zeta;
    end

    eta_v    = eta;
    A{v}     = an;
    Ds{v}    = Dv_new;
    norms(v) = nv_new;
    Chs{v}   = Cv_new / nv_new;
end
