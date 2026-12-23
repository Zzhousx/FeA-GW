function [W, Ds, Chs, norms, eta_v, grad_smooth] = update_w(v, Xs, W, A, Ds, Chs, norms, z, T, P, pairs, d, eta_v, cfg)
% UPDATE_W Proximal backtracking update for feature weights w^(v).
    N = size(Xs{v}, 1);
    [~, Gm] = gw_grad(v, Ds, Chs, norms, T, pairs, cfg.gw);
    B = Gm + (cfg.alpha / (N * sqrt(d(v)))) * P;
    Xv = Xs{v};
    av = A{v};
    grad_smooth = (Xv .^ 2)' * sum(B, 2) ...
        - 2.0 * sum(Xv .* (B * av), 1)' ...
        + (av .^ 2)' * sum(B, 1)' ...
        - cfg.alpha / sqrt(d(v));

    F0 = eval_objective(Ds, Chs, W, z, T, P, pairs, d, cfg, N);
    eta = min(2.0 * eta_v, cfg.eta_max);
    while true
        wn = proj_sphere(W{v} - eta * (grad_smooth + cfg.beta(v)));
        Dv_new = weighted_dist(Xv, av, wn);
        Cv_new = anchor_signature(Dv_new);
        nv_new = norm(Cv_new, 'fro');
        if nv_new == 0
            F_new = inf;
        else
            Ds_tmp = Ds;   Ds_tmp{v}  = Dv_new;
            Chs_tmp = Chs; Chs_tmp{v} = Cv_new / nv_new;
            W_tmp = W;     W_tmp{v}   = wn;
            F_new = eval_objective(Ds_tmp, Chs_tmp, W_tmp, z, T, P, pairs, d, cfg, N);
        end
        if F_new <= F0 - 0.5 * cfg.sigma * sum((wn - W{v}) .^ 2) || eta < 1e-14
            break;
        end
        eta = eta * cfg.zeta;
    end

    eta_v    = eta;
    W{v}     = wn;
    Ds{v}    = Dv_new;
    norms(v) = nv_new;
    Chs{v}   = Cv_new / nv_new;
end
