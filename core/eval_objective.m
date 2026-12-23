function [F, energy, fid_term, prior] = eval_objective(Ds, Chs, W, z, T, P, pairs, d, cfg, N)
% EVAL_OBJECTIVE Compute the full FeA-GW objective value.
    V = numel(Ds);
    V2 = size(pairs, 1);
    uM = ones(numel(z), 1) / numel(z);

    energy = 0.0;
    for p_idx = 1:V2
        u = pairs(p_idx, 1);
        v = pairs(p_idx, 2);
        Tu = T{p_idx};
        Qu = gw_cost(Chs{u}, Chs{v}, Tu);
        p_vec = sum(Tu, 2);
        q_vec = sum(Tu, 1)';
        energy = energy ...
            + cfg.gw * sum(sum(Qu .* Tu)) ...
            + cfg.rho * (kl_pos(p_vec, z) + kl_pos(q_vec, z)) ...
            + cfg.eps * xlogx_val(Tu);
    end

    Dbar = zeros(size(Ds{1}));
    w_sum = 0.0;
    prior_w = 0.0;
    for v = 1:V
        Dbar = Dbar + Ds{v} / sqrt(d(v));
        w_sum = w_sum + sum(W{v}) / sqrt(d(v));
        prior_w = prior_w + cfg.beta(v) * sum(W{v});
    end

    Phi = (sum(sum(P .* Dbar)) + cfg.tau * xlogx_val(P)) / N - w_sum;
    fid_term = cfg.alpha * Phi;
    prior = prior_w + cfg.gamma * kl_pos(uM, z);
    F = energy + fid_term + prior;
end

function val = kl_pos(a, b)
    val = sum(a .* (log(a) - log(b)));
end

function val = xlogx_val(X)
    mask = X > 0;
    val = sum(X(mask) .* log(X(mask)));
end
