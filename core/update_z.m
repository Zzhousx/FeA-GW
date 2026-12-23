function z = update_z(T, M, cfg)
% UPDATE_Z Closed-form update for shared landmark saliency z.
    V2 = numel(T);
    s = zeros(M, 1);
    for p_idx = 1:V2
        s = s + sum(T{p_idx}, 2) + sum(T{p_idx}, 1)';
    end
    z = (cfg.rho * s + cfg.gamma / M) / (2.0 * V2 * cfg.rho + cfg.gamma);
end
