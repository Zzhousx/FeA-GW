function [Gb, Gm] = gw_grad(v, Ds, Chs, norms, T, pairs, gw)
% GW_GRAD Derivative of cross-view GW energies with respect to D^(v).
    V = numel(Ds);
    M = size(Chs{1}, 1);
    V2 = size(pairs, 1);

    Gb = cell(1, V);
    for idx = 1:V
        Gb{idx} = zeros(M, M);
    end
    for p_idx = 1:V2
        u = pairs(p_idx, 1);
        w_idx = pairs(p_idx, 2);
        Tu = T{p_idx};
        p_vec = sum(Tu, 2);
        q_vec = sum(Tu, 1)';
        Gb{u} = Gb{u} + 2.0 * gw * (Chs{u} .* (p_vec * p_vec') - Tu * Chs{w_idx} * Tu');
        Gb{w_idx} = Gb{w_idx} + 2.0 * gw * (Chs{w_idx} .* (q_vec * q_vec') - Tu' * Chs{u} * Tu);
    end

    G = (Gb{v} - sum(sum(Gb{v} .* Chs{v})) * Chs{v}) / norms(v);
    Gm = 4.0 * bsxfun(@times, Ds{v}, sum(G, 2)') - 4.0 * (Ds{v} * G);
end
