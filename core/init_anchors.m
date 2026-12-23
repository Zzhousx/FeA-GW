function A = init_anchors(Xs, dims, M, seed, iters)
% INIT_ANCHORS Joint K-means++ anchor initialization across standardized views.
    if nargin >= 4 && ~isempty(seed)
        rng(seed, 'twister');
    end
    V = numel(Xs);
    N = size(Xs{1}, 1);
    Z_cells = cell(1, V);
    for v = 1:V
        Z_cells{v} = Xs{v} / sqrt(dims(v));
    end
    Z = horzcat(Z_cells{:});
    Dtot = size(Z, 2);

    cen = zeros(M, Dtot);
    cen(1, :) = Z(randi(N), :);
    z_norm2 = sum(Z .^ 2, 2);
    min_d2 = inf(N, 1);
    for m = 2:M
        c_prev = cen(m - 1, :);
        d2_new = max(z_norm2 + sum(c_prev .^ 2) - 2.0 * (Z * c_prev'), 0.0);
        min_d2 = min(min_d2, d2_new);
        s = sum(min_d2);
        if s <= 0
            pick = randi(N);
        else
            pick = find(cumsum(min_d2 / s) >= rand(), 1, 'first');
            if isempty(pick), pick = N; end
        end
        cen(m, :) = Z(pick, :);
    end

    for it = 1:iters
        c_norm2 = sum(cen .^ 2, 2)';
        dist2 = bsxfun(@plus, z_norm2, c_norm2) - 2.0 * (Z * cen');
        [~, lab] = min(dist2, [], 2);
        for m = 1:M
            mask = (lab == m);
            if any(mask)
                cen(m, :) = mean(Z(mask, :), 1);
            end
        end
    end

    A = cell(1, V);
    off = 0;
    for v = 1:V
        dv = dims(v);
        A{v} = cen(:, off + 1 : off + dv) * sqrt(dv);
        off = off + dv;
    end
end
