function score = nmi_score(y_true, y_pred)
% NMI_SCORE Normalized mutual information with arithmetic mean normalization.
    [~, ~, yt] = unique(y_true(:));
    [~, ~, yp] = unique(y_pred(:));
    N = numel(yt);
    C_mat = accumarray([yt, yp], 1, [max(yt), max(yp)]);
    p_ij = C_mat / N;
    p_i  = sum(p_ij, 2);
    p_j  = sum(p_ij, 1);
    H_t = -sum(p_i(p_i > 0) .* log(p_i(p_i > 0)));
    H_p = -sum(p_j(p_j > 0) .* log(p_j(p_j > 0)));
    [ii, jj, vv] = find(p_ij);
    MI = sum(vv .* log(vv ./ (p_i(ii) .* p_j(jj)')));
    if H_t + H_p == 0
        score = 1.0;
    else
        score = 2.0 * MI / (H_t + H_p);
    end
end
