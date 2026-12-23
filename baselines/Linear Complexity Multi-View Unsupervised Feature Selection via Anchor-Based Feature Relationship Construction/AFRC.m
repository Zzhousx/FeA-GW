function [scores, it, counts] = AFRC(Xs, seed, anchor_ratio, max_iters, rel_tol)
% AFRC Alternating optimization and global feature scoring (Liu et al., AAAI 2025).
    if nargin < 3, anchor_ratio = 0.04; end
    if nargin < 4, max_iters = 100; end
    if nargin < 5, rel_tol = 0.01; end

    rng(seed, 'twister');
    V = numel(Xs);
    N = size(Xs{1}, 1);
    dims = zeros(1, V);
    counts = zeros(1, V);
    for v = 1:V
        dims(v) = size(Xs{v}, 2);
        counts(v) = ceil(anchor_ratio * dims(v));
    end
    total = sum(counts);

    H = cell(1, V);
    G = cell(1, V);
    W = cell(1, V);
    for v = 1:V
        H{v} = rand(counts(v), N);
        gv = rand(counts(v), dims(v));
        G{v} = bsxfun(@rdivide, gv, sum(gv, 1));
        [qv, ~] = qr(rand(total, counts(v)), 0);
        W{v} = qv;
    end
    S = rand(total, N);

    prev = afrc_objective(Xs, H, W, G, S);
    it = 2;
    for it = 2:max_iters
        for v = 1:V
            [U_svd, ~, V_svd] = svd(S * H{v}', 'econ');
            W{v} = U_svd * V_svd';
        end
        for v = 1:V
            A = W{v}' * W{v} + G{v} * G{v}';
            H{v} = pinv(A) * (W{v}' * S + G{v} * Xs{v}');
        end
        for v = 1:V
            G{v} = simplex_qp_columns(H{v} * H{v}' + eye(counts(v)), H{v} * Xs{v});
        end
        S = zeros(total, N);
        for v = 1:V
            S = S + W{v} * H{v};
        end
        S = S / V;
        now_loss = afrc_objective(Xs, H, W, G, S);
        if abs(now_loss - prev) / max(1e-12, prev) < rel_tol
            break;
        end
        prev = now_loss;
    end

    score_cells = cell(1, V);
    for v = 1:V
        gram = G{v} * G{v}';
        rad = max(abs(real(eig(0.5 * (gram + gram')))));
        Iv = eye(counts(v));
        score_cells{v} = G{v}' * ((pinv(Iv - (0.9 / max(rad, 1e-12)) * gram) - Iv) * ones(counts(v), 1));
    end
    scores = vertcat(score_cells{:});
end
