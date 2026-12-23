function G = simplex_qp_columns(Q, B)
% SIMPLEX_QP_COLUMNS Solve min_{g>=0, 1'g=1} g'Qg - 2 b'g for every column of B.
    [m, d] = size(B);
    L = max(real(eig(0.5 * (Q + Q'))));
    step = 1.0 / max(2.0 * L, 1e-12);

    G = ones(m, d) / m;
    Y = G;
    t = 1.0;
    for it = 1:300
        grad = 2.0 * (Q * Y - B);
        G_new = proj_simplex_cols(Y - step * grad);
        if max(max(abs(G_new - G))) <= 1e-8
            G = G_new;
            break;
        end
        t_new = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t * t));
        Y = G_new + ((t - 1.0) / t_new) * (G_new - G);
        G = G_new;
        t = t_new;
    end
end

function X = proj_simplex_cols(V)
    [m, d] = size(V);
    U = sort(V, 1, 'descend');
    cssv = cumsum(U, 1) - 1.0;
    ind = (1:m)';
    cond = bsxfun(@gt, U - bsxfun(@rdivide, cssv, ind), 0);
    rho = sum(cond, 1);
    lin_idx = sub2ind([m, d], rho, 1:d);
    theta = cssv(lin_idx) ./ rho;
    X = max(bsxfun(@minus, V, theta), 0.0);
end
