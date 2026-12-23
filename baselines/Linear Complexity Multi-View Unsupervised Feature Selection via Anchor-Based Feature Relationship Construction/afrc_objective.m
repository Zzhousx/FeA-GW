function loss = afrc_objective(Xs, H, W, G, S)
% AFRC_OBJECTIVE Evaluate AFRC reconstruction and alignment loss.
    loss = 0.0;
    for v = 1:numel(Xs)
        r1 = W{v} * H{v} - S;
        r2 = H{v}' * G{v} - Xs{v};
        loss = loss + sum(r1(:).^2) + sum(G{v}(:).^2) + sum(r2(:).^2);
    end
end
