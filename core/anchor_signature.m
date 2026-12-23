function C = anchor_signature(D)
% ANCHOR_SIGNATURE Pairwise squared differences between anchor distance columns.
    g = sum(D .^ 2, 1)';
    C = bsxfun(@plus, g, g') - 2.0 * (D' * D);
    C(1 : size(C, 1) + 1 : end) = 0.0;
    C = max(C, 0.0);
end
