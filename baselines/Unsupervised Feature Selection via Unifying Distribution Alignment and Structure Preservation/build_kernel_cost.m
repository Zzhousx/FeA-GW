function C = build_kernel_cost(Z, sigma)
% BUILD_KERNEL_COST Gaussian RKHS squared-distance matrix.
    if nargin < 2, sigma = 1.0; end
    q = sum(Z .^ 2, 2);
    d2 = max(bsxfun(@plus, q, q') - 2.0 * (Z * Z'), 0.0);
    C = 2.0 * (1.0 - exp(-d2 / (2.0 * sigma * sigma)));
    C(1 : size(C, 1) + 1 : end) = 0.0;
end
