function opts = default_params()
% DEFAULT_PARAMS Default hyperparameters and solver settings for FeA-GW.
    opts = struct();
    opts.M            = 30;
    opts.lam          = 0.02;
    opts.gamma        = 1.0;
    opts.rho          = 1.0;
    opts.eps          = 0.005;
    opts.alpha        = 1.0;
    opts.tau          = 0.1;
    opts.Ng           = 5;
    opts.sigma        = 1e-4;
    opts.zeta         = 0.5;
    opts.eta0         = 1.0;
    opts.eta_max      = 1e3;
    opts.gw           = [];
    opts.top_ratio    = 0.15;
    opts.iters        = 100;
    opts.tol          = 1e-7;
    opts.seed         = [];
    opts.kmeans_iters = 50;
end
