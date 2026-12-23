function w = proj_sphere(y)
% PROJ_SPHERE Projection onto the nonnegative unit sphere {w >= 0, ||w||_2 = 1}.
    y = y(:);
    yp = max(y, 0.0);
    if max(yp) <= 0.0
        w = zeros(size(y));
        [~, idx] = max(y);
        w(idx) = 1.0;
    else
        w = yp / norm(yp, 2);
    end
end
