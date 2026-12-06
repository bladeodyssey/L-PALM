function y = soft_threshold(x, threshold)
%SOFT_THRESHOLD Exact signed-L1 Euclidean proximal map.
%   Y = SOFT_THRESHOLD(X,T) = sign(X).*max(abs(X)-T,0).
%   T must be a real nonnegative finite scalar or match size(X).
%   This is NOT nonnegative shrinkage or hard thresholding.
    validateattributes(x, {'double'}, {'real','finite'}, mfilename, 'x');
    validateattributes(threshold, {'double'}, ...
        {'real','finite','nonnegative'}, mfilename, 'threshold');
    assert(isscalar(threshold) || isequal(size(threshold),size(x)), ...
        'soft_threshold:ThresholdSize', ...
        'Threshold must be scalar or the same size as x.');
    y = sign(x) .* max(abs(x) - threshold, 0);
end
