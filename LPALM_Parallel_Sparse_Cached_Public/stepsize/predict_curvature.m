function [cInit, origin] = predict_curvature(cache, block, index, cFloor, cCap, firstGuess)
%PREDICT_CURVATURE Predict initial INVERSE step size, with certified cap.
%   [C,ORIGIN] = PREDICT_CURVATURE(CACHE,'A',S,FLOOR,CAP,LA)
%   [C,ORIGIN] = PREDICT_CURVATURE(CACHE,'D',[],FLOOR,CAP,LDavg)
%   Prefer reliable cached ell=q/||delta||^2 (BB1-like direction
%   curvature); if absent, use previous accepted c; else use firstGuess.
%   The prediction is clipped to [cFloor,cCap], not used as proof.
    if nargin~=6
        error('predict_curvature:Arguments','Six arguments are required.');
    end
    validateattributes(cFloor,{'double'}, ...
        {'scalar','real','finite','positive'},mfilename,'cFloor');
    validateattributes(cCap,{'double'}, ...
        {'scalar','real','finite','positive'},mfilename,'cCap');
    validateattributes(firstGuess,{'double'}, ...
        {'scalar','real','finite','nonnegative'},mfilename,'firstGuess');
    assert(cCap>=cFloor,'predict_curvature:Cap','cCap must be >= cFloor.');
    assert(ischar(block) || (isstring(block) && isscalar(block)), ...
        'predict_curvature:Block','Block must be A or D.');
    switch upper(char(block))
        case 'A'
            validateattributes(index, {'numeric'}, ...
                {'scalar','integer','positive','<=',numel(cache.cA)},mfilename,'index');
            ell=cache.ellA(index); previous=cache.cA(index);
        case 'D'
            ell=cache.ellD; previous=cache.cD;
        otherwise
            error('predict_curvature:Block','Block must be A or D.');
    end
    if isfinite(ell) && ell>=0
        guess=ell; origin='direction';
    elseif isfinite(previous) && previous>0
        guess=previous; origin='previous';
    else
        guess=firstGuess; origin='first';
    end
    cInit=min(cCap,max(cFloor,guess));
end
