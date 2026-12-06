function bounds = curvature_bounds(state, params, mode)
%CURVATURE_BOUNDS Certified analytical curvature caps for PALM-CDL blocks.
%   B = CURVATURE_BOUNDS(STATE,PARAMS,'A') computes
%      LA = ||D||_2^2, CA=max(cminA,LA+sigmaA).
%   B = CURVATURE_BOUNDS(STATE,PARAMS,'D') computes
%      EA=sum_j ||A{j}||_F^2, LDcap=n*EA,
%      LDavg=sum_j sum_i nu(j,i)*||alpha(j,i)||^2/(n*M),
%      CD=max(cminD, LDcap+sigmaD).
%   MODE='both' computes both; default='both'.
%
%   If PARAMS.sigmaD/cminD are omitted, D-mode suggests 1e-4/1e-8
%   times max(1,LDavg), respectively. Persist those values after the
%   FIRST coefficient sweep: do NOT rescale them every PALM iteration.
%   BB1 predicted curvature is *not* a certified cap.
    if nargin<3 || isempty(mode)
        mode='both';
    end
    assert(ischar(mode) || (isstring(mode) && isscalar(mode)), ...
        'curvature_bounds:Mode','mode must be A, D, or both.');
    mode = lower(char(mode));
    assert(any(strcmp(mode,{'a','d','both'})), ...
        'curvature_bounds:Mode','mode must be A, D, or both.');
    assert(isstruct(state) && isscalar(state) && isfield(state,'D') ...
        && isfield(state,'A') && isfield(state,'geom'), ...
        'curvature_bounds:State','Invalid batch-1 state.');
    assert(isstruct(params) && isscalar(params), ...
        'curvature_bounds:Params','params must be a scalar struct.');
    bounds=struct('LA',NaN,'CA',NaN,'EA',NaN,'LDcap',NaN, ...
        'LDavg',NaN,'CD',NaN,'sigmaD',NaN,'cminD',NaN);
    if any(strcmp(mode,{'a','both'}))
        local_positive(params,'sigmaA');
        local_positive(params,'cminA');
        % A SMALL matrix spectral norm is computed ONCE per fixed-D sweep.
        bounds.LA = norm(state.D,2)^2;
        bounds.CA = max(params.cminA, bounds.LA+params.sigmaA);
    end
    if any(strcmp(mode,{'d','both'}))
        n=size(state.D,1); M=size(state.D,2);
        E=0; traceH=0;
        for j=1:numel(state.A)
            Aj=state.A{j}; g=state.geom;
            assert(size(Aj,1)==M && size(Aj,2)==g.K && g.n==n, ...
                'curvature_bounds:Shape','Inconsistent A, D and geometry.');
            colE=sum(Aj.^2,1);
            E=E+sum(colE);
            traceH=traceH+sum(g.nu(:).'.*colE);
        end
        bounds.EA=E;
        bounds.LDcap=n*E;
        bounds.LDavg=traceH/(n*M);
        dictionaryScale=max(1,bounds.LDavg);
        if isfield(params,'sigmaD') && ~isempty(params.sigmaD)
            local_positive(params,'sigmaD');
            bounds.sigmaD=params.sigmaD;
        else
            bounds.sigmaD=1e-4*dictionaryScale;
        end
        if isfield(params,'cminD') && ~isempty(params.cminD)
            local_positive(params,'cminD');
            bounds.cminD=params.cminD;
        else
            bounds.cminD=1e-8*dictionaryScale;
        end
        bounds.CD=max(bounds.cminD,bounds.LDcap+bounds.sigmaD);
    end
end
function local_positive(p, field)
    assert(isfield(p,field), 'curvature_bounds:MissingField', ...
        'Missing required params.%s.',field);
    validateattributes(p.(field), {'double'}, ...
        {'scalar','real','finite','positive'},mfilename,['params.',field]);
end
