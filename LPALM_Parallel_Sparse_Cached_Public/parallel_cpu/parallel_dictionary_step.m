function [state,trial,cacheStats] = parallel_dictionary_step(state, params)
%PARALLEL_DICTIONARY_STEP Stream active coefficients and globally reduce the dictionary step.
%   [STATE,TRIAL] = PARALLEL_DICTIONARY_STEP(STATE,PARAMS)
%   Run after every coefficient-layer update (all layers, newest A and r).
%   Each trial freezes A,r,G and uses
%       V=D-G/c,  Dplus=Pi_sphere(V),  DeltaD=Dplus-D,
%       Q_j=sum_i B_{j,i} DeltaD alpha_{j,i},
%       q=sum_j ||Q_j||_F^2,
%       m=(c/2)*sum_m (1+rho_m)*||Delta d_m||_2^2.
%   Accept iff q <= 2*m-sigmaD*||DeltaD||_F^2.
%   ONLY accepted candidates change state.D and state.r; coefficients do
%   not change. Candidate Q requires a globally overlapping INCREMENTAL
%   synthesis; do not sum per-slice squared norms, or resynthesize Dplus*A.
%
%   Optional PARAMS fields:
%     sigmaD, cminD  : strictly positive. If omitted on FIRST dictionary
%        step, initialized from LDavg. Fixed values
%        are persisted in state.curvature.sigmaD/cminD. Later explicit
%        values must match the fixed values, rather than quietly change
%        the sufficient-decrease constants each iteration.
%     tauD       : backtrack multiplier > 1 (default 2).
%     zeta       : directional curvature reliability (default 1e-12).
%     batchSize  : active needle positions per global increment (1024 in the public driver).
%     cacheBytes : per-worker logical budget for exact Q_j increments (0 disables).
%     Streams active placements using the shared geometry.
%     maxTrials  : trial budget; default at least 80 and sufficient for cap.
%
    assert(isstruct(state) && isscalar(state) && isfield(state,'D') ...
        && isfield(state,'A') && isfield(state,'r') ...
        && isfield(state,'geom') && isfield(state,'curvature') ...
        && isfield(state,'stats'), ...
        'update_dictionary:State','Invalid L-PALM state.');
    if nargin<2 || isempty(params)
        params=struct();
    end
    assert(isstruct(params) && isscalar(params), ...
        'update_dictionary:Params','PARAMS must be a scalar struct.');
    if ~isfield(params,'cacheBytes') || isempty(params.cacheBytes),params.cacheBytes=0;end
    if ~isfield(params,'tauD') || isempty(params.tauD)
        params.tauD=2;
    end
    if ~isfield(params,'zeta') || isempty(params.zeta)
        params.zeta=1e-12;
    end
    if ~isfield(params,'batchSize') || isempty(params.batchSize)
        params.batchSize=256;
    end
    validateattributes(params.tauD,{'double'}, ...
        {'scalar','real','finite','>',1},mfilename,'params.tauD');
    validateattributes(params.zeta,{'double'}, ...
        {'scalar','real','finite','nonnegative'},mfilename,'params.zeta');
    validateattributes(params.batchSize,{'numeric'}, ...
        {'scalar','integer','positive','finite'},mfilename,'params.batchSize');

    % The descent margins and curvature floors must be fixed after their
    % first establishment, even if A changes on subsequent outer iterations.
    if isfield(state.curvature,'sigmaD') && isfield(state.curvature,'cminD')
        sigmaFixed=state.curvature.sigmaD;
        floorFixed=state.curvature.cminD;
        if isfield(params,'sigmaD') && ~isempty(params.sigmaD)
            validateattributes(params.sigmaD,{'double'}, ...
                {'scalar','real','finite','positive'},mfilename,'params.sigmaD');
            assert(params.sigmaD==sigmaFixed,'update_dictionary:ChangedSigma', ...
                'sigmaD must stay fixed across dictionary iterations.');
        end
        if isfield(params,'cminD') && ~isempty(params.cminD)
            validateattributes(params.cminD,{'double'}, ...
                {'scalar','real','finite','positive'},mfilename,'params.cminD');
            assert(params.cminD==floorFixed,'update_dictionary:ChangedFloor', ...
                'cminD must stay fixed across dictionary iterations.');
        end
        params.sigmaD=sigmaFixed;
        params.cminD=floorFixed;
    end
    bounds=curvature_bounds(state,params,'D');
    globalStats=spmdPlus(full([bounds.EA,bounds.LDavg]));
    bounds.EA=globalStats(1);
    bounds.LDavg=globalStats(2);
    if ~isfield(params,'sigmaD') || isempty(params.sigmaD)
        bounds.sigmaD=1e-4*max(1,bounds.LDavg);
    end
    if ~isfield(params,'cminD') || isempty(params.cminD)
        bounds.cminD=1e-8*max(1,bounds.LDavg);
    end
    sigma=bounds.sigmaD;
    cFloor=bounds.cminD;
    cCap=max(cFloor,size(state.D,1)*bounds.EA+sigma);
    assert(isfinite(cCap) && cCap>=cFloor,'update_dictionary:Cap', ...
        'Certified curvature upper bound is invalid or overflows FP64.');
    if ~isfield(params,'maxTrials') || isempty(params.maxTrials)
        estimated=2+ceil(max(0,log(cCap)-log(cFloor))/log(params.tauD));
        params.maxTrials=max(80,estimated);
    end
    validateattributes(params.maxTrials,{'numeric'}, ...
        {'scalar','integer','positive','finite'},mfilename,'params.maxTrials');

    c=predict_curvature(state.curvature,'D',[], ...
        cFloor,cCap,bounds.LDavg);
    D=state.D;
    [n,M]=size(D);
    J=numel(state.A);
    assert(J==numel(state.r), 'update_dictionary:ImageCount','A and r must agree.');
    G=spmdPlus(sparse_dictionary_scan(state,params.batchSize,'gradient',[]));
    assert(isequal(size(G),[n,M]) && all(isfinite(G(:))), ...
        'update_dictionary:Gradient','Invalid dictionary gradient.');

    cacheStats=[0,0,0]; % reused images, eligible images, peak retained bytes
    oldObjective=state.stats.objective;
    zeroGradCols=all(G==0,1); % EXACT zero, not an arbitrary tolerance.
    if all(zeroGradCols)
        % Exact fixed-D stationary block: skip the expensive global Q scan.
        trial=0; % no candidate required for exactly zero gradient
        state.curvature.cD=c;
        state.curvature.ellD=NaN;
        state.curvature.sigmaD=sigma;
        state.curvature.cminD=cFloor;
        return;
    end

    accepted=false;
    Qcache=[];
    for trial=1:params.maxTrials
        if spmdIndex==1
            V=D-G/c;
            [Dnext,rho]=project_unit_sphere(V,D,zeroGradCols);
            candidate=spmdBroadcast(1,[Dnext;rho]);
        else
            candidate=spmdBroadcast(1);
        end
        Dnext=candidate(1:n,:); rho=candidate(n+1,:);
        deltaD=Dnext-D;
        atomStepSq=sum(deltaD.^2,1);
        stepSq=sum(atomStepSq);
        if stepSq==0
            q=0; m=0;
            accepted=true;
            break;
        end
        % Stable exact sphere-prox descent identity.
        m=0.5*c*sum((1+rho).*atomStepSq);
        % All layers overlap in the dictionary increment. Accumulate Q_j
        % over ALL positions *before* taking each image's squared norm.
        [q,~,Qcache]=sparse_dictionary_scan(state,params.batchSize,'energy',deltaD,params.cacheBytes);
        cacheStats(3)=max(cacheStats(3),8*numel(Qcache));
        q=spmdPlus(q);
        if q<=2*m-sigma*stepSq
            accepted=true;
            break;
        end
        clear Qcache; Qcache=[]; % discard rejected increments
        if c>=cCap
            error('update_dictionary:PrecisionLimit', ...
                ['Certified curvature cap reached without composite ', ...
                 'sufficient decrease; inspect residual, operators and FP64.']);
        end
        cNew=min(params.tauD*c,cCap);
        if ~isfinite(cNew) || cNew<=c
            error('update_dictionary:StalledBacktrack', ...
                'Backtracking curvature could not increase.');
        end
        c=cNew;
    end
    if ~accepted
        error('update_dictionary:Budget', ...
            'Backtracking exceeded maxTrials: no state changes committed.');
    end

    % Commit atomically AFTER success; refused candidates never alter D/r/A.
    if stepSq>0
        state.D=Dnext;
        [~,state]=sparse_dictionary_scan(state,params.batchSize,'commit',deltaD,Qcache);
        cacheStats(1:2)=[size(Qcache,2),J];
    end
    state.curvature.cD=c;
    if stepSq>params.zeta*max(1,sum(D(:).^2))
        state.curvature.ellD=q/stepSq;
    else
        state.curvature.ellD=NaN;
    end
    state.curvature.sigmaD=sigma;
    state.curvature.cminD=cFloor;
    % Identity: fidelity_new-fidelity_old = -m + q/2.
    % Reuse exact trial statistics and any cached Q_j; never resynthesize Dnext*A.
    state.stats.objective=oldObjective-m+0.5*q;
end

