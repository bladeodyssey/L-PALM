function [result,returnedState] = parallel_worker_solve(X,D0,opts,keepState)
% Worker-local data/state for the entire solve. Called only inside SPMD.
% During optimization state.stats.objective and curvature are GLOBAL replicas.
% No data/coefficients/residuals cross workers in the iteration loop.
    oldThreads=maxNumCompThreads(opts.workerThreads);
    restoreThreads=onCleanup(@()maxNumCompThreads(oldThreads)); %#ok<NASGU>
    spmdBarrier;
    solveClock=tic;
    state=initialize_cdl_state(X,D0,opts.geometry,opts);
    J=numel(X);
    globalJ=spmdPlus(J);
    state.stats.objective=spmdPlus(full(state.stats.objective));
    initialObjective=state.stats.objective;
    S=state.geom.numLayers;
    if spmdIndex==1
        scale=spmdBroadcast(1,max(1,norm(D0,2)^2));
    else
        scale=spmdBroadcast(1);
    end
    paramsA=struct('sigmaA',1e-4*scale,'cminA',1e-8*scale, ...
        'tauA',opts.tauA,'zeta',opts.zeta,'chunkSize',opts.chunkSize);
    paramsD=struct('tauD',opts.tauD,'zeta',opts.zeta,'batchSize',opts.batchSize);
    for name={'sigmaA','cminA'}
        k=name{1}; if isfield(opts,k)&&~isempty(opts.(k)),paramsA.(k)=opts.(k);end
        validateattributes(paramsA.(k),{'double'},{'scalar','real','finite','positive'});
    end
    for name={'sigmaD','cminD','maxTrials'}
        k=name{1}; if isfield(opts,k)&&~isempty(opts.(k)),paramsD.(k)=opts.(k);end
    end
    state.curvature.sigmaA=paramsA.sigmaA;
    state.curvature.cminA=paramsA.cminA;
    paramsA.batchSize=opts.batchSize;
    paramsA.cacheBytes=opts.cacheABytes; paramsD.cacheBytes=opts.cacheDBytes;
    cacheCounts=zeros(1,4); cachePeak=zeros(1,2);
    logPoints=unique([opts.logEvery:opts.logEvery:opts.maxIter,opts.maxIter]);
    nlog=numel(logPoints);
    history=struct('iteration',logPoints(:),'objective',zeros(nlog,1), ...
        'seconds',zeros(nlog,1),'wallSeconds',zeros(nlog,1), ...
        'initialIteration',0,'initialObjective',initialObjective, ...
        'coefficientTrials',zeros(nlog,1),'dictionaryTrials',zeros(nlog,1), ...
        'coefficientStorageBytes',zeros(nlog,1),'NNZ',zeros(nlog,1));
    ca=0; cd=0; nextLog=1; maxSweepBytes=0;
    spmdBarrier;
    setupSeconds=spmdReduce(@max,toc(solveClock));
    loopClock=tic;
    logClock=tic;
    for k=1:opts.maxIter
        % One canonical spectral norm, not P independent norms.
        if spmdIndex==1
            b=curvature_bounds(state,paramsA,'A');
            caps=spmdBroadcast(1,[b.LA,b.CA]);
        else
            caps=spmdBroadcast(1);
        end
        paramsA.LA=caps(1); paramsA.CA=caps(2);
        if isfield(opts,'maxTrials')&&~isempty(opts.maxTrials)
            paramsA.maxTrials=opts.maxTrials;
        else
            paramsA.maxTrials=max(80,2+ceil(max(0,log(paramsA.CA)-log(paramsA.cminA))/log(paramsA.tauA)));
        end
        for s=1:S
            [state,ntr,cs]=parallel_sparse_coefficient_layer(state,s,paramsA);
            cacheCounts(1:2)=cacheCounts(1:2)+cs(1:2);
            cachePeak(1)=max(cachePeak(1),cs(3));
            ca=ca+ntr;
        end
        % A capacity guard after each complete coefficient sweep; it is a
        % logical payload guard, not a peak-RSS limit.
        [localBytes,localNNZ]=coefficient_storage(state.A);
        storageTotals=spmdPlus([localBytes,localNNZ]);
        maxSweepBytes=max(maxSweepBytes,storageTotals(1));
        known=storageTotals(1)+16*globalJ*opts.geometry.H*opts.geometry.W+opts.cacheReservedBytes;
        assert(known/2^30<=opts.maxKnownGiB, ...
            'Sparse coefficient/image payload exceeds maxKnownGiB; stop safely.');
        [state,ntr,cs]=parallel_dictionary_step(state,paramsD);
        cacheCounts(3:4)=cacheCounts(3:4)+cs(1:2);
        cachePeak(2)=max(cachePeak(2),cs(3));
        cd=cd+ntr;
        state.iteration=k;
        if k==opts.maxIter
            % Only endpoint scan, using the maintained residual.
            localFinal=evaluate_final_metrics(state);
            nall=sum(cellfun(@numel,state.A));
            nn=round(localFinal.sparsity*nall);
            totals=spmdPlus(full([localFinal.fidelity,localFinal.penalty,nn,nall]));
            final=struct('fidelity',totals(1),'penalty',totals(2), ...
                'objective',totals(1)+totals(2),'sparsity',totals(3)/totals(4), ...
                'NNZ',totals(3),'numCoefficients',totals(4));
            objectiveDrift=state.stats.objective-final.objective;
            state.stats.objective=final.objective;
        end
        if k==logPoints(nextLog)
            spmdBarrier;
            history.objective(nextLog)=state.stats.objective;
            history.seconds(nextLog)=spmdReduce(@max,toc(logClock));
            history.wallSeconds(nextLog)=spmdReduce(@max,toc(loopClock));
            history.coefficientTrials(nextLog)=ca;
            history.dictionaryTrials(nextLog)=cd;
            history.coefficientStorageBytes(nextLog)=storageTotals(1);
            history.NNZ(nextLog)=storageTotals(2);
            if opts.verbose&&spmdIndex==1
                fprintf('Parallel PALM %4d | obj %.8f | %.3f s | %d workers\n', ...
                    k,state.stats.objective,history.seconds(nextLog),spmdSize);
            end
            nextLog=nextLog+1;
            logClock=tic;
        end
    end
    loopSeconds=spmdReduce(@max,toc(loopClock));
    % Weighted sums/counts, not a mean of worker means (unequal shards).
    qualityClock=tic;
    v=parallel_quality_sums(state,opts.dataRange);
    sums=spmdPlus([v.psnrSum,v.psnrCount,v.ssimSum,v.ssimCount]);
    quality=struct('psnr',NaN,'ssim',NaN);
    if sums(2)>0,quality.psnr=sums(1)/sums(2);end
    if sums(4)>0,quality.ssim=sums(3)/sums(4);end
    spmdBarrier;
    qualitySeconds=spmdReduce(@max,toc(qualityClock));
    workerSeconds=spmdReduce(@max,toc(solveClock));
    [peak,peakSource]=cifar_process_peak();
    result=struct('D',state.D,'history',history,'final',final,'quality',quality, ...
        'curvature',state.curvature,'numImages',globalJ,'localImages',J, ...
        'setupSeconds',setupSeconds,'loopSeconds',loopSeconds, ...
        'qualitySeconds',qualitySeconds,'workerSeconds',workerSeconds, ...
        'objectiveDrift',objectiveDrift,'workerPeakBytes',peak,'peakSource',peakSource, ...
        'threads',maxNumCompThreads(),'storage',opts.storage, ...
        'localCoefficientBytes',localBytes,'globalCoefficientBytes',storageTotals(1), ...
        'maxSweepCoefficientBytes',maxSweepBytes, ...
        'localCacheCounts',cacheCounts,'localCachePeakBytes',cachePeak);
    if keepState
        state.stats.globalObjective=state.stats.objective;
        state.stats.objective=localFinal.objective;
        returnedState=state;
    else
        returnedState=[];
    end
end

function [bytes,nn]=coefficient_storage(A)
% 64-bit MATLAB sparse CSC estimate using allocated capacity, not just nnz.
    bytes=0; nn=0;
    for j=1:numel(A)
        a=A{j};nn=nn+nnz(a);
        assert(issparse(a),'Persistent coefficients must be sparse.');
        bytes=bytes+16*nzmax(a)+8*(size(a,2)+1);
    end
end
