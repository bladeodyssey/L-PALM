function [result,parts] = palm_cdl_parallel_sparse(X,D0,opts)
%PALM_CDL_PARALLEL_SPARSE Synchronous full-batch L-PALM via communicating job.
% [result,parts] optionally returns a cell of worker-local states (debug only).
% Keep only result for real runs. No pool required.
% X: H-by-W-by-J real double stack or cell of equally sized 2-D double images.
% D0: unit-norm columns, prod(opts.atomSize)-by-M. opts.lambda > 0.
% One shared geometry, signed L1, fixed full-batch sweeps, sparse A only.
% Images are already preprocessed; the solver never rescales or resizes them.
    root=fileparts(mfilename('fullpath'));
    dirs={'core','stepsize','proximal','diagnostics','parallel_cpu'};
    for i=1:numel(dirs),addpath(fullfile(root,dirs{i}));end
    assert(nargin==3 && isstruct(opts) && isscalar(opts),'Expected scalar opts struct.');
    assert(isfield(opts,'atomSize') && isfield(opts,'lambda'),'opts.atomSize and opts.lambda are required.');
    defaults=struct('workers',2,'workerThreads',1,'maxIter',300,'logEvery',50, ...
        'chunkSize',128,'batchSize',1024,'tauA',2,'tauD',2,'zeta',1e-12, ...
        'verbose',true,'dataRange',[],'cacheAMiB',32,'cacheDMiB',64);
    names=fieldnames(defaults);
    for i=1:numel(names)
        name=names{i};if ~isfield(opts,name)||isempty(opts.(name)),opts.(name)=defaults.(name);end
    end
    for name={'workers','workerThreads','maxIter','logEvery','chunkSize','batchSize'}
        validateattributes(opts.(name{1}),{'numeric'},{'scalar','integer','finite','positive'});
    end
    for name={'tauA','tauD'}
        validateattributes(opts.(name{1}),{'double'},{'scalar','real','finite','>',1});
    end
    for name={'cacheAMiB','cacheDMiB'}
        validateattributes(opts.(name{1}),{'numeric'},{'scalar','real','finite','nonnegative'});
    end
    opts.cacheABytes=floor(double(opts.cacheAMiB)*2^20);
    opts.cacheDBytes=floor(double(opts.cacheDMiB)*2^20);
    assert(all(isfinite([opts.cacheABytes,opts.cacheDBytes])),'Cache capacity overflows.');
    validateattributes(opts.zeta,{'double'},{'scalar','real','finite','nonnegative'});
    validateattributes(opts.lambda,{'double'},{'scalar','real','finite','positive'});
    if isfield(opts,'maxTrials')&&~isempty(opts.maxTrials)
        validateattributes(opts.maxTrials,{'numeric'},{'scalar','integer','positive','finite'});
    end
    assert(~isfield(opts,'A0')||isempty(opts.A0),'palm_cdl_parallel_sparse:A0', ...
        'This runner supports zero coefficient initialization only.');
    [X,imageSize]=validate_fixed_images(X);
    opts.geometry=build_slice_geometry(imageSize,opts.atomSize);
    validateattributes(D0,{'double'},{'2d','real','finite','nonempty','nonsparse'});
    assert(size(D0,1)==opts.geometry.n,'Dictionary rows must equal prod(opts.atomSize).');
    assert(all(abs(sqrt(sum(D0.^2,1))-1)<=1e-10),'D0 atoms must have unit norm.');
    if ~isempty(opts.dataRange)
        validateattributes(opts.dataRange,{'numeric'},{'scalar','real','finite','positive'});
    end
    assert(~verLessThan('matlab','9.13'),'MATLAB R2022b or newer is required.');
    assert(license('test','Distrib_Computing_Toolbox'),'Parallel Computing Toolbox required.');
    J=numel(X); P=opts.workers;
    assert(P<=J,'Worker count cannot exceed image count.');
    assert(~isfield(opts,'storage')||strcmp(opts.storage,'sparse'),'Only sparse storage is supported.');
    opts.storage='sparse';
    if ~isfield(opts,'clusterProfile')||isempty(opts.clusterProfile),opts.clusterProfile='Processes';end
    if ~isfield(opts,'maxKnownGiB')||isempty(opts.maxKnownGiB),opts.maxKnownGiB=8;end
    validateattributes(opts.maxKnownGiB,{'numeric'},{'scalar','real','positive'});
    % A and D caches have separate lifetimes; reserve the larger budget.
    opts.cacheReservedBytes=P*max(opts.cacheABytes,opts.cacheDBytes);
    assert((16*J*prod(imageSize)+8*J*(opts.geometry.K+1)+16*J+opts.cacheReservedBytes)/2^30<=opts.maxKnownGiB, ...
        'Initial coefficient/image payload exceeds maxKnownGiB.');
    keepState=nargout>1;
    % Local communicating job, no parallel pool or spmd language block.
    % Stage only image shards on the shared local filesystem. Each task loads
    % only its own shard; never sends the full dataset to all workers.
    totalClock=tic;
    edges=floor((0:P)*J/P);
    tmp=tempname; mkdir(tmp);
    cleanupTmp=onCleanup(@()cleanup_tmp(tmp)); %#ok<NASGU>
    for w=1:P
        images=X(edges(w)+1:edges(w+1)); %#ok<NASGU>
        save(fullfile(tmp,sprintf('shard_%d.mat',w)),'images');
    end
    clear images;
    stagingSeconds=toc(totalClock);
    cluster=parcluster(opts.clusterProfile);
    assert(isa(cluster,'parallel.cluster.Local'),'This implementation uses a local shared filesystem; use a local process cluster.');
    assert(P<=cluster.NumWorkers,'Requested workers exceed cluster profile capacity.');
    job=createCommunicatingJob(cluster,'Type','SPMD');
    job.NumWorkersRange=[P P];
    cleanupJob=onCleanup(@()cleanup_job(job)); %#ok<NASGU>
    job.AdditionalPaths=[{root},cellfun(@(d)fullfile(root,d),dirs,'UniformOutput',false)];
    createTask(job,@parallel_job_task,1,{tmp,D0,opts,keepState},'CaptureDiary',true);
    if opts.verbose,fprintf('Submitting %s communicating job: %d workers (iteration history collected at finish).\n',opts.storage,P);end
    submit(job);wait(job);
    out=fetchOutputs(job);
    assert(iscell(out)&&numel(out)==P,'Expected one output per worker.');
    result=[]; parts=cell(1,P); records=cell(1,P);
    for w=1:P
        v=out{w}; records{v.workerIndex}=v.result;
        if keepState,parts{v.workerIndex}=v.state;end
    end
    assert(all(~cellfun(@isempty,records)),'Missing worker results.');
    result=records{1};
    result.workerImageCounts=zeros(1,P);
    result.workerPeakBytes=zeros(1,P);
    result.workerThreads=zeros(1,P);
    result.workerPeakSources=cell(1,P);
    result.workerCacheCounts=zeros(P,4);
    result.workerCachePeakBytes=zeros(P,2);
    for w=1:P
        v=records{w};
        assert(isequaln(v.D,result.D)&&isequaln(v.history.objective,result.history.objective), ...
            'Worker dictionary or global objective replicas differ.');
        result.workerImageCounts(w)=v.localImages;
        result.workerPeakBytes(w)=v.workerPeakBytes;
        result.workerThreads(w)=v.threads;
        result.workerPeakSources{w}=v.peakSource;
        result.workerCacheCounts(w,:)=v.localCacheCounts;
        result.workerCachePeakBytes(w,:)=v.localCachePeakBytes;
    end
    assert(sum(result.workerImageCounts)==J);
    counts=sum(result.workerCacheCounts,1);
    result.cache=struct('coefficientReusedColumns',counts(1), ...
        'coefficientEligibleColumns',counts(2),'dictionaryReusedImages',counts(3), ...
        'dictionaryEligibleImages',counts(4), ...
        'coefficientReuseFraction',counts(1)/max(1,counts(2)), ...
        'dictionaryReuseFraction',counts(3)/max(1,counts(4)), ...
        'maxWorkerCoefficientCacheBytes',max(result.workerCachePeakBytes(:,1)), ...
        'maxWorkerDictionaryCacheBytes',max(result.workerCachePeakBytes(:,2)), ...
        'coefficientLimitBytesPerWorker',opts.cacheABytes, ...
        'dictionaryLimitBytesPerWorker',opts.cacheDBytes, ...
        'reservedBytes',opts.cacheReservedBytes);
    result.partitionEdges=edges;
    result.imageSize=imageSize;
    result.atomSize=[opts.geometry.h opts.geometry.w];
    result.seconds=toc(totalClock); % includes staging, startup, job and fetch
    result.stagingSeconds=stagingSeconds;
    result.jobOverheadSeconds=max(0,result.seconds-result.workerSeconds);
    if ~keepState,parts=[];end
    clear cleanupJob; clear cleanupTmp;
end

function cleanup_job(job)
    try
        if ~any(strcmp(job.State,{'finished','failed'})),cancel(job);end
    catch
    end
    try,delete(job);catch,end
end

function cleanup_tmp(tmp)
    try,if exist(tmp,'dir'),rmdir(tmp,'s');end;catch,end
end
