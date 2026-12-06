function m=cifar_sparse_memory_estimate(J,atomSize,M,density,P,batchSize,cacheAMiB,cacheDMiB)
%CIFAR_SPARSE_MEMORY_ESTIMATE Logical array estimates (not RSS predictions).
% density = fraction in [0,1], e.g. .00122 means .122 percent.
    if nargin<4||isempty(density),density=.01;end
    if nargin<5||isempty(P),P=2;end
    if nargin<6||isempty(batchSize),batchSize=1024;end
    if nargin<7||isempty(cacheAMiB),cacheAMiB=32;end
    if nargin<8||isempty(cacheDMiB),cacheDMiB=64;end
    validateattributes(cacheAMiB,{'numeric'},{'scalar','real','finite','nonnegative'});
    validateattributes(cacheDMiB,{'numeric'},{'scalar','real','finite','nonnegative'});
    validateattributes(density,{'numeric'},{'scalar','real','finite','>=',0,'<=',1});
    validateattributes(J,{'numeric'},{'scalar','integer','positive','finite'});
    validateattributes(M,{'numeric'},{'scalar','integer','positive','finite'});
    validateattributes(P,{'numeric'},{'scalar','integer','positive','<=',J});
    validateattributes(batchSize,{'numeric'},{'scalar','integer','positive','finite'});
    validateattributes(atomSize,{'numeric'},{'vector','numel',2,'integer','positive','finite'});
    n=prod(atomSize); K=prod(32+double(atomSize)-1);
    m=struct('numImages',J,'needlesPerImage',K,'layers',n, ...
        'totalCoefficients',double(J)*M*K, ...
        'denseCoefficientBytes',8*double(J)*M*K, ...
        'imageResidualBytes',16*double(J)*32*32);
    m.estimatedDensity=density;
    m.sparseCoefficientEstimatedBytes=16*J*max(1,ceil(density*M*K))+8*J*(K+1);
    B=max(1,min([batchSize,1024,floor(262144/max(n,M))]));
    % Rough simultaneous dense buffer allowance; sparse insertions, headers,
    % allocator, worker MATLAB runtime and temporary copies are excluded.
    m.batchCols=B;
    m.workBufferAllowanceBytes=8*P*B*(8*M+8*n);
    m.cacheReservedBytes=P*max(floor(double(cacheAMiB)*2^20),floor(double(cacheDMiB)*2^20));
    assert(isfinite(m.cacheReservedBytes),'Cache reserve overflows.');
    m.sparseEstimatedBytes=m.sparseCoefficientEstimatedBytes+m.imageResidualBytes+m.workBufferAllowanceBytes+m.cacheReservedBytes;
end
