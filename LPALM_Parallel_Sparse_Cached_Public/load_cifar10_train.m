function [X,meta] = load_cifar10_train(dataDir,numImages,seed,preprocessing)
%LOAD_CIFAR10_TRAIN Balanced nested sampling of CIFAR-10 MATLAB training data.
% Each class contributes N/10 samples. Same seed gives nested subsets.
% Only training batches 1--5 are read. Never reads test_batch.mat.
    root=fileparts(mfilename('fullpath'));
    addpath(fullfile(root,'core'));
    if nargin<4 || isempty(preprocessing),preprocessing='local_cn';end
    validateattributes(numImages,{'numeric'},{'scalar','integer','positive','finite'});
    validateattributes(seed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-1});
    assert(mod(numImages,10)==0 && numImages<=50000, ...
        'load_cifar10_train:Count','numImages must be a multiple of 10, <= 50000.');
    dataDir=char(dataDir);
    if exist(fullfile(dataDir,'data_batch_1.mat'),'file')~=2
        dataDir=fullfile(dataDir,'cifar-10-batches-mat');
    end
    files=cell(1,5); labels=cell(1,5); counts=zeros(1,5);
    for b=1:5
        files{b}=fullfile(dataDir,sprintf('data_batch_%d.mat',b));
        assert(exist(files{b},'file')==2,'load_cifar10_train:Missing', ...
            'Missing %s. Download/extract the official CIFAR-10 MATLAB archive.',files{b});
        s=load(files{b},'labels');
        assert(isfield(s,'labels'),'load_cifar10_train:Labels','Missing labels in %s',files{b});
        labels{b}=double(s.labels(:)); counts(b)=numel(labels{b});
        assert(all(isfinite(labels{b}) & labels{b}==floor(labels{b}) & labels{b}>=0 & labels{b}<=9), ...
            'load_cifar10_train:Labels','Expected integer labels 0--9.');
    end
    allLabels=vertcat(labels{:});
    nEach=numImages/10;
    stream=RandStream('mt19937ar','Seed',seed);
    picked=zeros(10,nEach);
    for c=0:9
        ids=find(allLabels==c);
        assert(numel(ids)>=nEach,'load_cifar10_train:ClassCount','Insufficient examples of class %d.',c);
        % Generate the FULL permutation regardless of requested N: nesting.
        perm=randperm(stream,numel(ids));
        picked(c+1,:)=reshape(ids(perm(1:nEach)),1,[]);
    end
    selected=picked(:); % each consecutive 10 contains one example per class
    ends=cumsum(counts); starts=[0 ends(1:end-1)];
    raw=cell(1,numImages);
    for b=1:5
        pos=find(selected>starts(b) & selected<=ends(b));
        if isempty(pos),continue;end
        s=load(files{b},'data');
        assert(isfield(s,'data') && isa(s.data,'uint8') && ...
            isequal(size(s.data),[counts(b),3072]), ...
            'load_cifar10_train:Data','Expected N-by-3072 uint8 data in %s.',files{b});
        rows=selected(pos)-starts(b);
        for k=1:numel(pos)
            v=double(s.data(rows(k),:))/255;
            % CIFAR stores row-major pixels, separately for R/G/B.
            R=reshape(v(1:1024),32,32).';
            G=reshape(v(1025:2048),32,32).';
            B=reshape(v(2049:3072),32,32).';
            raw{pos(k)}=0.2989*R+0.5870*G+0.1140*B;
        end
        clear s;
    end
    % Original preprocessing arithmetic (numeric images already scaled).
    [X,preMeta]=preprocess_fixed_images(raw,preprocessing);
    meta=struct('dataset','cifar10','split','train','dataDirectory',dataDir, ...
        'selectedIndices',selected,'labels',allLabels(selected), ...
        'classCounts',accumarray(allLabels(selected)+1,1,[10 1]), ...
        'dataSeed',seed,'numImages',numImages,'imageSize',[32 32], ...
        'preprocessing',preMeta.preprocessing,'zeroMean',true, ...
        'normalizationDescription',preMeta.normalizationDescription, ...
        'grayWeights',[0.2989 0.5870 0.1140]);
end
