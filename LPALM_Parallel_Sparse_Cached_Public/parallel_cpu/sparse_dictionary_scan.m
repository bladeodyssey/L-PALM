function [out,state,Qcache]=sparse_dictionary_scan(state,B,mode,deltaD,cacheArg)
% Stream active placements with the original imagewise overlap accumulation.
% Energy mode optionally retains a prefix of image increments in a bounded
% FP64 matrix. Commit reuses those exact increments and recomputes the rest.
    if nargin<5,cacheArg=[];end
    g=state.geom; n=g.n; M=size(state.D,2);
    B=max(1,min(double(B),floor(262144/max(n,M))));
    J=numel(state.A); Qcache=[]; nCached=0;
    if strcmp(mode,'gradient'),out=zeros(n,M);
    elseif strcmp(mode,'energy')
        out=0;
        if ~isempty(cacheArg)
            nCached=min(J,floor(cacheArg/(8*g.H*g.W)));
            if nCached>0,Qcache=zeros(g.H*g.W,nCached);end
        end
    elseif strcmp(mode,'commit')
        out=[];
        if ~isempty(cacheArg)
            assert(size(cacheArg,1)==g.H*g.W && size(cacheArg,2)<=J,'Invalid dictionary increment cache.');
            nCached=size(cacheArg,2);
        end
    else,error('Unknown dictionary scan mode.');end
    for j=1:J
        if strcmp(mode,'commit') && j<=nCached
            state.r{j}=state.r{j}-reshape(cacheArg(:,j),g.H,g.W);
            continue;
        end
        A=state.A{j}; ids=find(any(A,1)); ids=ids(:).';
        if strcmp(mode,'gradient'),Gj=zeros(n,M);else,Q=zeros(g.H,g.W);end
        for first=1:B:numel(ids)
            pos=ids(first:min(first+B-1,numel(ids))); C=A(:,pos);
            [mask,pixels]=sparse_needle_indices(g,pos);
            if strcmp(mode,'gradient')
                patches=zeros(n,numel(pos)); patches(mask)=state.r{j}(pixels);
                Gj=Gj-full(patches*C.');
            else
                S=full(deltaD*C); v=S(mask);
                Q(:)=Q(:)+accumarray(pixels,v(:),[g.H*g.W,1],@sum,0);
            end
        end
        if strcmp(mode,'gradient'),out=out+Gj;
        elseif strcmp(mode,'energy')
            out=out+sum(Q(:).^2);
            if j<=nCached,Qcache(:,j)=Q(:);end
        else,state.r{j}=state.r{j}-Q;end
    end
end
