function [state,trial,cacheStats]=parallel_sparse_coefficient_layer(state,s,params)
% Bounded trial cache. Persistent A remains sparse. Rejected trials do not
% change A/r. Uncached batches are recomputed from disjoint old footprints.
    if ~isfield(params,'cacheBytes')||isempty(params.cacheBytes),params.cacheBytes=0;end
    D=state.D; g=state.geom; ids=g.layers{s}; J=numel(state.A);
    c=predict_curvature(state.curvature,'A',s,params.cminA,params.CA,params.LA);
    maxCols=max(1,min([double(params.batchSize),1024,floor(262144/max(g.n,size(D,2)))]));
    chunk=min(double(params.chunkSize),maxCols);
    oldObjective=state.stats.objective;
    cacheStats=[0,0,0]; % reused columns, eligible columns, peak retained bytes
    for trial=1:params.maxTrials
        [state,local,cache,bytes,cachedCols]=layer_pass(state,ids,c,chunk,maxCols,false,{},params.cacheBytes);
        cacheStats(3)=max(cacheStats(3),bytes);
        totals=spmdPlus(local); % q,m,stepSq,oldBlockSq
        q=totals(1);m=totals(2);e=totals(3);
        if e==0 || q<=2*m-params.sigmaA*e
            if e>0
                % Reuse the cached prefix; recompute only the remaining batches.
                [state,~]=layer_pass(state,ids,c,chunk,maxCols,true,cache,0);
                cacheStats(1:2)=[cachedCols,J*numel(ids)];
            end
            state.curvature.cA(s)=c;
            if e>params.zeta*max(1,totals(4)),state.curvature.ellA(s)=q/e;
            else,state.curvature.ellA(s)=NaN;end
            state.stats.objective=oldObjective-m+0.5*q;
            return;
        end
        clear cache; % discard rejected candidates before allocating next trial
        next=min(params.tauA*c,params.CA);
        assert(isfinite(next)&&next>c,'Sparse coefficient backtracking reached certified cap.');
        c=next;
    end
    error('Sparse coefficient backtracking exceeded maxTrials.');
end

function [state,totals,cacheOut,bytes,cachedCols]=layer_pass(state,ids,c,chunk,maxCols,commit,cacheIn,limit)
    D=state.D; g=state.geom; M=size(D,2); J=numel(state.A);
    lambda=state.lambda; threshold=lambda/c;
    assert(isfinite(threshold)&&threshold>=0,'Invalid threshold.');
    totals=zeros(1,4); cacheOut={}; bytes=0; cachedCols=0;
    % Only a prefix of complete batches is cached. A small per-record
    % allowance is included; it is not a bound on MATLAB allocator/RSS.
    caching=~commit && limit>0; batch=0;
    for start=1:chunk:numel(ids)
        pos=ids(start:min(start+chunk-1,numel(ids))); L=numel(pos);
        [mask,pixels]=sparse_needle_indices(g,pos);
        imgsPerBatch=max(1,floor(maxCols/L));
        for first=1:imgsPerBatch:J
            jj=first:min(first+imgsPerBatch-1,J); B=numel(jj); batch=batch+1;
            if commit && batch<=numel(cacheIn)
                rec=cacheIn{batch};
                if ~rec.zero
                    slices=zeros(g.n,L*B);
                    slices(:,rec.changed)=rec.packed;
                    for b=1:B
                        j=jj(b); cols=(b-1)*L+(1:L);
                        if any(rec.changed(cols))
                            v=slices(:,cols); v=v(mask);
                            state.A{j}(:,pos)=sparse(rec.anew(:,cols));
                            state.r{j}(pixels)=state.r{j}(pixels)-v(:);
                        end
                    end
                end
                continue;
            end
            patch=zeros(g.n,L*B); a=zeros(M,L*B);
            for b=1:B
                j=jj(b); cols=(b-1)*L+(1:L);
                p=zeros(g.n,L); p(mask)=state.r{j}(pixels);
                patch(:,cols)=p; a(:,cols)=full(state.A{j}(:,pos));
            end
            grad=-D.'*patch;
            x=a-grad/c;
            assert(all(isfinite(x(:))),'Nonfinite sparse trial.');
            anew=soft_threshold(x,threshold); delta=anew-a;
            e=sum(delta(:).^2); q=0;
            if e==0
                totals(4)=totals(4)+sum(a(:).^2);
                if caching
                    if bytes+256<=limit
                        cacheOut{end+1}=struct('zero',true); %#ok<AGROW>
                        bytes=bytes+256; cachedCols=cachedCols+L*B;
                    else,caching=false;end
                end
                continue;
            end
            % Stable convex proximal gap for the signed L1 penalty.
            ix=find(a); old=a(ix); xi=-(grad(ix)+c*delta(ix))/lambda;
            active=anew(ix)~=0; vals=anew(ix); xi(active)=sign(vals(active));
            gap=abs(old)-xi.*old;
            if ~isempty(old)
                assert(all(isfinite(gap))&&all(gap>=-64*eps(max(1,max(abs(old))))),'Invalid proximal gap.');
            end
            m=c*e+lambda*sum(max(gap,0));
            if numel(delta)>=512 && nnz(delta)<=0.05*numel(delta)
                slices=full(D*sparse(delta));
            else
                slices=D*delta;
            end
            for b=1:B
                cols=(b-1)*L+(1:L); v=slices(:,cols); v=v(mask);
                q=q+sum(v(:).^2);
            end
            assert(all(isfinite([q,m,e])),'Nonfinite trial energy.');
            totals=totals+[q,m,e,sum(a(:).^2)];
            if commit || caching
                changed=any(delta~=0,1);
            end
            if commit
                for b=1:B
                    j=jj(b); cols=(b-1)*L+(1:L);
                    if any(changed(cols))
                        v=slices(:,cols); v=v(mask);
                        state.A{j}(:,pos)=sparse(anew(:,cols));
                        state.r{j}(pixels)=state.r{j}(pixels)-v(:);
                    end
                end
            elseif caching
                % Store exact candidate values, not approximate/pruned ones.
                % Pack only changed increment columns (others are exactly zero).
                % Keep candidate sparse when its CSC payload is smaller.
                minBytes=256+numel(changed)+8*g.n*nnz(changed);
                if bytes+minBytes<=limit
                    if 16*nnz(anew)+8*(size(anew,2)+1)<8*numel(anew)
                        savedA=sparse(anew);
                        aBytes=16*nzmax(savedA)+8*(size(savedA,2)+1);
                    else
                        savedA=anew; aBytes=8*numel(savedA);
                    end
                    need=minBytes+aBytes;
                    if bytes+need<=limit
                        cacheOut{end+1}=struct('zero',false,'anew',savedA, ...
                            'packed',slices(:,changed),'changed',changed); %#ok<AGROW>
                        bytes=bytes+need; cachedCols=cachedCols+L*B;
                    else,caching=false;end
                    clear savedA;
                else,caching=false;end
            end
        end
    end
end

