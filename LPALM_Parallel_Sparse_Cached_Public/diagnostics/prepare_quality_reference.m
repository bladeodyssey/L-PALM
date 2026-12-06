function plan=prepare_quality_reference(images,dataRange)
%PREPARE_QUALITY_REFERENCE Prepare reference statistics once for FINAL PSNR/SSIM.
%   Reflect-101 boundary rule and 11x11 Gaussian sigma=1.5 match the
%   original reconstruction_ssim implementation on all image sizes.
%   This function is called only after all outer iterations finish.
    J=numel(images);
    if nargin<2 || isempty(dataRange)
        ranges=nan(1,J);
    else
        ranges=double(dataRange(:).');
        assert((isscalar(ranges) || numel(ranges)==J) && ...
            all(isfinite(ranges)) && all(ranges>0), ...
            'prepare_quality_reference:Range','Invalid PSNR/SSIM data range.');
        if isscalar(ranges),ranges=repmat(ranges,1,J);end
    end
    plan=cell(1,J);
    for j=1:J
        x=images{j};
        if isnan(ranges(j))
            L=max(x(:))-min(x(:));
        else
            L=ranges(j);
        end
        sz=min([11,size(x,1),size(x,2)]);
        if mod(sz,2)==0,sz=sz-1;end
        p=(sz-1)/2;
        z=-p:p;
        kernel=exp(-(z(:).^2+z(:)'.^2)/(2*1.5^2));
        kernel=kernel/sum(kernel(:));
        rowIndices=local_mirror((1-p):(size(x,1)+p),size(x,1));
        colIndices=local_mirror((1-p):(size(x,2)+p),size(x,2));
        if L>0 && isfinite(L)
            mux=conv2(x(rowIndices,colIndices),kernel,'valid');
            x2=x.^2;
            vx=max(conv2(x2(rowIndices,colIndices),kernel,'valid')-mux.^2,0);
        else
            mux=[];vx=[];
        end
        plan{j}=struct('range',L,'x',x,'kernel',kernel, ...
            'rowIndex',rowIndices,'colIndex',colIndices, ...
            'mux',mux,'vx',vx,'C1',(0.01*L)^2,'C2',(0.03*L)^2);
    end
end
function ids=local_mirror(ids,N)
    if N==1,ids=ones(size(ids));return;end
    ids=mod(ids-1,2*(N-1))+1;
    out=ids>N;
    ids(out)=2*N-ids(out);
end
