function [mask,pixels]=sparse_needle_indices(g,pos)
% On-demand cropped geometry, column-major order, no persistent packed map.
    pos=pos(:).';
    ir=mod(pos-1,g.numAnchorRows)+1;
    ic=floor((pos-1)/g.numAnchorRows)+1;
    rr=bsxfun(@plus,mod((0:g.n-1).',g.h),g.anchorRows(ir));
    cc=bsxfun(@plus,floor((0:g.n-1).'/g.h),g.anchorCols(ic));
    mask=rr>=0 & rr<g.H & cc>=0 & cc<g.W;
    pixels=rr(mask)+1+g.H*cc(mask); pixels=pixels(:);
end
