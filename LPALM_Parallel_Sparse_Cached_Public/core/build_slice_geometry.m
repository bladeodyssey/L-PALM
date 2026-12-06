function geom = build_slice_geometry(imageSize, atomSize)
%BUILD_SLICE_GEOMETRY Papyan cropped slice/needle geometry for a 2-D image.
%   G = BUILD_SLICE_GEOMETRY([H W], [h w]) creates all K =
%   (H+h-1)*(W+w-1) possible top-left anchors (u,v), where
%   u=-(h-1):H-1 and v=-(w-1):W-1 (both ZERO-BASED coordinates).
%
%   A MATLAB needle position index i is 1-based and row-fastest:
%       rowIndex = mod(i-1, G.numAnchorRows) + 1;
%       colIndex = floor((i-1)/G.numAnchorRows) + 1;
%       u = G.anchorRows(rowIndex);
%       v = G.anchorCols(colIndex);
%
%   G.layers{s} stores positions whose (mod(u,h),mod(v,w)) agree.
%   Distinct positions in one layer have nonoverlapping observed support.
%   G.nu(i) is the number of observed pixels retained in that slice.
%   No dense placement matrices or all-position n-by-K index maps are formed.
%

    validateattributes(imageSize, {'numeric'}, ...
        {'vector','numel',2,'integer','positive','finite'}, mfilename, 'imageSize');
    validateattributes(atomSize, {'numeric'}, ...
        {'vector','numel',2,'integer','positive','finite'}, mfilename, 'atomSize');

    H = double(imageSize(1)); W = double(imageSize(2));
    h = double(atomSize(1));  w = double(atomSize(2));
    rowAnchors = -(h-1):(H-1);
    colAnchors = -(w-1):(W-1);
    nRows = numel(rowAnchors);
    nCols = numel(colAnchors);

    geom = struct();
    geom.H = H; geom.W = W;
    geom.h = h; geom.w = w;
    geom.n = h*w;
    geom.K = nRows*nCols;
    geom.numLayers = h*w;
    geom.numAnchorRows = nRows;
    geom.numAnchorCols = nCols;
    geom.anchorRows = rowAnchors;
    geom.anchorCols = colAnchors;
    geom.extendedSize = [H+2*(h-1), W+2*(w-1)];

    % For each top-left anchor, intersect its h-by-w slice with [0,H)x[0,W).
    validRows = max(0, min(H, rowAnchors+h) - max(0, rowAnchors));
    validCols = max(0, min(W, colAnchors+w) - max(0, colAnchors));
    geom.nu = reshape(validRows(:)*validCols(:).', 1, []);

    % Fixed layer ordering: p=mod(u,h) varies fastest, then q=mod(v,w).
    geom.layers = cell(1, h*w);
    for q = 0:(w-1)
        colIDs = find(mod(colAnchors,w) == q);
        for p = 0:(h-1)
            rowIDs = find(mod(rowAnchors,h) == p);
            [rowGrid,colGrid] = ndgrid(rowIDs,colIDs);
            s = p+1+h*q;
            geom.layers{s} = (rowGrid(:) + (colGrid(:)-1)*nRows).';
        end
    end
end
