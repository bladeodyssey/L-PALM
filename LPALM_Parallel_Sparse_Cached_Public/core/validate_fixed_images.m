function [X,imageSize]=validate_fixed_images(X)
% One common H-by-W geometry; no implicit resizing, conversion or scaling.
    if isnumeric(X) && ndims(X)<=3 && ~isempty(X)
        validateattributes(X,{'double'},{'real','finite','nonsparse'});
        stack=X;
        X=cell(1,size(stack,3));
        for j=1:numel(X),X{j}=stack(:,:,j);end
    end
    assert(iscell(X)&&~isempty(X),'LPALM:Images','Provide a nonempty image cell or H-by-W-by-J stack.');
    X=reshape(X,1,[]);
    imageSize=size(X{1});
    assert(numel(imageSize)==2 && all(imageSize>0),'LPALM:ImageShape','Images must be nonempty 2-D arrays.');
    for j=1:numel(X)
        validateattributes(X{j},{'double'},{'2d','real','finite','nonempty','nonsparse'});
        assert(isequal(size(X{j}),imageSize),'LPALM:ImageSize','Every image must have the same H-by-W size (image %d).',j);
    end
end
