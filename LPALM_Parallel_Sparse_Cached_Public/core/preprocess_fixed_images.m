function [X,meta]=preprocess_fixed_images(X,mode)
% Input: already scaled grayscale double images, all of one size.
% Both modes subtract the imagewise mean; local_cn matches the CIFAR code.
    if nargin<2 || isempty(mode),mode='local_cn';end
    mode=lower(char(mode));
    assert(any(strcmp(mode,{'local_cn','none'})),'Unknown preprocessing mode.');
    [X,imageSize]=validate_fixed_images(X);
    for j=1:numel(X)
        X{j}=preprocess_internal(X{j},mode,true);
        assert(all(isfinite(X{j}(:))),'Nonfinite preprocessed image.');
    end
    if strcmp(mode,'none')
        description='Gray image scaling; optional imagewise zero mean.';
    else
        description=['Self-contained 13x13 Gaussian reflected local contrast ', ...
            'normalization; optional imagewise zero mean.'];
    end
    meta=struct('imageSize',imageSize,'preprocessing',mode,'zeroMean',true, ...
        'normalizationDescription',description);
end

function image=preprocess_internal(image,mode,zeroMean)
    if strcmp(mode,'local_cn')
        sigma=3*1.591;
        axisPoints=-6:6;
        gauss=exp(-0.5*(axisPoints/sigma).^2);
        gauss=gauss(:)*gauss(:).';
        gauss=gauss/sum(gauss(:));
        mu=reflect_conv2(image,gauss);
        ms=reflect_conv2(image.^2,gauss);
        v=max(0,ms-mu.^2);
        sd=sqrt(v);
        q=sort(sd(:));
        th=q(max(1,round(numel(q)/2)));
        if th==0
            q=q(q>0);
            if ~isempty(q),th=q(max(1,round(numel(q)/2)));end
        end
        sd(sd<=th)=th;
        sd(sd==0)=eps;
        image=(image-mu)./sd;
    end
    if zeroMean
        image=image-mean(image(:));
    end
    image=double(image);
end
function response=reflect_conv2(image,kernel)
    [H,W]=size(image);
    ph=floor(size(kernel,1)/2);pw=floor(size(kernel,2)/2);
    rr=reflect_index((1-ph):(H+ph),H);
    cc=reflect_index((1-pw):(W+pw),W);
    response=conv2(image(rr,cc),kernel,'valid');
end
function inds=reflect_index(inds,N)
    if N==1
        inds=ones(size(inds));
        return;
    end
    period=2*(N-1);
    inds=mod(inds-1,period)+1;
    flip=inds>N;
    inds(flip)=2*N-inds(flip);
end
