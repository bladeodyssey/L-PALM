function [result, X]=demo_fixed_images()
%DEMO_FIXED_IMAGES Dataset-free example with a uniform 32-by-32 grayscale stack.
% The public solver also accepts a cell array of equal-size double images.
    stream=RandStream('mt19937ar','Seed',1);
    [x,y]=meshgrid(linspace(-1,1,32));
    X=zeros(32,32,4);
    for j=1:4
        a=(j-1)*pi/4;
        z=x*cos(a)+y*sin(a);
        X(:,:,j)=sin(3*pi*z)+0.1*randn(stream,32,32);
        X(:,:,j)=X(:,:,j)-mean(X(:,:,j),'all');
    end
    D0=randn(stream,25,16);
    D0=D0./sqrt(sum(D0.^2,1));
    opts=struct('atomSize',[5 5],'lambda',0.3,'workers',2, ...
        'workerThreads',1,'maxIter',20,'logEvery',5);
    result=palm_cdl_parallel_sparse(X,D0,opts);
    disp(result.final);
end
