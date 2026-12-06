function state=initialize_cdl_state(X,D0,g,opts)
% Zero sparse coefficients; one shared geometry; initial residual equals X.
% The client has validated image sizes, dictionary and regularization weight.
    J=numel(X); M=size(D0,2);
    A=repmat({sparse(M,g.K)},1,J);
    rss=0;
    for j=1:J
        rss=rss+sum(X{j}(:).^2);
    end
    state=struct();
    state.X=X; state.D=D0; state.A=A; state.r=X;
    state.geom=g; state.lambda=opts.lambda; state.iteration=0;
    state.curvature=struct('cA',NaN(1,g.numLayers),'ellA',NaN(1,g.numLayers), ...
        'cD',NaN,'ellD',NaN);
    state.stats=struct('objective',0.5*rss);
end
