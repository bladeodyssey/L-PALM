function m = evaluate_final_metrics(state)
%EVALUATE_FINAL_METRICS Compute terminal objective decomposition and sparsity.
%   Invoked exactly once, after all PALM iterations. Uses only maintained
%   r and A, no image synthesis. SPARSITY is the NONZERO coefficient ratio.
    rss=0;
    l1=0;
    nnonzero=0;
    nall=0;
    for j=1:numel(state.A)
        r=state.r{j};
        A=state.A{j};
        rss=rss+sum(r(:).^2);
        l1=l1+sum(abs(A(:)));
        nnonzero=nnonzero+nnz(A);
        nall=nall+numel(A);
    end
    fidelity=0.5*rss;
    penalty=state.lambda*l1;
    objective=fidelity+penalty;
    assert(isfinite(objective), ...
        'evaluate_final_metrics:Nonfinite','Final objective is not finite.');
    m=struct('objective',objective,'fidelity',fidelity, ...
        'penalty',penalty,'sparsity',nnonzero/max(1,nall));
end
