function quality = parallel_quality_sums(state,dataRange)
%EVALUATE_FINAL_QUALITY Compute average PSNR/SSIM ONCE at the endpoint.
%   Use the maintained residual to form each reconstruction X-r. Reference
%   statistics are built once here (not before/during the solver loop).
%   Imagewise scores are averaged, excluding NaNs, as in the prior solver.
    if nargin<2, dataRange=[]; end
    J=numel(state.X);
    psnrScores=nan(1,J);
    ssimScores=nan(1,J);
    for j=1:J
        one=prepare_quality_reference(state.X(j),dataRange);q=one{1};
        r=state.r{j};
        rmse=sqrt(sum(r(:).^2)/numel(r));
        if q.range>0 && isfinite(q.range)
            if rmse==0
                psnrScores(j)=Inf;
            else
                psnrScores(j)=20*log10(q.range/rmse);
            end
            y=q.x-r;
            rows=q.rowIndex;
            cols=q.colIndex;
            kernel=q.kernel;
            muy=conv2(y(rows,cols),kernel,'valid');
            y2=y.^2;
            vy=max(conv2(y2(rows,cols),kernel,'valid')-muy.^2,0);
            xy=q.x.*y;
            covxy=conv2(xy(rows,cols),kernel,'valid')-q.mux.*muy;
            numer=(2*q.mux.*muy+q.C1).*(2*covxy+q.C2);
            denom=(q.mux.^2+muy.^2+q.C1).*(q.vx+vy+q.C2);
            local=numer./denom;
            ssimScores(j)=mean(local(:));
        elseif rmse==0
            psnrScores(j)=Inf;
            ssimScores(j)=1;
        end
    end
    quality=struct('psnrSum',sum(psnrScores(~isnan(psnrScores))), ...
        'psnrCount',nnz(~isnan(psnrScores)), ...
        'ssimSum',sum(ssimScores(~isnan(ssimScores))), ...
        'ssimCount',nnz(~isnan(ssimScores)));
end
