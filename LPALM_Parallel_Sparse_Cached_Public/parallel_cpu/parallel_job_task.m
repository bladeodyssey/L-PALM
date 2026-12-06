function out=parallel_job_task(tmp,D0,opts,keepState)
% A communicating job executes this task once on each worker.
    w=spmdIndex;
    assert(spmdSize==opts.workers,'Unexpected job size.');
    S=load(fullfile(tmp,sprintf('shard_%d.mat',w)),'images');
    [result,state]=parallel_worker_solve(S.images,D0,opts,keepState);
    out=struct('workerIndex',w,'result',result,'state',state);
end
