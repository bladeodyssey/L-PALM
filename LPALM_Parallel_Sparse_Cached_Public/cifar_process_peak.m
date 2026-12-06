function [bytes,source]=cifar_process_peak()
%CIFAR_PROCESS_PEAK Optional lifetime process high-water RSS, NOT run peak.
    bytes=NaN; source='unavailable';
    try
        if ispc
            p=System.Diagnostics.Process.GetCurrentProcess();
            p.Refresh();
            bytes=double(p.PeakWorkingSet64);
            source='Windows PeakWorkingSet64 (process lifetime)';
        elseif isunix && ~ismac && exist('/proc/self/status','file')==2
            str=fileread('/proc/self/status');
            t=regexp(str,'(?m)^VmHWM:\s*(\d+)\s*kB','tokens','once');
            if ~isempty(t)
                bytes=1024*str2double(t{1});
                source='Linux VmHWM (process lifetime)';
            end
        end
    catch
        bytes=NaN; source='unavailable';
    end
end
