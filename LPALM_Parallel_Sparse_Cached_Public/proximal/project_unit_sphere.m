function [Dproj, rho] = project_unit_sphere(V, Dprevious, keepMask)
%PROJECT_UNIT_SPHERE Exact Euclidean projection onto columnwise unit spheres.
%   [P,RHO] = PROJECT_UNIT_SPHERE(V,Dprevious,keepMask) implements
%        P(:,m) = V(:,m)/norm(V(:,m))     if norm(V(:,m)) > 0,
%               = Dprevious(:,m)          otherwise.
%   Each Dprevious column MUST have norm one. When V(:,m)=0, every unit
%   vector minimizes the distance; the preceding atom is a deterministic
%   globally optimal choice. Optional keepMask identifies
%   exactly zero-gradient columns: they retain Dprevious WITHOUT an extra
%   floating-point normalization, even if V(:,m) is nonzero.
%
%   If Dprevious is omitted, the zero-input fallback is the canonical unit
%   vector e_1. If keepMask is supplied, Dprevious is required.
%
%   This is the sphere constraint ||d_m||_2=1, NOT the unit-ball projection.

    validateattributes(V, {'double'}, {'2d','real','finite'},mfilename,'V');
    [n,M] = size(V);
    assert(n > 0 && M > 0,'project_unit_sphere:Shape', ...
        'V must be a nonempty n-by-M real double matrix.');

    if nargin < 2 || isempty(Dprevious)
        assert(nargin < 3 || isempty(keepMask) || ~any(keepMask(:)), ...
            'project_unit_sphere:Fallback', ...
            'A previous dictionary is needed to keep zero-gradient atoms.');
        Dprevious = zeros(n,M);
        Dprevious(1,:) = 1;
    else
        validateattributes(Dprevious, {'double'}, ...
            {'2d','real','finite','size',[n,M]},mfilename,'Dprevious');
        normsPrev = sqrt(sum(Dprevious.^2,1));
        assert(all(abs(normsPrev-1) <= 1e-10), ...
            'project_unit_sphere:PreviousNotUnit', ...
            'Every fallback/old atom must have Euclidean norm one.');
    end
    if nargin < 3 || isempty(keepMask)
        keepMask = false(1,M);
    else
        assert(islogical(keepMask) && isvector(keepMask) && numel(keepMask)==M, ...
            'project_unit_sphere:Mask', ...
            'keepMask must be a logical vector with M entries.');
        keepMask = reshape(keepMask,1,[]);
    end

    rho = sqrt(sum(V.^2,1));
    assert(all(isfinite(rho)), 'project_unit_sphere:Overflow', ...
        'Column norms overflowed; rescale the problem before projecting.');
    Dproj = Dprevious;
    update = (rho > 0) & ~keepMask;
    if any(update)
        Dproj(:,update) = bsxfun(@rdivide,V(:,update),rho(update));
    end
    % On zero-input columns Dproj is the valid preceding unit vector.
    % On keepMask columns no normalization occurs at all.
end
