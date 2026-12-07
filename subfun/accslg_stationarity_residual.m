function info = accslg_stationarity_residual(X,state,opts,steps)
%ACCS_STATIONARITY_RESIDUAL Projected-gradient mapping at a feasible state.
%
%   info = accslg_stationarity_residual(X,state,opts)
%   info = accslg_stationarity_residual(X,state,opts,steps)
%
% For each variable block U with feasible set C_U, the diagnostic is
%   G_eta(U) = (U - Pi_C(U-eta*grad_U f))/eta.
% A zero mapping is equivalent to the blockwise first-order stationarity
% condition. This routine is intended for convergence diagnostics only.

if nargin < 4 || isempty(steps)
    steps = struct('Ac',opts.stationarity_step,'As',opts.stationarity_step, ...
        'Zc',opts.stationarity_step,'Zs',opts.stationarity_step);
end
steps = validate_steps(steps,opts);
grad = accslg_gradients(X,state,opts);

sqAc = 0;
for v = 1:numel(state.Ac)
    P = accslg_project(state.Ac{v}-steps.Ac*grad.Ac{v}, ...
        'unitball_cols',opts.anchor_radius);
    G = (state.Ac{v}-P)/steps.Ac;
    sqAc = sqAc+sum(G(:).^2);
end

sqAs = 0;
if opts.use_specific
    for v = 1:numel(state.As)
        if isempty(state.As{v}), continue; end
        P = accslg_project(state.As{v}-steps.As*grad.As{v}, ...
            'unitball_cols',opts.anchor_radius);
        G = (state.As{v}-P)/steps.As;
        sqAs = sqAs+sum(G(:).^2);
    end
end

P = accslg_project(state.Zc-steps.Zc*grad.Zc, ...
    'simplex_rows',opts.common_simplex_sum);
G = (state.Zc-P)/steps.Zc;
sqZc = sum(G(:).^2);

sqZs = 0;
if opts.use_specific
    for v = 1:numel(state.Zs)
        if isempty(state.Zs{v}), continue; end
        P = accslg_project(state.Zs{v}-steps.Zs*grad.Zs{v}, ...
            'l1ball_rows',opts.specific_l1_radius);
        G = (state.Zs{v}-P)/steps.Zs;
        sqZs = sqZs+sum(G(:).^2);
    end
end

info.Ac = sqrt(sqAc);
info.As = sqrt(sqAs);
info.Zc = sqrt(sqZc);
info.Zs = sqrt(sqZs);
info.total = sqrt(sqAc+sqAs+sqZc+sqZs);
info.max_block = max([info.Ac,info.As,info.Zc,info.Zs]);
info.steps = steps;
end

function steps = validate_steps(steps,opts)
names = {'Ac','As','Zc','Zs'};
defaults = repmat(opts.stationarity_step,1,4);
for i = 1:numel(names)
    name = names{i};
    if ~isfield(steps,name) || ~isscalar(steps.(name)) || ...
            ~isfinite(steps.(name)) || steps.(name) <= 0
        steps.(name) = defaults(i);
    end

end
end
