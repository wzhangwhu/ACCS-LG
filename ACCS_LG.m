function [model,label] = ACCS_LG(X,k,userOpts)
%ACCS_LG Common-specific anchor learning with consensus-graph smoothing.
%
%   [model,label] = ACCS_LG(X,k)
%   [model,label] = ACCS_LG(X,k,opts)
%
% Objective:
%   1/(2V) sum_v ||Xv-Zc*Acv'-Zsv*Asv'||_F^2
%   + lambda*R_card
%   + eta_graph*(tr(Zc'*L*Zc)+tau_global*||L*Zc||_F^2)
%
% The sparse consensus Laplacian L is fixed during optimization. It can be
% supplied through opts.consensus_laplacian or constructed once from the
% preprocessed input views.

bootstrap_paths();
if nargin < 3, userOpts = []; end
opts = accslg_options(userOpts);
rng(opts.seed);

[X,k,n,V] = validate_input(X,k);
compressionTime = 0;
compressionInfo = [];
if opts.compress_input
    tComp = tic;
    [X,compressionInfo] = compress_multiview_for_accs( ...
        X,opts.latent_dim,opts.compression_seed);
    compressionTime = toc(tComp);
end

if ~opts.input_prepared
    X = accslg_preprocess_multiview(X,opts);
end

if opts.use_graph && opts.eta_graph > 0
    if isempty(opts.consensus_laplacian)
        [L,graphInfo] = accslg_build_consensus_laplacian(X,opts);
    else
        L = sparse(opts.consensus_laplacian);
        if size(L,1) ~= n
            error('consensus_laplacian size does not match the sample count.');
        end
        L = 0.5*(L+L');
        graphInfo = opts.consensus_graph_info;
        if isempty(graphInfo)
            graphInfo = struct('source','user-supplied', ...
                'n',n,'nnz_laplacian',nnz(L),'total_time',0);
        end
    end
else
    L = sparse(n,n);
    graphInfo = struct('source','disabled','n',n, ...
        'nnz_laplacian',0,'total_time',0);
end
opts.consensus_laplacian = L;
opts.consensus_graph_info = graphInfo;

[Mc,Ms] = choose_anchor_budgets(n,k,opts);
state = accslg_init_state(X,Mc,Ms,opts);
[f,parts] = accslg_objective(X,state,opts);
if ~isfinite(f)
    error('The initialized objective is not finite.');
end

history = initialize_history(opts,f,parts);
steps = struct('Ac',opts.step_Ac,'As',opts.step_As, ...
    'Zc',opts.step_Zc,'Zs',opts.step_Zs);

if opts.verbose
    fprintf(['ACCS-LG-MVC: n=%d, V=%d, k=%d, Mc=%d, Ms=%d, ' ...
        'card=%s, lambda=%.3g, eta=%.3g, graph-k=%d\n'], ...
        n,V,k,Mc,Ms,opts.card_type,opts.lambda,opts.eta_graph,opts.graph_k);
end

tOpt = tic;
it = 0;
for it = 1:opts.max_iter
    accepted = struct('Ac',true,'As',true,'Zc',true,'Zs',true);

    grad = accslg_gradients(X,state,opts);
    [state,f,steps.Ac,accepted.Ac] = accslg_update_block( ...
        X,state,grad,'Ac',f,steps.Ac,opts);

    if opts.use_specific
        grad = accslg_gradients(X,state,opts);
        [state,f,steps.As,accepted.As] = accslg_update_block( ...
            X,state,grad,'As',f,steps.As,opts);
    end

    grad = accslg_gradients(X,state,opts);
    [state,f,steps.Zc,accepted.Zc] = accslg_update_block( ...
        X,state,grad,'Zc',f,steps.Zc,opts);

    if opts.use_specific
        grad = accslg_gradients(X,state,opts);
        [state,f,steps.Zs,accepted.Zs] = accslg_update_block( ...
            X,state,grad,'Zs',f,steps.Zs,opts);
    end

    [f,parts] = accslg_objective(X,state,opts);
    history = record_history(history,it+1,f,parts,steps);
    if opts.check_finite_each_iter
        accslg_assert_finite(state,f);
    end

    relchg = abs(history.obj(it)-history.obj(it+1))/ ...
        max(1,abs(history.obj(it)));
    if opts.verbose && (it == 1 || mod(it,10) == 0 || relchg < opts.tol)
        fprintf(['Iter %3d | Obj %.6e | rec %.3e | card %.3e | ' ...
            'graph %.3e | rel %.3e | accepted [%d %d %d %d]\n'], ...
            it,f,parts.rec,parts.card,parts.graph,relchg, ...
            accepted.Ac,accepted.As,accepted.Zc,accepted.Zs);
    end
    if it >= opts.min_iter && relchg < opts.tol
        break;
    end
end
optimizationTime = toc(tOpt);
history = trim_history(history,it+1);

active = accslg_active_anchors(state,k,opts);
tGraph = tic;
[B,binfo] = accslg_build_bipartite(X,state,active,k,opts);
graphBuildTime = toc(tGraph);
tSpectral = tic;
label = accslg_bipartite_spectral_clustering(B,k,opts);
spectralTime = toc(tSpectral);

model.state = state;
model.Ac = state.Ac;
model.As = state.As;
model.Zc = state.Zc;
model.Zs = state.Zs;
model.active = active;
model.B = B;
model.bipartite_info = binfo;
model.history = history;
model.options = opts;
model.Mc_max = Mc;
model.Ms_max = Ms;
model.n_iter = it;
model.final_objective = f;
model.objective_parts = parts;
model.graph_info = graphInfo;
model.consensus_laplacian = L;
model.compression_info = compressionInfo;
model.timing = struct('compression',compressionTime, ...
    'consensus_graph',safe_graph_time(graphInfo), ...
    'optimization',optimizationTime,'bipartite_graph',graphBuildTime, ...
    'spectral_clustering',spectralTime, ...
    'total',compressionTime+safe_graph_time(graphInfo)+ ...
        optimizationTime+graphBuildTime+spectralTime);
model.diagnostics = accslg_model_diagnostics(state,B,opts);
model.common_row_sum = sum(state.Zc,2);
model.specific_row_sum = cellfun(@(Z) sum(Z,2),state.Zs, ...
    'UniformOutput',false);
end

function bootstrap_paths()
persistent initialized
if isempty(initialized)
    rootDir = fileparts(mfilename('fullpath'));
    addpath(rootDir,'-begin');
    addpath(fullfile(rootDir,'utils'),'-begin');
    addpath(fullfile(rootDir,'utils','subfun'),'-begin');
    addpath(fullfile(rootDir,'utils','measure'),'-begin');
    initialized = true;
end
end

function [X,k,n,V] = validate_input(X,k)
if ~iscell(X), X = {X}; end
if isempty(X), error('X must contain at least one view.'); end
if ~isscalar(k) || ~isfinite(k) || k < 2 || abs(k-round(k)) > 0
    error('k must be an integer greater than or equal to 2.');
end
k = round(k);
n = size(X{1},1);
if n < k, error('The sample count n=%d must be at least k=%d.',n,k); end
for v = 1:numel(X)
    if ~isnumeric(X{v}) || ndims(X{v}) ~= 2 || isempty(X{v})
        error('Every view must be a nonempty two-dimensional matrix.');
    end
    if size(X{v},1) ~= n
        error('All views must have the same sample count.');
    end
end
V = numel(X);
end

function [Mc,Ms] = choose_anchor_budgets(n,k,opts)
if isempty(opts.Mc_max)
    Mc = min(n,max(k,min(opts.Mc_cap,max(20,ceil(3*sqrt(n))))));
else
    Mc = min(n,max(k,round(opts.Mc_max)));
end
if ~opts.use_specific
    Ms = 0;
elseif isempty(opts.Ms_max)
    Ms = min(n,min(opts.Ms_cap,max(10,ceil(1.5*sqrt(n)))));
else
    Ms = min(n,max(1,round(opts.Ms_max)));
end
end

function history = initialize_history(opts,f,parts)
n = opts.max_iter+1;
fields = {'obj','rec','card','local','global','graph', ...
    'step_Ac','step_As','step_Zc','step_Zs'};
for i = 1:numel(fields), history.(fields{i}) = nan(n,1); end
history.obj(1)=f; history.rec(1)=parts.rec; history.card(1)=parts.card;
history.local(1)=parts.local; history.global(1)=parts.global;
history.graph(1)=parts.graph;
history.step_Ac(1)=opts.step_Ac; history.step_As(1)=opts.step_As;
history.step_Zc(1)=opts.step_Zc; history.step_Zs(1)=opts.step_Zs;
end

function history = record_history(history,index,f,parts,steps)
history.obj(index)=f; history.rec(index)=parts.rec;
history.card(index)=parts.card; history.local(index)=parts.local;
history.global(index)=parts.global; history.graph(index)=parts.graph;
history.step_Ac(index)=steps.Ac; history.step_As(index)=steps.As;
history.step_Zc(index)=steps.Zc; history.step_Zs(index)=steps.Zs;
end

function history = trim_history(history,nKeep)
names = fieldnames(history);
for i = 1:numel(names)
    history.(names{i}) = history.(names{i})(1:nKeep);
end
end

function t = safe_graph_time(info)
t = 0;
if isstruct(info) && isfield(info,'total_time') && isfinite(info.total_time)
    t = info.total_time;
end
end
