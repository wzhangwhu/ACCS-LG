function opts = accslg_options(userOpts)
%ACCSLG_OPTIONS Options for ACCS-LG-MVC.
% The model combines common-specific anchor reconstruction, a smooth
% group-cardinality penalty, and a fixed sparse consensus-graph regularizer.

opts = default_options();
if nargin >= 1 && ~isempty(userOpts)
    if ~isstruct(userOpts)
        error('Options must be supplied as a MATLAB structure.');
    end
    userOpts = normalize_aliases(userOpts);
    if isfield(userOpts,'input_prepared') && userOpts.input_prepared && ~isfield(userOpts,'compress_input')
        userOpts.compress_input=false;
    end
    names = fieldnames(userOpts);
    for i = 1:numel(names)
        if ~isfield(opts,names{i}), error('ACCS:UnknownOption','Unknown option: %s.',names{i}); end
        opts.(names{i}) = userOpts.(names{i});
    end
end
opts = validate_options(opts);
assert(opts.seed<=2^32-1&&opts.compression_seed<=2^32-1,'ACCS:SeedRange','Seeds must lie in [0,2^32-1].');
if ~any(strcmp(opts.kmeans_backend,{'auto','builtin','internal'})), error('ACCS:KmeansBackend','Invalid kmeans_backend.'); end
if opts.input_prepared && opts.compress_input, error('ACCS:PreparedCompression','Prepared input must not be compressed again.'); end
if ~any(strcmp(opts.graph_zero_row_policy,{'nearest','error'})), error('Invalid graph_zero_row_policy.'); end
end

function opts = default_options()
% Optimization.
opts.max_iter       = 150;
opts.tol            = 1e-5;
opts.min_iter       = 20;
opts.verbose        = true;
opts.seed           = 2026;

% External low-rank compression used by the supplied experiments.
opts.compress_input   = true;
opts.latent_dim       = 50;
opts.compression_seed = 20260720;
opts.compression_info = [];
opts.input_prepared   = false;

% Cardinality/group regularization.
opts.lambda         = 1e-1;
opts.card_type      = 'log';       % 'log' or 'l21'
opts.eps_card       = 1e-3;
opts.delta_card     = 1e-12;
opts.use_card       = true;

% Sparse consensus-graph regularization on Zc.
opts.use_graph              = true;
opts.eta_graph              = 1e-2;
opts.tau_global             = 0;   % 0 gives the recommended local-only model
opts.graph_k                = 10;
opts.graph_block_size       = 512;
opts.graph_self_tuning      = true;
opts.graph_weight_floor     = 0;
opts.graph_epsilon          = 1e-12;
opts.graph_use_knnsearch    = false;
opts.consensus_laplacian    = [];
opts.consensus_graph_info   = [];

% Candidate anchor budgets.
opts.Mc_max         = [];
opts.Ms_max         = [];
opts.Mc_cap         = 150;
opts.Ms_cap         = 80;
opts.use_specific   = true;

% Projected Armijo updates.
opts.step_Ac        = 1e-2;
opts.step_As        = 1e-2;
opts.step_Zc        = 1e-2;
opts.step_Zs        = 1e-2;
opts.step_growth    = 1.10;
opts.step_max       = 1.0;
opts.step_min       = 1e-12;
opts.bt_shrink      = 0.5;
opts.bt_max         = 30;
opts.armijo_c       = 1e-4;
opts.obj_tol_accept = 0;

% Feasible sets.
opts.anchor_radius       = 1.0;
opts.common_simplex_sum  = 1.0;
opts.specific_l1_radius  = 0.35;

% Initialization.
opts.init_replicates        = 5;
opts.init_max_iter          = 150;
opts.init_pca_dim           = 20;
opts.init_specific_fraction = 1.0;
opts.soft_temp              = [];
opts.init_ridge             = 1e-6;

% Data preprocessing.
opts.preprocess = 'l2';
opts.impute_nan = false;

% Active-anchor selection and final graph.
opts.active_rel_tol = 1e-2;
opts.active_abs_tol = 1e-8;
opts.coverage_tol   = 1e-14;
opts.use_active_only_for_clustering = true;
opts.specific_graph_weight   = [];
opts.graph_col_tol            = 1e-14;
opts.graph_row_tol            = 1e-14;
opts.normalize_bipartite_rows = false;

% Spectral clustering and diagnostics.
opts.kmeans_replicates = 20;
opts.kmeans_max_iter   = 300;
opts.check_finite_each_iter = true;
opts.warn_on_step_floor     = true;
opts.stationarity_step = 1e-2;
opts.record_acc_history = false;
opts.record_iteration_metrics = false;
opts.kmeans_backend = 'auto';
opts.eval_labels = [];
opts.graph_zero_row_policy = 'nearest';
end

function opts = validate_options(opts)
nonnegativeFields = {'tol','lambda','eta_graph','min_iter','seed','compression_seed', ...
    'tau_global','obj_tol_accept','active_rel_tol','active_abs_tol', ...
    'coverage_tol','graph_col_tol','graph_row_tol','graph_weight_floor'};
strictPositiveFields = {'max_iter','latent_dim','eps_card','delta_card','graph_k','graph_epsilon','stationarity_step', ...
    'graph_block_size','step_Ac','step_As','step_Zc','step_Zs', ...
    'step_growth','step_max','step_min','bt_shrink','bt_max', ...
    'armijo_c','anchor_radius','common_simplex_sum', ...
    'init_replicates','init_max_iter','init_pca_dim','init_ridge', ...
    'Mc_cap','Ms_cap','kmeans_replicates','kmeans_max_iter'};
for i = 1:numel(nonnegativeFields)
    assert_scalar(opts,nonnegativeFields{i},false);
end
for i = 1:numel(strictPositiveFields)
    assert_scalar(opts,strictPositiveFields{i},true);
end

if ~ischar(opts.card_type) && ~isstring(opts.card_type)
    error('card_type must be ''log'' or ''l21''.');
end
opts.card_type = lower(char(opts.card_type));
if ~any(strcmp(opts.card_type,{'log','l21'}))
    error('card_type must be ''log'' or ''l21''.');
end
if ~isscalar(opts.specific_l1_radius) || ...
        ~isfinite(opts.specific_l1_radius) || opts.specific_l1_radius < 0
    error('specific_l1_radius must be a finite nonnegative scalar.');
end
integerFields = {'seed','compression_seed','max_iter','min_iter','latent_dim','graph_k', ...
    'graph_block_size','bt_max','init_replicates','init_max_iter', ...
    'init_pca_dim','Mc_cap','Ms_cap','kmeans_replicates', ...
    'kmeans_max_iter'};
for i = 1:numel(integerFields)
    f = integerFields{i};
    if abs(opts.(f)-round(opts.(f))) > 0
        error('Option "%s" must be an integer.',f);
    end
end
if opts.min_iter < 0 || opts.min_iter > opts.max_iter
    error('min_iter must lie between 0 and max_iter.');
end
if opts.step_growth < 1
    error('step_growth must be at least 1.');
end
if opts.bt_shrink <= 0 || opts.bt_shrink >= 1
    error('bt_shrink must lie strictly between 0 and 1.');
end
if opts.use_specific && opts.specific_l1_radius <= 0
    error('specific_l1_radius must be positive when use_specific=true.');
end
if opts.init_specific_fraction < 0 || opts.init_specific_fraction > 1
    error('init_specific_fraction must lie in [0,1].');
end
if opts.armijo_c >= 1
    error('armijo_c must lie strictly between 0 and 1.');
end
if opts.step_min > opts.step_max
    error('step_min cannot exceed step_max.');
end
validate_anchor_count(opts.Mc_max,'Mc_max');
flags={'compress_input','input_prepared','use_graph','use_card','use_specific','graph_self_tuning', ...
 'graph_use_knnsearch','impute_nan','verbose','normalize_bipartite_rows','use_active_only_for_clustering', ...
 'check_finite_each_iter','warn_on_step_floor','record_acc_history','record_iteration_metrics'};
for j=1:numel(flags)
 a=opts.(flags{j});
 if ~isscalar(a)||~(islogical(a)||(isnumeric(a)&&isfinite(a)&&any(a==[0 1])))
  error('Invalid boolean option %s.',flags{j});
 end
end
validate_anchor_count(opts.Ms_max,'Ms_max');
if ~isempty(opts.specific_graph_weight) && ...
        (~isscalar(opts.specific_graph_weight) || ...
         ~isfinite(opts.specific_graph_weight) || ...
         opts.specific_graph_weight <= 0)
    error('specific_graph_weight must be empty or a positive scalar.');
end
if ~any(strcmpi(opts.preprocess,{'l2','zscore_l2','none'}))
    error('preprocess must be l2, zscore_l2, or none.');
end
if ~isempty(opts.consensus_laplacian)
    L = opts.consensus_laplacian;
    if ~isnumeric(L) || ndims(L) ~= 2 || size(L,1) ~= size(L,2)
        error('consensus_laplacian must be empty or a square matrix.');
    end
end
end

function assert_scalar(opts,name,strict)
if ~isfield(opts,name) || ~isscalar(opts.(name)) || ~isfinite(opts.(name))
    error('Invalid scalar option "%s".',name);
end
if strict
    invalid = opts.(name) <= 0;
else
    invalid = opts.(name) < 0;
end
if invalid
    error('Invalid value for option "%s".',name);
end
end

function validate_anchor_count(value,name)
if isempty(value), return; end
if ~isscalar(value) || ~isfinite(value) || value < 1 || ...
        abs(value-round(value)) > 0
    error('%s must be empty or a positive integer.',name);
end
end

function s=normalize_aliases(s)
pairs={'rho_s','specific_l1_radius';'Mc','Mc_max';'Ms','Ms_max'};
for j=1:size(pairs,1)
 a=pairs{j,1}; b=pairs{j,2};
 if isfield(s,a)
  if isfield(s,b) && ~isequaln(s.(a),s.(b)), error('ACCS:AliasConflict','Conflicting %s and %s.',a,b); end
  s.(b)=s.(a); s=rmfield(s,a);
 end
end
end
