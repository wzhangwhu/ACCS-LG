function [model,label]=ACCS_LG_MVC(X,k,userOpts)
%ACCS_LG_MVC Eq.(13), fresh-gradient cyclic projected Armijo optimization.
% Raw input is compressed without centering, then normalized by default.
% Use input_prepared=true for already prepared data (no second compression).
rootDir=fileparts(mfilename('fullpath'));
ensure_package_paths(rootDir);
if nargin==0
 model=struct('options',@accslg_options,'objective',@accslg_objective,'gradients',@accslg_gradients, ...
  'graph',@accslg_build_consensus_laplacian,'bipartite',@accslg_build_bipartite, ...
  'spectral',@accslg_bipartite_spectral_clustering,'metrics',@accslg_clustering_metrics, ...
  'clean',@accslg_clean_views,'compress',@compress_multiview_for_accs,'preprocess',@accslg_preprocess_multiview, ...
  'initialize',@accslg_init_state,'project',@accslg_project,'stationarity',@accslg_stationarity_residual, ...
  'update',@accslg_update_block,'active',@accslg_active_anchors,'kmeans',@accslg_kmeans,'knn',@accslg_knn_graph, ...
  'version',@accslg_version);
 label=[]; return;
end
wall=tic;
if nargin<3, userOpts=struct(); end
opts=accslg_options(userOpts); prior=rng; restore=onCleanup(@() rng(prior)); %#ok<NASGU>
rng(opts.seed,'twister');
if ~iscell(X), X={X}; end
assert(~isempty(X),'ACCS:Input','Empty input.'); n=size(X{1},1); V=numel(X);
validateattributes(k,{'numeric'},{'scalar','integer','>=',2,'<=',n,'finite'});
for v=1:V
 assert(isnumeric(X{v})&&ismatrix(X{v})&&isreal(X{v})&&~isempty(X{v})&&size(X{v},1)==n, ...
  'ACCS:Input','Views must be real, aligned sample-by-feature matrices.');
end
t=tic; X=accslg_clean_views(X,opts); cleanTime=toc(t); compTime=0; compInfo=[];
if opts.compress_input
 t=tic; [X,compInfo]=compress_multiview_for_accs(X,opts.latent_dim,opts.compression_seed); compTime=toc(t);
end
t=tic;
if ~opts.input_prepared, X=accslg_preprocess_multiview(X,opts); end
preprocessTime=cleanTime+toc(t);
graphTime=0;
if opts.use_graph && opts.eta_graph>0
 if isempty(opts.consensus_laplacian)
  t=tic; [L,graphInfo]=accslg_build_consensus_laplacian(X,opts); graphTime=toc(t);
 else
  L=sparse(opts.consensus_laplacian);
  assert(isequal(size(L),[n n])&&all(isfinite(nonzeros(L))),'ACCS:Laplacian','Invalid supplied graph.');
  assert(norm(L-L','fro')<=1e-10*max(1,norm(L,'fro')),'ACCS:Laplacian','Laplacian must be symmetric.');
  % A supplied matrix must be positive semidefinite to represent this model.
  if n<=200, mineig=min(eig(full((L+L')/2))); else, mineig=eigs((L+L')/2,1,'smallestreal'); end
  assert(mineig>=-1e-9,'ACCS:Laplacian','Supplied Laplacian is not positive semidefinite.');
  L=(L+L')/2; graphInfo=opts.consensus_graph_info;
  if isempty(graphInfo), graphInfo=struct('source','user-supplied','total_time',0); end
 end
else
 L=sparse(n,n); graphInfo=struct('source','disabled','total_time',0);
end
opts.consensus_laplacian=L; opts.consensus_graph_info=graphInfo;
if isempty(opts.Mc_max), Mc=min(n,max(k,min(opts.Mc_cap,max(20,ceil(3*sqrt(n))))));
else, Mc=min(n,max(k,opts.Mc_max)); end
if ~opts.use_specific, Ms=0;
elseif isempty(opts.Ms_max), Ms=min(n,min(opts.Ms_cap,max(10,ceil(1.5*sqrt(n)))));
else, Ms=min(n,opts.Ms_max); end
t=tic; state=accslg_init_state(X,Mc,Ms,opts); [f,parts]=accslg_objective(X,state,opts); initTime=toc(t);
accslg_assert_finite(state,f);
names={'Ac','As','Zc','Zs'}; steps=struct('Ac',opts.step_Ac,'As',opts.step_As,'Zc',opts.step_Zc,'Zs',opts.step_Zs);
fields={'obj','rec','card','local','global','graph','stat_total','stat_Ac','stat_As','stat_Zc','stat_Zs'};
for j=1:numel(fields), h.(fields{j})=nan(opts.max_iter+1,1); end
h.accepted=nan(opts.max_iter+1,4); h.line_search_trials=zeros(opts.max_iter+1,4);
h.accepted_steps=nan(opts.max_iter+1,4); h.next_trial_steps=nan(opts.max_iter+1,4);
diagnosticTime=0; accTime=0;
t=tic; stat=accslg_stationarity_residual(X,state,opts); diagnosticTime=diagnosticTime+toc(t);
h=record(h,1,f,parts,stat);
h.relative_change=nan(opts.max_iter+1,1); h.iteration_seconds=zeros(opts.max_iter+1,1);

if opts.record_acc_history || opts.record_iteration_metrics
 assert(numel(opts.eval_labels)==n,'ACCS:EvalLabels','Provide eval_labels for iteration evaluation.');
 t=tic; h=record_metrics(h,1,X,state,k,opts); accTime=accTime+toc(t);
end
if opts.verbose, print_iteration(0,f,NaN,stat.total,h); end
status='max_iter'; failureBlock=''; it=0; tOpt=tic;
initialDiagnosticTime=diagnosticTime; initialAccTime=accTime;
for it=1:opts.max_iter
 iterationClock=tic;
 accepted=true(1,4); trials=zeros(1,4); used=nan(1,4);
 for b=1:4
  if ~opts.use_specific && any(b==[2 4]), continue; end
  g=accslg_gradients(X,state,opts); name=names{b};
  [state,f,steps.(name),accepted(b),info]=accslg_update_block(X,state,g,name,f,steps.(name),opts);
  trials(b)=info.trials; used(b)=info.accepted_step;
  if ~accepted(b)
   failureBlock=name; accepted(b+1:end)=false; break;
  end
 end
 [f,parts]=accslg_objective(X,state,opts);
 if opts.check_finite_each_iter, accslg_assert_finite(state,f); end
 t=tic; stat=accslg_stationarity_residual(X,state,opts); diagnosticTime=diagnosticTime+toc(t);
 h=record(h,it+1,f,parts,stat); h.accepted(it+1,:)=accepted;
 h.line_search_trials(it+1,:)=trials; h.accepted_steps(it+1,:)=used;
 h.next_trial_steps(it+1,:)=[steps.Ac steps.As steps.Zc steps.Zs];

 if opts.record_acc_history || opts.record_iteration_metrics
  t=tic; h=record_metrics(h,it+1,X,state,k,opts); accTime=accTime+toc(t);
 end
 rel=abs(h.obj(it+1)-h.obj(it))/max(1,abs(h.obj(it)));
 h.relative_change(it+1)=rel; h.iteration_seconds(it+1)=toc(iterationClock);
 if opts.verbose, print_iteration(it,f,rel,stat.total,h); end
 if ~all(accepted), status='line_search_failed'; break; end
 if it>=opts.min_iter && rel<opts.tol, status='relative_objective_change'; break; end
end
optWithDiagnostics=toc(tOpt);
optTime=max(0,optWithDiagnostics-(diagnosticTime-initialDiagnosticTime)-(accTime-initialAccTime));
ff=fieldnames(h); for j=1:numel(ff), h.(ff{j})=h.(ff{j})(1:it+1,:); end
h.stat_total_norm=h.stat_total/max(h.stat_total(1),1e-12);
h.stat_raw=h.stat_total; h.stat_norm=h.stat_total_norm; h.stationarity_step=opts.stationarity_step;
h.block_order=names;
h.obj_gap_norm=(h.obj-h.obj(end))/max(abs(h.obj(1)-h.obj(end)),1e-12);
t=tic; active=accslg_active_anchors(state,k,opts); [B,bi]=accslg_build_bipartite(X,state,active,k,opts); bipTime=toc(t);
t=tic; [label,spectralInfo]=accslg_bipartite_spectral_clustering(B,k,opts); specTime=toc(t);
model=struct('state',state,'Ac',{state.Ac},'As',{state.As},'Zc',state.Zc,'Zs',{state.Zs}, ...
 'active',active,'B',B,'bipartite_info',bi,'history',h,'options',opts,'Mc_max',Mc,'Ms_max',Ms, ...
 'n_iter',it,'final_objective',f,'objective_parts',parts,'graph_info',graphInfo, ...
 'consensus_laplacian',L,'compression_info',compInfo,'status',status,'stop_reason',status, ...
 'failed_block',failureBlock,'converged',strcmp(status,'relative_objective_change'),'version',accslg_version());
model.stationarity=stat;
model.provenance=struct('matlab',version,'core',mfilename('fullpath'),'objective',which('accslg_objective'), ...
 'gradient',which('accslg_gradients'),'kmeans',which('kmeans'),'spectral',which('accslg_bipartite_spectral_clustering'));
model.provenance.initialization=state.initialization_info;
model.provenance.spectral_kmeans=spectralInfo;
model.timing=struct('compression',compTime,'preprocessing',preprocessTime,'consensus_graph',graphTime, ...
 'initialization',initTime,'optimization',optTime,'stationarity_diagnostic',diagnosticTime, ...
 'acc_history_evaluation',accTime,'bipartite_graph',bipTime,'spectral_clustering',specTime,'total',toc(wall));
model.diagnostics=accslg_model_diagnostics(state,B,opts);
model.common_row_sum=sum(state.Zc,2);
model.specific_row_sum=cellfun(@(z) sum(z,2),state.Zs,'UniformOutput',false);
end
function h=record(h,i,f,p,s)
h.obj(i)=f; for x={'rec','card','local','global','graph'}, h.(x{1})(i)=p.(x{1}); end
h.stat_total(i)=s.total;
for x={'Ac','As','Zc','Zs'}, h.(['stat_' x{1}])(i)=s.(x{1}); end
end

function h=record_metrics(h,i,X,s,k,o)
% Evaluation must restore RNG: observing a trajectory must not alter it.
prior=rng; cleanup=onCleanup(@() rng(prior)); %#ok<NASGU>
active=accslg_active_anchors(s,k,o); [B,bi]=accslg_build_bipartite(X,s,active,k,o);
labels=accslg_bipartite_spectral_clustering(B,k,o); m=accslg_clustering_metrics(o.eval_labels,labels);
names={'ACC','NMI','Purity','Fscore','Precision','Recall','ARI','Entropy'};
fields={'acc','nmi','purity','fscore','precision','recall','ari','entropy'};
for j=1:numel(names)
 if ~isfield(h,fields{j}), h.(fields{j})=nan(o.max_iter+1,1); end
 h.(fields{j})(i)=m.(names{j});
end
names={'active_common','active_specific','graph_columns','repaired_rows','removed_columns'};
values=[active.mc sum(active.ms) size(B,2) numel(bi.repaired_zero_rows) numel(bi.removed_zero_columns)];
for j=1:numel(names)
 if ~isfield(h,names{j}), h.(names{j})=nan(o.max_iter+1,1); end
 h.(names{j})(i)=values(j);
end
end
function print_iteration(it,f,rel,res,h)
fprintf('  Iter %3d | F %.9g | Rel %.3g | PG %.6g',it,f,rel,res);
if isfield(h,'acc')
 j=it+1;
 fprintf(' | ACC %.6f NMI %.6f Purity %.6f F1 %.6f Precision %.6f Recall %.6f ARI %.6f Entropy %.6f', ...
  h.acc(j),h.nmi(j),h.purity(j),h.fscore(j),h.precision(j),h.recall(j),h.ari(j),h.entropy(j));
end
fprintf('\n');
end




function v=accslg_version()
v='ACCS-LG-v5.2.1-config-excel-2026-11-23';
end




function accslg_assert_finite(state,f)
%ACCS_ASSERT_FINITE Stop immediately when an iterate becomes invalid.
if ~isfinite(f) || any(~isfinite(state.Zc(:)))
    error('Non-finite objective or common assignment encountered.');
end
for v = 1:numel(state.Ac)
    if any(~isfinite(state.Ac{v}(:))) || ...
            any(~isfinite(state.As{v}(:))) || ...
            any(~isfinite(state.Zs{v}(:)))
        error('Non-finite factor encountered in view %d.',v);
    end
end
end




function X=accslg_clean_views(X,opts)
% Finite-value policy is applied BEFORE SVD as well as before normalization.
o=opts; o.preprocess='none'; X=accslg_preprocess_multiview(X,o);
end




function D = accslg_model_diagnostics(state,B,opts)
%ACCS_MODEL_DIAGNOSTICS Summarize feasibility and graph diagnostics.
Ac = state.Ac;
As = state.As;
Zc = state.Zc;
Zs = state.Zs;
D.common_simplex_max_error = ...
    max(abs(sum(Zc,2)-opts.common_simplex_sum));
D.common_min_entry = min(Zc(:));
D.specific_max_row_sum = 0;
D.specific_min_entry = inf;
D.max_common_anchor_norm = 0;
D.max_specific_anchor_norm = 0;

for v = 1:numel(Ac)
    if ~isempty(Ac{v})
        D.max_common_anchor_norm = max(D.max_common_anchor_norm, ...
            max(sqrt(sum(Ac{v}.^2,1))));
    end
    if ~isempty(As{v})
        D.max_specific_anchor_norm = max(D.max_specific_anchor_norm, ...
            max(sqrt(sum(As{v}.^2,1))));
    end
    if ~isempty(Zs{v})
        D.specific_max_row_sum = max(D.specific_max_row_sum, ...
            max(sum(Zs{v},2)));
        D.specific_min_entry = min(D.specific_min_entry,min(Zs{v}(:)));
    end
end

if isinf(D.specific_min_entry)
    D.specific_min_entry = 0;
end
D.graph_min_row_degree = min(sum(B,2));
D.graph_min_col_degree = min(sum(B,1));
D.graph_n_rows = size(B,1);
D.graph_n_columns = size(B,2);
D.all_finite = all(isfinite(Zc(:))) && all(isfinite(B(:)));
for v = 1:numel(Ac)
    D.all_finite = D.all_finite && all(isfinite(Ac{v}(:))) && ...
        all(isfinite(As{v}(:))) && all(isfinite(Zs{v}(:)));
end
end


function ensure_package_paths(rootDir)
% Loading one release must never silently mix its mathematical routines.
subDir=fullfile(rootDir,'subfun');
entries=strsplit(path,pathsep);
if ~any(strcmpi(entries,rootDir)), addpath(rootDir,'-begin'); end
if ~any(strcmpi(entries,subDir)), addpath(subDir,'-begin'); end
files=dir(fullfile(subDir,'*.m'));
names=cell(numel(files)+2,1); wanted=names;
for j=1:numel(files)
 [~,names{j}]=fileparts(files(j).name); wanted{j}=fullfile(subDir,files(j).name);
end
names(end-1:end)={'load_multiview_dataset';'Clustering8Measure_1'};
wanted(end-1:end)={fullfile(rootDir,'load_multiview_dataset.m');fullfile(rootDir,'Clustering8Measure_1.m')};
for pass=1:2
 bad=0;
 for j=1:numel(names)
  actual=which(names{j});
  if ~strcmpi(strrep(actual,'\','/'),strrep(wanted{j},'\','/')), bad=j; break; end
 end
 if bad==0, return; end
 if pass==1
  addpath(rootDir,'-begin'); addpath(subDir,'-begin');
 else
  error('ACCS:PathShadow','%s is shadowed by %s. Run the script in this package folder.',names{bad},actual);
 end
end
end
