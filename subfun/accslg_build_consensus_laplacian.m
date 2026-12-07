function [Lbar,info] = accslg_build_consensus_laplacian(X,opts)
%ACCSLG_BUILD_CONSENSUS_LAPLACIAN Build a sparse multi-view consensus graph.
%
% A self-tuning kNN graph is constructed independently in each preprocessed
% view. The symmetric normalized Laplacians are averaged. The implementation
% uses blockwise distances and never stores an n-by-n dense matrix.

if ~iscell(X) || isempty(X)
    error('X must be a nonempty cell array.');
end
n = size(X{1},1);
V = numel(X);
if n <= 1
    error('At least two samples are required to build a graph.');
end
kGraph = min(opts.graph_k,n-1);
if kGraph < 1
    error('graph_k must be at least 1 and smaller than n.');
end

totalTimer = tic;
Ls = cell(V,1);
viewInfo = cell(V,1);
for v = 1:V
    if size(X{v},1) ~= n
        error('All views must have the same number of samples.');
    end
    [W,wi] = accslg_knn_graph(X{v},kGraph,opts);
    degree = full(sum(W,2));
    invSqrt = 1./sqrt(max(degree,eps));
    Dm = spdiags(invSqrt,0,n,n);
    Ls{v} = speye(n)-Dm*W*Dm;
    Ls{v} = 0.5*(Ls{v}+Ls{v}');
    viewInfo{v} = wi;
    viewInfo{v}.degree_min = min(degree);
    viewInfo{v}.degree_max = max(degree);
    viewInfo{v}.nnz_laplacian = nnz(Ls{v});
end

Lbar = sparse(n,n);
for v = 1:V
    Lbar = Lbar+Ls{v}/V;
end
Lbar = 0.5*(Lbar+Lbar');

info.source = 'built-from-input';
info.n = n;
info.V = V;
info.k = kGraph;
info.view = viewInfo;
info.nnz_laplacian = nnz(Lbar);
info.density = nnz(Lbar)/max(n*n,1);
info.total_time = toc(totalTimer);
end
