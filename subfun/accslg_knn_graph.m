function [W,info] = accslg_knn_graph(X,k,opts)
%ACCSLG_KNN_GRAPH Sparse self-tuning kNN graph without n-by-n storage.
%
% X is n-by-d and is expected to be preprocessed. The routine returns a
% symmetric sparse affinity matrix. For each row, only k nearest neighbors
% are retained. Local scale sigma_i is the distance to the kth neighbor.

X = double(X);
[n,d] = size(X);
if any(~isfinite(X(:)))
    error('Graph input contains NaN or Inf.');
end
k = min(max(1,round(k)),n-1);
blockSize = min(max(1,round(opts.graph_block_size)),n);

t = tic;
neighborIndex = zeros(n,k);
neighborD2 = zeros(n,k);
rowNorm2 = sum(X.^2,2);

useKnnsearch = opts.graph_use_knnsearch && exist('knnsearch','file') == 2;
if useKnnsearch
    [idx,dist] = knnsearch(X,X,'K',k+1);
    %     neighborIndex = idx(:,2:end);
    %     neighborD2 = dist(:,2:end).^2;
    for i = 1:n
        nonself = idx(i,:) ~= i;
        js = idx(i,nonself);
        ds = dist(i,nonself);

        if numel(js) < k
            error('Insufficient non-self neighbors.');
        end

        neighborIndex(i,:) = js(1:k);
        neighborD2(i,:) = ds(1:k).^2;
    end
else
    for first = 1:blockSize:n
        last = min(n,first+blockSize-1);
        rows = first:last;
        D2 = bsxfun(@plus,rowNorm2(rows),rowNorm2')-2*(X(rows,:)*X');
        D2 = max(D2,0);
        localRows = (1:numel(rows))';
        D2(sub2ind(size(D2),localRows,rows(:))) = inf;
        [vals,idx] = mink(D2,k,2);
        neighborIndex(rows,:) = idx;
        neighborD2(rows,:) = vals;
    end
end

sigma = sqrt(max(neighborD2(:,end),0));
I = repmat((1:n)',k,1);
J = neighborIndex(:);
D2v = neighborD2(:);

if opts.graph_self_tuning
    den = sigma(I).*sigma(J);
    weights = exp(-D2v./(den+opts.graph_epsilon));
else
    globalScale = median(sigma(sigma > 0));
    if isempty(globalScale) || ~isfinite(globalScale)
        globalScale = 1;
    end
    weights = exp(-D2v/max(globalScale^2,eps));
end
weights(weights < opts.graph_weight_floor) = 0;
W = sparse(I,J,weights,n,n);
W = max(W,W');
W = W-spdiags(diag(W),0,n,n);
W = max(W,0);

% Avoid isolated rows caused by an extreme numerical underflow.
deg = full(sum(W,2));
zeroRows = find(deg <= eps);
for trow = 1:numel(zeroRows)
    i = zeroRows(trow);
    j = neighborIndex(i,1);
    w = max(exp(-neighborD2(i,1)/(sigma(i)*sigma(j)+opts.graph_epsilon)),eps);
    W(i,j) = w;
    W(j,i) = max(W(j,i),w);
end

info.epsilon=opts.graph_epsilon;
info.weight_floor=opts.graph_weight_floor;
info.n = n;
info.d = d;
info.k = k;
info.block_size = blockSize;
info.used_knnsearch = useKnnsearch;
info.nnz = nnz(W);
info.density = nnz(W)/max(n*n,1);
info.local_scale_min = min(sigma);
info.local_scale_median = median(sigma);
info.local_scale_max = max(sigma);
info.total_time = toc(t);
end
