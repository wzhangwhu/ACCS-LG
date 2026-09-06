function label = accslg_bipartite_spectral_clustering(B,k,opts)
%BIPARTITE_SPECTRAL_CLUSTERING Cluster samples from a bipartite graph.
[n,m] = size(B); %#ok<ASGLU>
if m < k
    error('Bipartite graph has %d columns < k=%d.',m,k);
end
if any(~isfinite(B(:))) || any(B(:) < 0)
    error('B must be finite and nonnegative.');
end

dx = sum(B,2);
da = sum(B,1);
if any(dx <= 0) || any(da <= 0)
    error('B contains a zero-degree row or column.');
end
S = bsxfun(@rdivide,B,sqrt(dx));
S = bsxfun(@rdivide,S,sqrt(da));
try
    if min(size(S)) > k+2
        [U,~,~] = svds(S,k,'largest');
    else
        [Uall,~,~] = svd(S,'econ');
        U = Uall(:,1:k);
    end
catch
    [Uall,~,~] = svd(S,'econ');
    U = Uall(:,1:k);
end
U = bsxfun(@rdivide,U,max(sqrt(sum(U.^2,2)),eps));
[label,~] = accslg_kmeans(U,k,opts,0,'spectral');
end
