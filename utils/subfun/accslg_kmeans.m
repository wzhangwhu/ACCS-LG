function [label,C] = accslg_kmeans(X,k,opts,seedOffset,stage)
%ACCS_KMEANS Reproducible k-means with a toolbox-free local fallback.
if nargin < 4 || isempty(seedOffset)
    seedOffset = 0;
end
if nargin < 5 || isempty(stage)
    stage = 'spectral';
end
if size(X,1) < k
    error('k=%d exceeds the number of rows %d.',k,size(X,1));
end
if any(~isfinite(X(:)))
    error('K-means input contains non-finite values.');
end

switch lower(stage)
    case 'init'
        replicates = opts.init_replicates;
        maxIter = opts.init_max_iter;
    otherwise
        replicates = opts.kmeans_replicates;
        maxIter = opts.kmeans_max_iter;
end

seed = opts.seed+seedOffset;
rng(seed);
if exist('kmeans','file') == 2
    try
        [label,C] = kmeans(X,k,'Replicates',replicates, ...
            'MaxIter',maxIter,'EmptyAction','singleton','Display','off');
        return;
    catch ME
        warning('ACCS:KmeansFallback', ...
            'MATLAB kmeans failed (%s); using the internal fallback.', ...
            ME.message);
    end
end
[label,C] = fallback_kmeans(X,k,maxIter,seed);
end

function [label,C] = fallback_kmeans(X,k,maxIter,seed)
rng(seed);
n = size(X,1);
C = X(randperm(n,k),:);
label = zeros(n,1);
for it = 1:maxIter
    D = squared_distance(X,C);
    [~,newLabel] = min(D,[],2);
    if it > 1 && all(newLabel == label)
        break;
    end
    label = newLabel;
    minD = min(D,[],2);
    for j = 1:k
        idx = find(label == j);
        if isempty(idx)
            [~,far] = max(minD);
            C(j,:) = X(far,:);
            label(far) = j;
            minD(far) = -inf;
        else
            C(j,:) = mean(X(idx,:),1);
        end
    end
end
end

function D = squared_distance(X,C)
D = bsxfun(@plus,sum(X.^2,2),sum(C.^2,2)')-2*(X*C');
D(D < 0) = 0;
end
