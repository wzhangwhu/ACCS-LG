function Z = accslg_soft_anchor_assignment(X,C,temp)
%SOFT_ANCHOR_ASSIGNMENT Gaussian soft assignment to anchor centers.
if isempty(C)
    Z = zeros(size(X,1),0);
    return;
end
D = squared_euclidean_distance(X,C);
if nargin < 3 || isempty(temp)
    nearest = min(D,[],2);
    temp = median(sqrt(max(nearest,0)+eps));
    if temp <= 0 || ~isfinite(temp)
        positive = sqrt(D(D>0));
        if isempty(positive)
            temp = 1;
        else
            temp = median(positive);
        end
    end
end
Z = exp(-D/(2*temp^2+eps));
rowSum = sum(Z,2);
bad = rowSum <= realmin;
if any(bad)
    [~,j] = min(D(bad,:),[],2);
    Z(bad,:) = 0;
    rows = find(bad);
    for t = 1:numel(rows)
        Z(rows(t),j(t)) = 1;
    end
    rowSum = sum(Z,2);
end
Z = bsxfun(@rdivide,Z,max(rowSum,eps));
end

function D = squared_euclidean_distance(X,C)
xx = sum(X.^2,2);
cc = sum(C.^2,2)';
D = bsxfun(@plus,xx,cc)-2*(X*C');
D(D < 0) = 0;
end
