function Z = accslg_soft_anchor_assignment(X,C,temp)
%ACCSLG_SOFT_ANCHOR_ASSIGNMENT Numerically stable Gaussian soft assignment.
% X: n-by-d data matrix
% C: m-by-d anchor-center matrix
% Each output row sums to one when C is nonempty.

if isempty(C)
    Z = zeros(size(X,1),0);
    return;
end

if size(X,2) ~= size(C,2)
    error('X and C must have the same feature dimension.');
end

if any(~isfinite(X(:))) || any(~isfinite(C(:)))
    error('X and C must contain finite values.');
end

% Squared Euclidean distances
D = bsxfun(@plus,sum(X.^2,2),sum(C.^2,2)') ...
    - 2*(X*C');
D = max(D,0);

% Adaptive temperature: retain the original definition
if nargin < 3 || isempty(temp)
    nearest = min(D,[],2);
    temp = median(sqrt(max(nearest,0)+eps));

    if ~isfinite(temp) || temp <= 0
        positive = sqrt(D(D > 0 & isfinite(D)));

        if isempty(positive)
            temp = 1;
        else
            temp = median(positive);
        end
    end
end

if ~isscalar(temp) || ~isfinite(temp) || temp <= 0
    error('The soft-assignment temperature must be finite and positive.');
end

% Numerically stable Gaussian softmax
denom = 2*temp^2+eps;

logW = -D/denom;
logW = bsxfun(@minus,logW,max(logW,[],2));

Z = exp(logW);

% Row-wise normalization
rs = sum(Z,2);

if any(rs <= 0) || any(~isfinite(rs))
    error('Numerically invalid soft assignment.');
end

Z = bsxfun(@rdivide,Z,rs);

end
