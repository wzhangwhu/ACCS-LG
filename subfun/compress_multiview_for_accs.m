function [Xc, info] = compress_multiview_for_accs(X, maxDim, seed)
%COMPRESS_MULTIVIEW_FOR_ACCS Low-rank sample embeddings for high-dimensional views.
% Each view remains sample x feature. Views with more than maxDim features are
% replaced by U*S from a truncated SVD, preserving sample-level latent geometry.

if nargin < 2 || isempty(maxDim), maxDim = 50; end
if nargin < 3 || isempty(seed), seed = 20260709; end
prior=rng; restore=onCleanup(@() rng(prior)); %#ok<NASGU>
rng(seed);

Xc = X;
info = struct();
info.originalDims = zeros(1, numel(X));
info.outputDims = zeros(1, numel(X));
info.method = cell(1, numel(X));

for v = 1:numel(X)
    Xv = X{v};
    [n, d] = size(Xv);
    info.originalDims(v) = d;
    r = min([maxDim, n-1, d]);
    if d <= maxDim
        Xc{v} = Xv;
        info.outputDims(v) = d;
        info.method{v} = 'raw';
        continue;
    end

    fprintf('  compress view %d: %d x %d -> %d latent dims\n', v, n, d, r);
    try
        [U, S, ~] = svds(double(Xv), r);
        Z = U * S;
    catch
        [U, S, ~] = svd(full(double(Xv)), 'econ');
        Z = U(:, 1:r) * S(1:r, 1:r);
    end
    Z = real(Z);
    if any(~isfinite(Z(:))), error('ACCS:CompressionFinite','SVD returned non-finite scores.'); end
    Xc{v} = Z;
    info.outputDims(v) = r;
    info.method{v} = 'svds_US';
end
end
