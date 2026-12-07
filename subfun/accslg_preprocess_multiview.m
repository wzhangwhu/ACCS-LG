function X = accslg_preprocess_multiview(X,opts)
%PREPROCESS_MULTIVIEW Impute non-finite entries and normalize each view.
for v = 1:numel(X)
    A = double(X{v});
    if isempty(A)
        error('View %d is empty.',v);
    end

    bad = ~isfinite(A);
    if any(bad(:))
        if ~opts.impute_nan
            error('View %d contains NaN or Inf values.',v);
        end
        mu = zeros(1,size(A,2));
        for j = 1:size(A,2)
            z = A(:,j);
            z = z(isfinite(z));
            if isempty(z)
                mu(j) = 0;
            else
                mu(j) = mean(z);
            end
        end
        [ri,ci] = find(bad);
        for t = 1:numel(ri)
            A(ri(t),ci(t)) = mu(ci(t));
        end
    end

    switch lower(opts.preprocess)
        case 'l2'
            nr = sqrt(sum(A.^2,2));
            A = bsxfun(@rdivide,A,max(nr,eps));

        case 'zscore_l2'
            A = bsxfun(@minus,A,mean(A,1));
            sd = std(A,0,1);
            sd(sd < eps) = 1;
            A = bsxfun(@rdivide,A,sd);
            nr = sqrt(sum(A.^2,2));
            A = bsxfun(@rdivide,A,max(nr,eps));

        case 'none'
            % Keep the original scale.

        otherwise
            error('Unknown preprocessing mode: %s.',opts.preprocess);
    end
    X{v} = A;
end
end
