function [X,Y,S] = load_multiview_dataset(name)
%LOAD_MULTIVIEW_DATASET Load .mat containing X and Y; orient views as nxd.
S = load(name);

if isfield(S,'X')
    X = S.X;
else
    % Heuristic fallback: first cell/numeric variable that is not label-like.
    f = fieldnames(S); X = [];
    for i=1:numel(f)
        val=S.(f{i});
        if iscell(val) || (isnumeric(val) && ndims(val)>=2 && min(size(val))>1)
            X=val; break;
        end
    end
    if isempty(X), error('Could not find multi-view variable X in %s.',name); end
end

if isfield(S,'Y')
    Y = S.Y;
elseif isfield(S,'y')
    Y = S.y;
elseif isfield(S,'gt')
    Y = S.gt;
elseif isfield(S,'true_label')
    Y = S.true_label;
else
    error('Could not find label variable Y/y/gt/truth in %s.',name);
end
Y = Y(:);
[~,~,Y] = unique(Y,'stable');
n = numel(Y);

if ~iscell(X)
    if ndims(X)==3
        V=size(X,3); XX=cell(V,1);
        for v=1:V, XX{v}=X(:,:,v); end
        X=XX;
    else
        X={X};
    end
end
for v=1:numel(X)
    Xv=X{v};
    if size(Xv,1)==n
        % already sample x feature
    elseif size(Xv,2)==n
        Xv=Xv';
    else
        error('View %d dimensions [%d,%d] do not match n=%d labels.', ...
            v,size(Xv,1),size(Xv,2),n);
    end
    X{v}=Xv;
end
end
