function [X,Y,meta] = accslg_load_multiview_dataset(nameOrFile)
%LOAD_MULTIVIEW_DATASET Load a .mat multi-view data set robustly.
%
% Supported label variable names:
%   Y, y, gt, truth, label, labels, gnd
%
% Supported view containers:
%   X, views, data
%
% Each returned X{v} is sample-by-feature.

if exist(nameOrFile,'file') == 2
    fileName = nameOrFile;
elseif exist([nameOrFile,'.mat'],'file') == 2
    fileName = [nameOrFile,'.mat'];
else
    error('Cannot find dataset file: %s.',nameOrFile);
end

S = load(fileName);
viewNames = {'X','views','data'};
X = [];
usedViewName = '';
for i = 1:numel(viewNames)
    if isfield(S,viewNames{i})
        X = S.(viewNames{i});
        usedViewName = viewNames{i};
        break;
    end
end
if isempty(X)
    error('Dataset %s must contain X, views, or data.',fileName);
end

labelNames = {'Y','y','gt','truth','true_label','labels','gnd'};
Y = [];
usedLabelName = '';
for i = 1:numel(labelNames)
    if isfield(S,labelNames{i})
        Y = S.(labelNames{i});
        usedLabelName = labelNames{i};
        break;
    end
end
if isempty(Y)
    error('No supported label vector was found in %s.',fileName);
end

Y = Y(:);
[~,~,Y] = unique(Y,'stable');
n = numel(Y);

if ~iscell(X)
    if ndims(X) == 3
        tmp = cell(size(X,3),1);
        for v = 1:size(X,3)
            tmp{v} = X(:,:,v);
        end
        X = tmp;
    else
        X = {X};
    end
end

for v = 1:numel(X)
    A = X{v};
    if size(A,1) == n
        X{v} = A;
    elseif size(A,2) == n
        X{v} = A';
    else
        error('View %d in %s does not match label count %d.',v,fileName,n);
    end
end

meta.file = fileName;
meta.view_variable = usedViewName;
meta.label_variable = usedLabelName;
meta.n = n;
meta.V = numel(X);
meta.dims = cellfun(@(A) size(A,2),X);
meta.k = numel(unique(Y));
end
