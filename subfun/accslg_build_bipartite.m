function [B,info] = accslg_build_bipartite( ...
    X,state,active,k,opts)
%ACCS_BUILD_BIPARTITE Build and sanitize the final sample-anchor graph.
%
% Zero graph rows are never filled uniformly. The function first restores
% the strongest unthresholded common assignment. If that value is zero, it
% connects the sample to the nearest active common anchor measured across
% all preprocessed views.

Ac = state.Ac;
Zc = state.Zc;
Zs = state.Zs;

V = numel(Zs);
if isempty(opts.specific_graph_weight)
    eta = 1/sqrt(max(V,1));
else
    eta = opts.specific_graph_weight;
end

blocks = {};
names = {};
maps = {};

if opts.use_active_only_for_clustering
    if ~isempty(active.idxc)
        blocks{end+1} = Zc(:,active.idxc); %#ok<AGROW>
        names{end+1} = 'common'; %#ok<AGROW>
        maps{end+1} = active.idxc; %#ok<AGROW>
    end
    for v = 1:V
        if ~isempty(active.idxs{v})
            blocks{end+1} = eta*Zs{v}(:,active.idxs{v}); %#ok<AGROW>
            names{end+1} = sprintf('specific_%d',v); %#ok<AGROW>
            maps{end+1} = active.idxs{v}; %#ok<AGROW>
        end
    end
else
    blocks = {Zc};
    names = {'common'};
    maps = {1:size(Zc,2)};
    for v = 1:V
        if ~isempty(Zs{v})
            blocks{end+1} = eta*Zs{v}; %#ok<AGROW>
            names{end+1} = sprintf('specific_%d',v); %#ok<AGROW>
            maps{end+1} = 1:size(Zs{v},2); %#ok<AGROW>
        end
    end
end

if isempty(blocks)
    error('No positive anchor block is available for clustering.');
end

Braw = [blocks{:}];
if any(~isfinite(Braw(:))) || any(Braw(:) < -1e-12)
    error('The bipartite graph contains invalid values.');
end
Braw(Braw < 0) = 0;

% Remove zero-degree columns instead of retaining artificial anchors.
colDegree = sum(Braw,1);
keep = colDegree > opts.graph_col_tol;
removedZeroColumns = find(~keep);
B = Braw(:,keep);

if size(B,2) < k
    error(['After zero-degree-column removal, the graph has %d columns < k=%d. ' ...
        'Reduce active thresholds or cardinality regularization.'], ...
        size(B,2),k);
end

% Locate the common block in raw and sanitized graph coordinates.
commonBlockPosition = find(strcmp(names,'common'),1);
if isempty(commonBlockPosition)
    error('The final graph must contain a common-anchor block.');
end
rawOffset = 0;
for q = 1:commonBlockPosition-1
    rawOffset = rawOffset+size(blocks{q},2);
end
nCommonRaw = size(blocks{commonBlockPosition},2);
rawCommonColumns = rawOffset+(1:nCommonRaw);
keptCommonMask = keep(rawCommonColumns);
if ~any(keptCommonMask)
    error('All active common-anchor columns were removed as zero-degree columns.');
end
rawToKept = cumsum(keep);

% Repair any remaining zero row using actual assignments or nearest anchors.
rowDegree = sum(B,2);
zeroRows = find(rowDegree <= opts.graph_row_tol);
if ~isempty(zeroRows) && strcmp(opts.graph_zero_row_policy,'error')
 error('ACCS:ZeroGraphRow','Screening leaves %d zero-degree samples.',numel(zeroRows));
end
repairedRows = [];
repairMethod = cell(numel(zeroRows),1);
for t = 1:numel(zeroRows)
    i = zeroRows(t);
    commonVals = blocks{commonBlockPosition}(i,:);
    commonVals(~keptCommonMask) = -inf;
    [val,jRawCommon] = max(commonVals);

    if isfinite(val) && val > opts.graph_row_tol
        rawCol = rawCommonColumns(jRawCommon);
        keptCol = rawToKept(rawCol);
        B(i,keptCol) = val;
        repairMethod{t} = 'unthresholded-common-assignment';
    else
        candidateLocal = find(keptCommonMask);
        candidateAnchorIndex = maps{commonBlockPosition}(candidateLocal);
        dist = zeros(1,numel(candidateAnchorIndex));
        for v = 1:numel(X)
            centers = Ac{v}(:,candidateAnchorIndex)';
            dif = bsxfun(@minus,centers,X{v}(i,:));
            dist = dist+sum(dif.^2,2)'/numel(X);
        end
        [~,bestLocal] = min(dist);
        jRawCommon = candidateLocal(bestLocal);
        rawCol = rawCommonColumns(jRawCommon);
        keptCol = rawToKept(rawCol);
        B(i,keptCol) = opts.common_simplex_sum;
        repairMethod{t} = 'nearest-active-common-anchor';
    end
    repairedRows(end+1) = i; %#ok<AGROW>
end

if opts.normalize_bipartite_rows
    rs = sum(B,2);
    B = bsxfun(@rdivide,B,max(rs,eps));
end

if any(~isfinite(B(:))) || any(B(:) < -1e-12)
    error('Sanitized bipartite graph is invalid.');
end
if any(sum(B,1) <= opts.graph_col_tol)
    error('Zero-degree graph columns remain after sanitization.');
end
if any(sum(B,2) <= opts.graph_row_tol)
    error('Zero-degree graph rows remain after sanitization.');
end

info.block_names = names;
info.block_anchor_indices = maps;
info.raw_n_columns = size(Braw,2);
info.n_columns = size(B,2);
info.keep_mask = keep;
info.removed_zero_columns = removedZeroColumns;
info.repaired_zero_rows = repairedRows;
info.repair_method = repairMethod;
info.specific_graph_weight = eta;
info.active = active;
end
