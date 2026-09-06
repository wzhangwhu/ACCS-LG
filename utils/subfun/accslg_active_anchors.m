function active = accslg_active_anchors(state,k,opts)
%ACCS_ACTIVE_ANCHORS Select positive-contribution anchors with row coverage.
Ac = state.Ac;
As = state.As;
Zc = state.Zc;
Zs = state.Zs;
V = numel(Ac);
Mc = size(Zc,2);

zNorm = sqrt(sum(Zc.^2,1));
a2 = zeros(1,Mc);
for v = 1:V
    a2 = a2+sum(Ac{v}.^2,1);
end
aNorm = sqrt(a2/max(V,1));
uc = zNorm.*aNorm;

thc = max(opts.active_abs_tol, ...
    opts.active_rel_tol*max([uc,0]));
idxc = find(uc >= thc & uc > 0);

idxs = cell(V,1);
us = cell(V,1);
ths = zeros(V,1);
for v = 1:V
    if isempty(Zs{v})
        us{v} = zeros(1,0);
        idxs{v} = zeros(1,0);
        ths(v) = 0;
    else
        us{v} = sqrt(sum(Zs{v}.^2,1)).* ...
            sqrt(sum(As{v}.^2,1));
        ths(v) = max(opts.active_abs_tol, ...
            opts.active_rel_tol*max([us{v},0]));
        idxs{v} = find(us{v} >= ths(v) & us{v} > 0);
    end
end

% Keep at least k positive common anchors whenever possible. This makes
% spectral clustering robust without supplementing zero-contribution columns.
positiveCommon = find(uc > 0);
if numel(idxc) < min(k,numel(positiveCommon))
    [~,ord] = sort(uc(positiveCommon),'descend');
    need = min(k,numel(positiveCommon));
    selectedCommon = positiveCommon(ord(1:need));
    idxc = unique([idxc(:);selectedCommon(:)])';
end

% Ensure that thresholding does not remove every positive common edge of a
% sample. The row's strongest original common anchor is restored if needed.
coverageAdded = [];
covered = sum(Zc(:,idxc),2) > opts.coverage_tol;
uncovered = find(~covered);
for t = 1:numel(uncovered)
    i = uncovered(t);
    [val,j] = max(Zc(i,:));
    if val > 0 && uc(j) > 0
        idxc = unique([idxc(:);j])';
        coverageAdded(end+1) = j; %#ok<AGROW>
    end
end

% If the total graph still has fewer than k columns, add only unselected
% positive-contribution candidates in descending order.
count = numel(idxc)+sum(cellfun(@numel,idxs));
supplemented = false;
if count < k
    entries = [];
    for j = 1:numel(uc)
        if uc(j) > 0 && ~ismember(j,idxc)
            entries = [entries;uc(j),1,j]; %#ok<AGROW>
        end
    end
    for v = 1:V
        for j = 1:numel(us{v})
            if us{v}(j) > 0 && ~ismember(j,idxs{v})
                entries = [entries;us{v}(j),v+1,j]; %#ok<AGROW>
            end
        end
    end
    if ~isempty(entries)
        [~,ord] = sort(entries(:,1),'descend');
        for q = 1:numel(ord)
            row = entries(ord(q),:);
            if row(2) == 1
                idxc = unique([idxc(:);row(3)])';
            else
                v = row(2)-1;
                idxs{v} = unique([idxs{v}(:);row(3)])';
            end
            count = numel(idxc)+sum(cellfun(@numel,idxs));
            if count >= k
                break;
            end
        end
    end
    supplemented = true;
end

count = numel(idxc)+sum(cellfun(@numel,idxs));
if count < k
    error(['Only %d positive-contribution anchor columns remain, but k=%d. ' ...
        'Increase Mc_max/Ms_max, reduce lambda, or reduce active thresholds.'], ...
        count,k);
end

active.idxc = sort(idxc);
active.idxs = cellfun(@sort,idxs,'UniformOutput',false);
active.uc = uc;
active.us = us;
active.threshold_common = thc;
active.threshold_specific = ths;
active.mc = numel(active.idxc);
active.ms = cellfun(@numel,active.idxs)';
active.total = active.mc+sum(active.ms);
active.supplemented_to_k = supplemented;
active.coverage_added_common = unique(coverageAdded);
end
