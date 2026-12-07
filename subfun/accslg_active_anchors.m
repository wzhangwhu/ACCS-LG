function active = accslg_active_anchors(state,k,opts)
%ACCSLG_ACTIVE_ANCHORS Contribution screening, manuscript Eqs. (27)-(30).
% If fewer than k common anchors pass, use the k highest common scores.
% No sample-coverage restoration or total-graph supplementation is applied.

Ac = state.Ac;
As = state.As;
Zc = state.Zc;
Zs = state.Zs;
V = numel(Ac);
Mc = size(Zc,2);
if Mc < k
    error('ACCS:CommonBudget', 'The common candidate count must be at least k.');
end

zNorm = sqrt(sum(Zc.^2,1));
a2 = zeros(1,Mc);
for v = 1:V
    a2 = a2+sum(Ac{v}.^2,1);
end
uc = zNorm.*sqrt(a2/V);
thc = max(opts.active_abs_tol,opts.active_rel_tol*max([uc,0]));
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
        us{v} = sqrt(sum(Zs{v}.^2,1)).*sqrt(sum(As{v}.^2,1));
        ths(v) = max(opts.active_abs_tol, ...
            opts.active_rel_tol*max([us{v},0]));
        idxs{v} = find(us{v} >= ths(v) & us{v} > 0);
    end
end

commonTopkFallback = numel(idxc) < k;
if commonTopkFallback
    [~,ord] = sort(uc,'descend');
    idxc = ord(1:k);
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
active.common_topk_fallback = commonTopkFallback;
% Retain legacy output fields; neither legacy operation is performed.
active.supplemented_to_k = false;
active.coverage_added_common = [];
end
