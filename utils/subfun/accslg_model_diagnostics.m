function D = accslg_model_diagnostics(state,B,opts)
%ACCS_MODEL_DIAGNOSTICS Summarize feasibility and graph diagnostics.
Ac = state.Ac;
As = state.As;
Zc = state.Zc;
Zs = state.Zs;
D.common_simplex_max_error = ...
    max(abs(sum(Zc,2)-opts.common_simplex_sum));
D.common_min_entry = min(Zc(:));
D.specific_max_row_sum = 0;
D.specific_min_entry = inf;
D.max_common_anchor_norm = 0;
D.max_specific_anchor_norm = 0;

for v = 1:numel(Ac)
    if ~isempty(Ac{v})
        D.max_common_anchor_norm = max(D.max_common_anchor_norm, ...
            max(sqrt(sum(Ac{v}.^2,1))));
    end
    if ~isempty(As{v})
        D.max_specific_anchor_norm = max(D.max_specific_anchor_norm, ...
            max(sqrt(sum(As{v}.^2,1))));
    end
    if ~isempty(Zs{v})
        D.specific_max_row_sum = max(D.specific_max_row_sum, ...
            max(sum(Zs{v},2)));
        D.specific_min_entry = min(D.specific_min_entry,min(Zs{v}(:)));
    end
end

if isinf(D.specific_min_entry)
    D.specific_min_entry = 0;
end
D.graph_min_row_degree = min(sum(B,2));
D.graph_min_col_degree = min(sum(B,1));
D.graph_n_rows = size(B,1);
D.graph_n_columns = size(B,2);
D.all_finite = all(isfinite(Zc(:))) && all(isfinite(B(:)));
for v = 1:numel(Ac)
    D.all_finite = D.all_finite && all(isfinite(Ac{v}(:))) && ...
        all(isfinite(As{v}(:))) && all(isfinite(Zs{v}(:)));
end
end
