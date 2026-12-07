function [f,parts,aux] = accslg_objective(X,state,opts)
%ACCSLG_OBJECTIVE Full ACCS-LG-MVC objective.
V = numel(X);
parts.rec = 0;
E = cell(V,1);
for v = 1:V
    E{v} = state.Zc*state.Ac{v}'-X{v};
    if opts.use_specific && ~isempty(state.Zs{v})
        E{v} = E{v}+state.Zs{v}*state.As{v}';
    end
    parts.rec = parts.rec+0.5*sum(E{v}(:).^2)/V;
end

parts.card = 0;
if opts.use_card && opts.lambda > 0
    parts.card = group_penalty(state.Zc,opts);
    if opts.use_specific
        p = 0;
        for v = 1:V
            if ~isempty(state.Zs{v})
                p = p+group_penalty(state.Zs{v},opts);
            end
        end
        parts.card = parts.card+p/V;
    end
end

parts.local = 0;
parts.global = 0;
parts.graph = 0;
LZ = [];
if opts.use_graph && opts.eta_graph > 0
    L = opts.consensus_laplacian;
    if isempty(L)
        error('Graph regularization is enabled but consensus_laplacian is empty.');
    end
    LZ = L*state.Zc;
    parts.local = sum(state.Zc(:).*LZ(:));
    if opts.tau_global > 0
        parts.global = sum(LZ(:).^2);
    end
    parts.graph = parts.local+opts.tau_global*parts.global;
end

f = parts.rec+opts.lambda*parts.card+opts.eta_graph*parts.graph;
if nargout > 2
    aux.E = E;
    aux.LZ = LZ;
end
end

function value = group_penalty(Z,opts)
r = sqrt(sum(Z.^2,1)+opts.delta_card);
switch opts.card_type
    case 'log'
        value = sum(log1p(r/opts.eps_card));
    case 'l21'
        value = sum(r);
    otherwise
        error('Unknown card_type: %s.',opts.card_type);
end
end
