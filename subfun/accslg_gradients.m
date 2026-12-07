function grad = accslg_gradients(X,state,opts)
%ACCSLG_GRADIENTS Gradients of the ACCS-LG-MVC objective.
V = numel(X);
[~,~,aux] = accslg_objective(X,state,opts);

grad.Ac = cell(V,1);
grad.As = cell(V,1);
grad.Zs = cell(V,1);
grad.Zc = zeros(size(state.Zc));

for v = 1:V
    Ev = aux.E{v};
    grad.Ac{v} = Ev'*state.Zc/V;
    grad.Zc = grad.Zc+Ev*state.Ac{v}/V;
    if opts.use_specific && ~isempty(state.Zs{v})
        grad.As{v} = Ev'*state.Zs{v}/V;
        grad.Zs{v} = Ev*state.As{v}/V;
    else
        grad.As{v} = zeros(size(state.As{v}));
        grad.Zs{v} = zeros(size(state.Zs{v}));
    end
end

if opts.use_card && opts.lambda > 0
    grad.Zc = grad.Zc+opts.lambda*group_gradient(state.Zc,opts);
    if opts.use_specific
        for v = 1:V
            if ~isempty(state.Zs{v})
                grad.Zs{v} = grad.Zs{v}+ ...
                    (opts.lambda/V)*group_gradient(state.Zs{v},opts);
            end
        end
    end
end

if opts.use_graph && opts.eta_graph > 0
    L = opts.consensus_laplacian;
    LZ = aux.LZ;
    Ggraph = 2*LZ;
    if opts.tau_global > 0
        Ggraph = Ggraph+2*opts.tau_global*(L*LZ);
    end
    grad.Zc = grad.Zc+opts.eta_graph*Ggraph;
end
end

function G = group_gradient(Z,opts)
r = sqrt(sum(Z.^2,1)+opts.delta_card);
switch opts.card_type
    case 'log'
        w = 1./(r.*(opts.eps_card+r));
    case 'l21'
        w = 1./r;
    otherwise
        error('Unknown card_type: %s.',opts.card_type);
end
G = bsxfun(@times,Z,w);
end
