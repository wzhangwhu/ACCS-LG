function state = accslg_init_state(X,Mc,Ms,opts)
%ACCS_INIT_STATE Joint common initialization and residual-specific fitting.
V = numel(X);
n = size(X{1},1);
state.Ac = cell(V,1);
state.As = cell(V,1);
state.Zs = cell(V,1);

% One joint clustering aligns common-anchor indices across all views.
Hcat = [];
for v = 1:V
    X0 = bsxfun(@minus,X{v},mean(X{v},1));
    q = min([opts.init_pca_dim,size(X0,2),max(1,n-1)]);
    try
        [U,S,~] = svd(X0,'econ');
        q = min(q,size(U,2));
        Hv = U(:,1:q)*S(1:q,1:q);
    catch
        Hv = X0;
        q = size(Hv,2);
    end
    nf = norm(Hv,'fro');
    if nf > 0
        Hv = Hv*sqrt(n)/nf;
    end
    Hcat = [Hcat,Hv/max(sqrt(max(q,1)),1)]; %#ok<AGROW>
end

[~,C] = accslg_kmeans(Hcat,Mc,opts,1,'init');
state.Zc = accslg_project(accslg_soft_anchor_assignment(Hcat,C,opts.soft_temp), ...
    'simplex_rows',opts.common_simplex_sum);
Gc = state.Zc'*state.Zc+opts.init_ridge*eye(Mc);
for v = 1:V
    state.Ac{v} = (X{v}'*state.Zc)/Gc;
    state.Ac{v} = accslg_project(state.Ac{v},'unitball_cols', ...
        opts.anchor_radius);
end

if ~opts.use_specific || Ms <= 0
    for v = 1:V
        state.As{v} = zeros(size(X{v},2),0);
        state.Zs{v} = zeros(n,0);
    end
    return;
end

rho0 = opts.specific_l1_radius*opts.init_specific_fraction;
for v = 1:V
    residual = X{v}-state.Zc*state.Ac{v}';
    [~,Cs] = accslg_kmeans(residual,Ms,opts,100+10*v,'init');
    Ztmp = accslg_soft_anchor_assignment(residual,Cs,opts.soft_temp);
    state.Zs{v} = accslg_project(rho0*Ztmp,'l1ball_rows', ...
        opts.specific_l1_radius);
    Gs = state.Zs{v}'*state.Zs{v}+opts.init_ridge*eye(Ms);
    state.As{v} = (residual'*state.Zs{v})/Gs;
    state.As{v} = accslg_project(state.As{v},'unitball_cols', ...
        opts.anchor_radius);
end
end
