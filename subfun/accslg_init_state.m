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
        [U,S,~] = svd(full(X0),'econ');
        q = min(q,size(U,2));
        Hv = U(:,1:q)*S(1:q,1:q);
        assert(all(isfinite(Hv(:))),'Non-finite initialization score matrix.');
    catch ME
        error('ACCS:InitializationSVD','Initialization SVD failed in view %d: %s',v,ME.message);
    end
    nf = norm(Hv,'fro');
    if nf > 0
        Hv = Hv*sqrt(n)/nf;
    end
    Hcat = [Hcat,Hv/max(sqrt(max(q,1)),1)]; %#ok<AGROW>
end

[~,C,commonInfo] = accslg_kmeans(Hcat,Mc,opts,1,'init');
state.initialization_info=struct('common',commonInfo,'specific',{cell(V,1)});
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
    [~,Cs,specificInfo] = accslg_kmeans(residual,Ms,opts,100+10*v,'init');
    state.initialization_info.specific{v}=specificInfo;
    Ztmp = accslg_soft_anchor_assignment(residual,Cs,opts.soft_temp);
    state.Zs{v} = accslg_project(rho0*Ztmp,'l1ball_rows', ...
        opts.specific_l1_radius);
    Gs = state.Zs{v}'*state.Zs{v}+opts.init_ridge*eye(Ms);
    state.As{v} = (residual'*state.Zs{v})/Gs;
    state.As{v} = accslg_project(state.As{v},'unitball_cols', ...
        opts.anchor_radius);
end
end
