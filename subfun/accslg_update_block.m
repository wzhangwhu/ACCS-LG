function [state,fnew,step,accepted,info]=accslg_update_block(X,state,grad,blockName,fcur,step,opts)
% Five outputs: accepted step, trial count and reason are explicit diagnostics.
step=max(opts.step_min,min(opts.step_max,step)); accepted=false; fnew=fcur;
info=struct('trials',0,'accepted_step',NaN,'last_trial_step',step,'reason','max_backtracking');
for bt=1:opts.bt_max
 [trial,gd]=project_trial(state,state,grad,blockName,step,opts);
 ftrial=accslg_objective(X,trial,opts); info.trials=bt; info.last_trial_step=step;
 if isfinite(ftrial) && ftrial<=fcur+opts.armijo_c*gd+opts.obj_tol_accept
  accepted=true; state=trial; fnew=ftrial; info.accepted_step=step; info.reason='accepted';
  step=max(opts.step_min,min(opts.step_max,step*opts.step_growth)); return;
 end
 if step<=opts.step_min, info.reason='step_floor'; break; end
 step=max(opts.step_min,step*opts.bt_shrink);
end
end
function [trial,gd] = project_trial(trial,state,grad,blockName,step,opts)
gd = 0;
switch lower(blockName)
    case 'ac'
        for v = 1:numel(state.Ac)
            trial.Ac{v} = accslg_project(state.Ac{v}-step*grad.Ac{v}, ...
                'unitball_cols',opts.anchor_radius);
            D = trial.Ac{v}-state.Ac{v};
            gd = gd+sum(grad.Ac{v}(:).*D(:));
        end

    case 'as'
        for v = 1:numel(state.As)
            trial.As{v} = accslg_project(state.As{v}-step*grad.As{v}, ...
                'unitball_cols',opts.anchor_radius);
            D = trial.As{v}-state.As{v};
            gd = gd+sum(grad.As{v}(:).*D(:));
        end

    case 'zc'
        trial.Zc = accslg_project(state.Zc-step*grad.Zc, ...
            'simplex_rows',opts.common_simplex_sum);
        D = trial.Zc-state.Zc;
        gd = sum(grad.Zc(:).*D(:));

    case 'zs'
        for v = 1:numel(state.Zs)
            if isempty(state.Zs{v})
                continue;
            end
            trial.Zs{v} = accslg_project(state.Zs{v}-step*grad.Zs{v}, ...
                'l1ball_rows',opts.specific_l1_radius);
            D = trial.Zs{v}-state.Zs{v};
            gd = gd+sum(grad.Zs{v}(:).*D(:));
        end

    otherwise
        error('Unknown optimization block: %s.',blockName);
end
end
