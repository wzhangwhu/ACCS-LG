function [state,fnew,step,accepted] = accslg_update_block( ...
    X,state,grad,blockName,fcur,step,opts)
%ACCS_UPDATE_BLOCK One projected Armijo update for any factor block.
%
% blockName is one of: 'Ac', 'As', 'Zc', 'Zs'. Keeping all four updates
% here removes duplicated line-search code and shortens ACCS_LG_MVC.m.

accepted = false;
ftrial = fcur;
trial = state;

for bt = 1:opts.bt_max
    trial = state;
    [trial,gd] = project_trial(trial,state,grad,blockName,step,opts);
    ftrial = accslg_objective(X,trial,opts);
    if isfinite(ftrial) && ...
            ftrial <= fcur+opts.armijo_c*gd+opts.obj_tol_accept
        accepted = true;
        break;
    end
    step = step*opts.bt_shrink;
    if step < opts.step_min
        break;
    end
end

if accepted
    state = trial;
    fnew = ftrial;
    step = min(opts.step_max,step*opts.step_growth);
else
    fnew = fcur;
    if opts.warn_on_step_floor && step < opts.step_min
        warning('ACCS:StepFloor', ...
            'Step size reached its floor for block %s.',blockName);
    end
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
