function accslg_assert_finite(state,f)
%ACCS_ASSERT_FINITE Stop immediately when an iterate becomes invalid.
if ~isfinite(f) || any(~isfinite(state.Zc(:)))
    error('Non-finite objective or common assignment encountered.');
end
for v = 1:numel(state.Ac)
    if any(~isfinite(state.Ac{v}(:))) || ...
            any(~isfinite(state.As{v}(:))) || ...
            any(~isfinite(state.Zs{v}(:)))
        error('Non-finite factor encountered in view %d.',v);
    end
end
end
