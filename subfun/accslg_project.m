function X = accslg_project(Y,kind,radius)
%ACCS_PROJECT Project a matrix onto an ACCS-MVC feasible set.
switch lower(kind)
    case 'simplex_rows'
        X = simplex_rows(Y,radius);
    case 'l1ball_rows'
        X = nonnegative_l1ball_rows(Y,radius);
    case 'unitball_cols'
        X = unit_ball_cols(Y,radius);
    otherwise
        error('Unknown projection kind: %s.',kind);
end
end

function X = simplex_rows(Y,s)
if isempty(Y)
    X = Y;
    return;
end
[n,m] = size(Y);
X = zeros(n,m);
for i = 1:n
    y = Y(i,:);
    u = sort(y,'descend');
    cssv = cumsum(u)-s;
    rho = find(u-cssv./(1:m)>0,1,'last');
    if isempty(rho)
        theta = cssv(1);
    else
        theta = cssv(rho)/rho;
    end
    X(i,:) = max(y-theta,0);
end
end

function X = nonnegative_l1ball_rows(Y,radius)
if isempty(Y)
    X = Y;
    return;
end
X = max(Y,0);
outside = sum(X,2) > radius+1e-12;
if any(outside)
    X(outside,:) = simplex_rows(Y(outside,:),radius);
end
X(X < 0) = 0;
rs = sum(X,2);
outside = rs > radius+1e-10;
if any(outside)
    X(outside,:) = bsxfun(@times,X(outside,:), ...
        radius./max(rs(outside),eps));
end
end

function A = unit_ball_cols(A,radius)
if isempty(A)
    return;
end
nr = vecnorm(A,2,1);
outside=nr>radius;
A(:,outside)=radius*bsxfun(@rdivide,A(:,outside),nr(outside));
end
