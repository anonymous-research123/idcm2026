function [Wv,obj]=GDFS(fea,alpha,beta,gamma,Rho,n,v,c)
%% Flexible structure with consensus information for multi-view feature selection

% fea: 1 x v cell, each fea{num} is (n x d_num)

% ---------------------------
% Initialization
% ---------------------------
Zv      = cell(1, v);
Kv      = cell(1, v);
Diag_Kv = cell(1, v);
Wv      = cell(1, v);
Sv      = cell(1, v);
Dv      = cell(1, v);
D       = cell(1, v);
M       = cell(1, v);
J       = cell(1, v);

P   = ones(v, v);
Q   = ones(v, 1);
d   = zeros(v, 1);
Aeq = ones(1, v);
Beq = 1;
lb  = zeros(v, 1);

MaxIter = 20;
Ssum = 0;
Ls = cell(1, v);

eps_val = 1e-8;
obj = zeros(MaxIter,1);

% ---------------------------
% Build kernel / distance / initialize multipliers
% ---------------------------
for num = 1:v
    Zv{num} = rand(n, n);

    t_values = 1.5;

    % Euclidean distance matrix
    tmp = EuDist2(fea{num}, [], 0);

    % stability for d_max
    d_max = max(tmp(:));
    d_max = max(d_max, 1e-12);

    % Gaussian kernel
    Kv{num} = exp(-tmp ./ (t_values * d_max^2));

    if any(~isfinite(Kv{num}(:)))
        error('GDFS:KernelNaN', ...
            'Kv{%d} contains NaN or Inf. Check distance matrix / d_max.', num);
    end

    % Diagonal matrix and distance matrix
    Diag_Kv{num} = diag(Kv{num});
    Dv{num} = Diag_Kv{num} * ones(1, n) + ones(n, 1) * Diag_Kv{num}' - 2 * Kv{num};

    if any(~isfinite(Dv{num}(:)))
        error('GDFS:DistanceNaN', ...
            'Dv{%d} contains NaN or Inf.', num);
    end

    M{num} = zeros(n, n);  % Lagrange multiplier
    J{num} = zeros(n, n);  % auxiliary variable
end

% ---------------------------
% Initialize W, D, S
% ---------------------------
for num = 1:v
    fea{num} = fea{num}';          % dv x n
    d(num) = size(fea{num}, 1);    % dv

    Wv{num} = randn(d(num), c);
    D{num}  = eye(d(num));

    Sv{num} = constructW_PKN(fea{num}, 5, 1);
    Ssum = Ssum + Sv{num};
end

sX = [n, n, v];
V = 2 * full(sqrt(mean(mean(Ssum)) / c)) * rand(n, c);

rho = 0.3 * n;
max_rho = 1e13;
pho_rho = 1.3;

history.objval = zeros(MaxIter+1,1);

% ---------------------------
% Main loop
% ---------------------------
for iter = 1:MaxIter

    %% update Zv
    for num = 1:v
        temp = Sv{num} - Rho * Dv{num} / beta;
        Zv{num} = temp - temp .* eye(n);
        Zv{num} = Zv{num} - diag(diag(Zv{num}));

        for ii = 1:size(Zv{num}, 2)
            idx = 1:size(Zv{num}, 2);
            idx(ii) = [];
            Zv{num}(ii, idx) = EProjSimplex_new(Zv{num}(ii, idx));
        end

        if any(~isfinite(Zv{num}(:)))
            error('GDFS:ZvNaN', 'Zv{%d} contains NaN or Inf.', num);
        end
    end

    %% update V
    sumwS = 0;
    for num = 1:v
        sumwS = sumwS + 2 * Sv{num};
    end
    [V, ~, ~] = eig1(eye(n) - sumwS, c, 0);

    if any(~isfinite(V(:)))
        error('GDFS:VNaN', 'V contains NaN or Inf after eig1.');
    end

    %% update Sv
    for num = 1:v
        sumSw = 0;
        for num2 = 1:v
            if num2 == num
                continue;
            end
            sumSw = sumSw + Sv{num2};
        end

        intermedia = fea{num}' * Wv{num} * Wv{num}' * fea{num};

        A = 2 * intermedia + (2 + rho + beta) * eye(n);
        B = 2 * (intermedia + V * V' - sumSw) + beta * Zv{num} + rho * J{num} - M{num};

        temp = A \ B;
        Sv{num} = temp - temp .* eye(n);
        Sv{num} = Sv{num} - diag(diag(Sv{num}));

        for ii = 1:size(Sv{num}, 2)
            idx = 1:size(Sv{num}, 2);
            idx(ii) = [];
            Sv{num}(ii, idx) = EProjSimplex_new(Sv{num}(ii, idx));
        end

        if any(~isfinite(Sv{num}(:)))
            error('GDFS:SvNaN', 'Sv{%d} contains NaN or Inf.', num);
        end
    end

    %% update Wv
    for num = 1:v
        LG = (eye(n) - Sv{num});
        LG = LG * LG';              % PSD
        LG = (LG + LG') / 2;        % symmetrize
        LL = LG;

        [Y, ~, ~] = eig1(LL, c, 0);

        if any(~isfinite(Y(:)))
            error('GDFS:YNaN', 'Y contains NaN or Inf in W update, view %d.', num);
        end

        Wv{num} = (fea{num} * fea{num}' + gamma * D{num}) \ (fea{num} * Y);

        Hi = sqrt(sum(Wv{num} .* Wv{num}, 2) + eps_val);
        diagonal = 0.5 ./ Hi;
        D{num} = diag(diagonal);

        if any(~isfinite(Wv{num}(:)))
            error('GDFS:WvNaN', 'Wv{%d} contains NaN or Inf.', num);
        end
    end

    %% update J
    Z_tensor = cat(3, Zv{:});
    M_tensor = cat(3, M{:});

    temp_Z = Z_tensor(:);
    temp_M = M_tensor(:);
    zX = [n, n, v];

    input_G = temp_Z + (1 / rho) * temp_M;

    if any(~isfinite(input_G))
        error('GDFS:NonFiniteInput', ...
            'Input to Gshrink contains NaN or Inf before Gshrink.');
    end

    [j, objZ] = Gshrink(input_G, (n * alpha) / rho, zX, 0, 3);

    if any(~isfinite(j))
        error('GDFS:JNaN', 'Output j from Gshrink contains NaN or Inf.');
    end

    J_tensor = reshape(j, zX);
    for num = 1:v
        J{num} = J_tensor(:, :, num);
    end

    %% update M
    temp_M = temp_M + rho * (temp_Z - j);

    if any(~isfinite(temp_M))
        error('GDFS:NonFiniteMultiplier', ...
            'Updated multiplier temp_M contains NaN or Inf.');
    end

    M_tensor = reshape(temp_M, zX);
    for num = 1:v
        M{num} = M_tensor(:, :, num);
    end

    history.objval(iter + 1) = objZ;

    %% objective
    sumobj = 0;
    sumwS = 0;
    for num = 1:v
        sumwS = sumwS + Sv{num};
    end

    for num = 1:v
        sumobj = sumobj ...
            + 0.5 * beta * norm(Sv{num} - Zv{num}, 'fro')^2 ...
            + gamma * trace(Wv{num}' * D{num} * Wv{num}) ...
            + norm(Wv{num}' * fea{num} - Wv{num}' * fea{num} * Sv{num}, 'fro')^2 ...
            + Rho * trace(Zv{num}' * Dv{num});
    end

    sumobj = sumobj + norm(sumwS - V * V', 'fro')^2 + alpha * objZ;
    obj(iter) = sumobj;

    % stopping criterion
    if iter >= 2
        relchg = abs((obj(iter) - obj(iter-1)) / max(abs(obj(iter)), 1e-12));
        if relchg < 1e-6
            obj = obj(1:iter);
            break;
        end
    end

    rho = min(rho * pho_rho, max_rho);

    disp(iter);
end

plot(obj, 'b-*');

end