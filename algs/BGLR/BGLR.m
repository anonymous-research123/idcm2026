function [W, idx, lossFun] = BGLR(X, n_select, n_proj, h, beta, eta, maxIter)
    %% Inputs:
    %    X: Data matrix (d x n)
    %    n_select: Number of features to select
    %    n_proj: Projection dimension
    %    h: Number of anchors
    %    beta, eta: Regularization parameters
    %    maxIter: Maximum iterations
    %% Output:
    %    W: Projection matrix
    %    idx: Feature indices sorted by importance
    
    %% Initialization
    [d, n] = size(X);
    
    % [Critical Fix] Ensure anchors (h) do not exceed samples (n)
    if h > n
        h = n;
    end
    
    % Initialize W (d x n_proj)
    W = rand(d, n_proj);
    
    P = zeros(n, h);
    lossFun = zeros(1, maxIter);
    E1 = zeros(n, n); 
    E2 = zeros(h, h); 
    I = eye(d);
    
    % Calculate similarity (Feature Correlation)
    feat_norms = sqrt(sum(X.^2, 2)); 
    feat_norms(feat_norms < eps) = eps; 
    
    X_norm = bsxfun(@rdivide, X, feat_norms);
    featuresX = X_norm'; 
    
    S1 = featuresX' * featuresX; 
    S1 = S1 - diag(diag(S1));    

    %% Anchor Selection
    [Z] = get_Bipartite(X, h); 

    %% Iterative Update
    for i = 1:maxIter
        
        %% Update P
        parfor r = 1:n
            x_proj = W' * X(:, r); 
            
            temp_dist_sum = 0;
            for l = 1:h
                z_proj = W' * Z(:, l);
                temp_dist_sum = temp_dist_sum + exp(-(norm(x_proj - z_proj, 2)^2) / eta);
            end
            di_val = temp_dist_sum;
            
            row_P = zeros(1, h);
            for j = 1:h
                z_proj_j = W' * Z(:, j);
                num = exp(-(norm(x_proj - z_proj_j, 2)^2) / eta);
                row_P(j) = num / (di_val + eps);
            end
            P(r, :) = row_P;
        end

        %% Update W
        new_X = [X Z];   
        S = [E1 P; P' E2];
        [L_S] = Lap(S); 
        
        I1_mat = ones(d, d);
        
        A_X = new_X * L_S * new_X' + beta * S1 * I1_mat;
        A_X(isnan(A_X) | isinf(A_X)) = 1; 
        
        [~, u] = eig(A_X);
        lambda_val = real(max(diag(u)));
        G = lambda_val * I - A_X;
        
        % Feature Selection Logic
        if(rank(G) <= n_proj)
            Q1 = zeros(d, n_select);
            [~, idx1] = sort(diag(G), 'descend'); 
            for s = 1:n_select
                Q1(idx1(s), s) = 1;
            end
            M1 = Q1' * G * Q1;
            try
                [U1, ~] = eigs(M1, n_proj, 'lm');
            catch
                [U1, ~] = eig(M1);
                U1 = U1(:, 1:n_proj);
            end
            W = Q1 * U1;
        else 
            % Iterative refinement
            for time = 1:20
                denom = W' * G * W;
                if rcond(denom) < 1e-12
                    inv_term = pinv(denom);
                else
                    inv_term = inv(denom);
                end
                
                E_mat = G * W * inv_term * W' * G;
                
                Q2 = zeros(d, n_select);
                [~, idx2] = sort(diag(E_mat), 'descend');
                for s = 1:n_select
                    Q2(idx2(s), s) = 1;
                end
                M2 = Q2' * G * Q2;
                try
                    [U2, ~] = eigs(M2, n_proj, 'lm');
                catch
                    [U2, ~] = eig(M2);
                    U2 = U2(:, 1:n_proj);
                end
                W = real(Q2 * U2);
            end
        end

        %% Calculate Loss
        tem1 = beta * trace(W' * S1 * I1_mat * W);
        tem2 = trace(W' * new_X * L_S * new_X' * W);
        tem3 = eta * P .* log(P + eps); 
        lossFun(i) = tem1 + tem2 + sum(tem3, 'all');
        
        if(i > 10)
            if(abs((lossFun(i) - lossFun(i-1))) / (abs(lossFun(i)) + eps) < 1e-5)
                break;
            end
        end  
    end
    
    %% Score and Rank
    feature_scores = sum(W.^2, 2);
    [~, idx] = sort(feature_scores, 'descend');
    idx = idx(:)'; 
end

%% ==========================================
%% Subfunctions
%% ==========================================

function [Z] = get_Bipartite(X, h)
    % Generates Anchor points Z
    [~, n] = size(X);
    
    % [Fix] If samples are fewer than requested anchors, use all samples
    if h >= n
        Z = X; 
        return;
    end

    try
        [~, C] = kmeans(X', h, 'MaxIter', 100, 'Replicates', 1, 'Display', 'off');
        Z = C';
    catch
        % Fallback
        rand_idx = randperm(n, h);
        Z = X(:, rand_idx);
    end
end

function [L] = Lap(W)
    % Calculates the Laplacian Matrix L = D - W
    D = diag(sum(W, 2));
    L = D - W;
end