function idx = ufs_alg(name, X, Y, max_fea, param)
if max_fea > size(X, 2)
    m = size(X, 2);
else
    m = max_fea;
end

if size(Y, 2) > 1
    c_num = 2;
else
    c_num = length(unique(Y));
end

switch name
    case 'LBPSO'
        idx = LBPSO(X, m, param);

    case 'MBFS_UMA'
        idx = MBFS_UMA(X, m, param);

    case 'BGLR'
        X_in = X';
        n_select = m;
        n_proj = c_num;
        h = param(1);
        beta = param(2);
        eta = param(3);
        maxIter = 100;
        [~, sorted_idx, ~] = BGLR(X_in, n_select, n_proj, h, beta, eta, maxIter);
        idx = sorted_idx(1:m);

    case 'GDFS'
        X_multi = {X};
        v = 1;
        [n, ~] = size(X);
        c = c_num;
        alpha = param(1);
        beta = param(2);
        gamma = param(3);
        Rho = param(4);
        [Wv, ~] = GDFS(X_multi, alpha, beta, gamma, Rho, n, v, c);
        W = Wv{1};
        score = sum(W.^2, 2);
        [~, sorted_idx] = sort(score, 'descend');
        idx = sorted_idx(1:m);
        idx = idx';

    case 'SDAE'
        lasso_rate = param(1);
        lr = param(2);
        hidden_dim = param(3);
        epochs = param(4);
        [~, sorted_idx] = SDAE(X, hidden_dim, lasso_rate, lr, epochs);
        idx = sorted_idx(1:m);

    case 'RPGSO'
        idx = RPGSO(X, m, param);

    case 'UDFS'
        idx = udfs(X, c_num, param(1), param(2));
        idx = idx(1, 1:m);

    case 'PROP'
        idx = transpose(proposed(X, m));

    otherwise
        error('ufs_alg:UnsupportedAlgorithm', 'Unsupported algorithm: %s', name);
end
end
