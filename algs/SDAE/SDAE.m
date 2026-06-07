function [w_select, idx] = SDAE(X, hidden_dim, lasso_rate, lr, epochs)
% SDAE: Selective Deep AutoEncoder for Feature Selection
% Inputs:
%   X: Data matrix (n samples x d features)
%   hidden_dim: Dimension of the latent layer
%   lasso_rate: L1 regularization strength for feature selection
%   lr: Learning rate
%   epochs: Number of training epochs
% Output:
%   w_select: Feature importance scores (0 to 1)
%   idx: Sorted feature indices

    [n, d] = size(X);
    
    % Data Normalization (MinMax [0,1] is usually good for AE)
    X = (X - min(X)) ./ (max(X) - min(X) + eps);
    
    %% Phase 1: Pre-train Standard Autoencoder (DAE)
    % Initialize weights
    W1 = randn(d, hidden_dim) * 0.01;
    b1 = zeros(1, hidden_dim);
    W2 = randn(hidden_dim, d) * 0.01;
    b2 = zeros(1, d);
    
    % Adam parameters for Phase 1
    m_W1=0; v_W1=0; m_b1=0; v_b1=0;
    m_W2=0; v_W2=0; m_b2=0; v_b2=0;
    beta1 = 0.9; beta2 = 0.999; epsilon = 1e-8;
    
    % disp('Phase 1: Pre-training Autoencoder...');
    batch_size = min(32, n);
    num_batches = floor(n / batch_size);
    
    for epoch = 1:epochs
        perm = randperm(n);
        total_loss = 0;
        for i = 1:num_batches
            batch_idx = perm((i-1)*batch_size+1 : i*batch_size);
            x_batch = X(batch_idx, :);
            
            % Forward
            h = max(0, x_batch * W1 + b1); % ReLU
            out = h * W2 + b2;             % Linear reconstruction
            
            % Loss (MSE)
            diff = out - x_batch;
            loss = mean(sum(diff.^2, 2));
            total_loss = total_loss + loss;
            
            % Backward
            grad_out = 2 * diff / batch_size;
            grad_W2 = h' * grad_out;
            grad_b2 = sum(grad_out, 1);
            
            grad_h = grad_out * W2';
            grad_h(h <= 0) = 0; % ReLU derivative
            
            grad_W1 = x_batch' * grad_h;
            grad_b1 = sum(grad_h, 1);
            
            % Update (Adam)
            [W1, m_W1, v_W1] = adam_update(W1, grad_W1, m_W1, v_W1, lr, beta1, beta2, epsilon, i);
            [b1, m_b1, v_b1] = adam_update(b1, grad_b1, m_b1, v_b1, lr, beta1, beta2, epsilon, i);
            [W2, m_W2, v_W2] = adam_update(W2, grad_W2, m_W2, v_W2, lr, beta1, beta2, epsilon, i);
            [b2, m_b2, v_b2] = adam_update(b2, grad_b2, m_b2, v_b2, lr, beta1, beta2, epsilon, i);
        end
        % if mod(epoch, 50) == 0, fprintf('Epoch %d, Loss: %.4f\n', epoch, total_loss/num_batches); end
    end
    
    % Get Target Encodings (Latent Representations)
    Target_H = max(0, X * W1 + b1); 
    
    %% Phase 2: Train Selection Layer (Distillation)
    % Initialize Selection Layer weights (approx 1)
    w_s = ones(1, d) * 0.99; 
    
    % Student Encoder weights (Copy from Phase 1)
    W1_s = W1; b1_s = b1;
    
    % Adam parameters for Phase 2
    m_ws=0; v_ws=0; m_W1s=0; v_W1s=0; m_b1s=0; v_b1s=0;
    
    % disp('Phase 2: Training Selection Layer...');
    for epoch = 1:epochs
        perm = randperm(n);
        for i = 1:num_batches
            batch_idx = perm((i-1)*batch_size+1 : i*batch_size);
            x_batch = X(batch_idx, :);
            target_h_batch = Target_H(batch_idx, :);
            
            % Forward Student
            % 1. Selective Layer: x_masked = x * w_s
            x_masked = x_batch .* w_s; 
            
            % 2. Encoder
            h_s = max(0, x_masked * W1_s + b1_s);
            
            % Loss: MSE(Target - Student) + Lasso(w_s)
            diff = h_s - target_h_batch;
            % loss = mean(sum(diff.^2, 2)) + lasso_rate * sum(abs(w_s));
            
            % Backward
            grad_h_s = 2 * diff / batch_size;
            
            grad_h_s(h_s <= 0) = 0; % ReLU derivative
            
            grad_W1_s = x_masked' * grad_h_s;
            grad_b1_s = sum(grad_h_s, 1);
            
            grad_x_masked = grad_h_s * W1_s';
            
            % Gradient for w_s
            grad_w_s = sum(grad_x_masked .* x_batch, 1) + lasso_rate * sign(w_s);
            
            % Update
            [W1_s, m_W1s, v_W1s] = adam_update(W1_s, grad_W1_s, m_W1s, v_W1s, lr, beta1, beta2, epsilon, i);
            [b1_s, m_b1s, v_b1s] = adam_update(b1_s, grad_b1_s, m_b1s, v_b1s, lr, beta1, beta2, epsilon, i);
            [w_s, m_ws, v_ws] = adam_update(w_s, grad_w_s, m_ws, v_ws, lr, beta1, beta2, epsilon, i);
            
            % Constraint: Clip w_s to [0, 1]
            w_s = max(0, min(1, w_s));
        end
    end
    
    %% Output
    w_select = w_s;
    [~, idx] = sort(w_select, 'descend');
end

function [theta, m, v] = adam_update(theta, grad, m, v, lr, beta1, beta2, epsilon, t)
    m = beta1 * m + (1 - beta1) * grad;
    v = beta2 * v + (1 - beta2) * (grad.^2);
    m_hat = m / (1 - beta1^t);
    v_hat = v / (1 - beta2^t);
    theta = theta - lr * m_hat ./ (sqrt(v_hat) + epsilon);
end