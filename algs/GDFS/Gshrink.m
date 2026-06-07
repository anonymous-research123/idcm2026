function [x,objV] = Gshrink(y, rho, sX, dim, mode)

    % y: vectorized tensor
    % rho: shrinkage parameter
    % sX: tensor size, e.g. [n n v]

    if nargin < 4
        dim = 0;
    end
    if nargin < 5
        mode = 3;
    end

    % -------------------------
    % reshape
    % -------------------------
    if prod(sX) ~= numel(y)
        error('Gshrink:SizeMismatch', ...
            'prod(sX)=%d, but numel(y)=%d', prod(sX), numel(y));
    end

    Y = reshape(y, sX);

    if any(~isfinite(Y(:)))
        error('Gshrink:NonFiniteInput', ...
            'Input tensor Y contains NaN or Inf right after reshape.');
    end

    % -------------------------
    % fft along 3rd dimension
    % -------------------------
    Yhat = fft(Y, [], 3);

    if any(~isfinite(Yhat(:)))
        error('Gshrink:NonFiniteFFT', ...
            'Yhat contains NaN or Inf after fft.');
    end

    % -------------------------
    % shrink each frontal slice
    % -------------------------
    W = zeros(size(Yhat));
    objV = 0;

    n3 = size(Yhat, 3);

    for i = 1:n3
        slice_i = full(Yhat(:,:,i));

        if ~ismatrix(slice_i)
            error('Gshrink:InvalidSlice', ...
                'Yhat(:,:,%d) is not 2D. size = [%s]', i, num2str(size(slice_i)));
        end

        if any(~isfinite(slice_i(:)))
            error('Gshrink:NonFiniteSlice', ...
                'Yhat(:,:,%d) contains NaN or Inf before SVD.', i);
        end

        % optional: stabilize tiny asymmetry
        if size(slice_i,1) == size(slice_i,2)
            slice_i = (slice_i + slice_i') / 2;
        end

        [uhat, shat, vhat] = svd(slice_i, 'econ');
        s = diag(shat);
        s2 = max(s - rho, 0);

        r = sum(s2 > 0);
        if r > 0
            W(:,:,i) = uhat(:,1:r) * diag(s2(1:r)) * vhat(:,1:r)';
        else
            W(:,:,i) = zeros(size(slice_i));
        end

        objV = objV + sum(s2);
    end

    % -------------------------
    % inverse fft
    % -------------------------
    X = ifft(W, [], 3);

    if ~isreal(y)
        x = X(:);
    else
        x = real(X(:));
    end

    if any(~isfinite(x(:)))
        error('Gshrink:NonFiniteOutput', ...
            'Output x contains NaN or Inf after ifft.');
    end
end