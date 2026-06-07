function idx = RPGSO(X, max_features, param)
%RPGSO Rank text features with random projection and Gram-Schmidt selection.
% Adapted from Wang et al., Neurocomputing 173 (2016), 845-854.
% X follows this repository's samples-by-features convention.

if nargin < 3 || isempty(param)
    param = [];
end

X = double(X);
X(~isfinite(X) | X < 0) = 0;
[num_documents, num_features] = size(X);
max_features = min(max_features, num_features);

if max_features == 0
    idx = zeros(1, 0);
    return;
end

projection_dim = max(1, round(get_param(param, 1, 200)));
projection_dim = min(projection_dim, num_features);
zero_tolerance = get_param(param, 2, 1e-12);

% The paper represents documents as columns. Normalize each document by
% sqrt(nd * (nd - 1)) before constructing the word co-occurrence matrix.
document_lengths = sum(X, 2);
valid_documents = document_lengths > 1;
if ~any(valid_documents)
    idx = fallback_ranking(X, max_features);
    return;
end

X_valid = sparse(X(valid_documents, :));
lengths = document_lengths(valid_documents);
denominators = lengths .* (lengths - 1);
X_normalized = spdiags(1 ./ sqrt(denominators), 0, numel(lengths), numel(lengths)) ...
    * X_valid;

diagonal_adjustment = sum( ...
    spdiags(1 ./ denominators, 0, numel(lengths), numel(lengths)) * X_valid, 1)';
Q = (X_normalized' * X_normalized - spdiags(diagonal_adjustment, 0, ...
    num_features, num_features)) / num_documents;

row_norms = sqrt(sum(Q .^ 2, 2));
valid_rows = row_norms > zero_tolerance;
Q_normalized = spdiags(1 ./ max(row_norms, eps), 0, num_features, num_features) * Q;

R = achlioptas_projection(num_features, projection_dim);
residual = full(Q_normalized * R);
residual(~isfinite(residual)) = 0;

idx = zeros(1, max_features);
selected = false(num_features, 1);
fallback_score = full(row_norms);

for rank_index = 1:max_features
    residual_score = sum(residual .^ 2, 2);
    residual_score(~valid_rows | selected) = -inf;
    [best_score, best_feature] = max(residual_score);

    if ~isfinite(best_score) || best_score <= zero_tolerance
        best_feature = next_fallback_feature(fallback_score, selected);
    end

    idx(rank_index) = best_feature;
    selected(best_feature) = true;

    basis_norm = norm(residual(best_feature, :));
    if basis_norm > zero_tolerance
        basis = residual(best_feature, :) / basis_norm;
        residual = residual - (residual * basis') * basis;
    end
end
end

function value = get_param(param, index, default_value)
if numel(param) >= index && isfinite(param(index))
    value = param(index);
else
    value = default_value;
end
end

function R = achlioptas_projection(num_features, projection_dim)
random_values = rand(num_features, projection_dim);
R = sparse(num_features, projection_dim);
R(random_values < (1 / 6)) = -sqrt(3);
R(random_values > (5 / 6)) = sqrt(3);
end

function best_feature = next_fallback_feature(score, selected)
score = score(:);
score(selected | ~isfinite(score)) = -inf;
[~, best_feature] = max(score);
end

function idx = fallback_ranking(X, max_features)
score = reshape(sum(abs(X), 1), [], 1);
[~, ranking] = sort(score, 'descend');
idx = reshape(ranking(1:max_features), 1, []);
end
