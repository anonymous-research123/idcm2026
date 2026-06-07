function idx = MBFS_UMA(X, max_features, param)
%MBFS_UMA Rank text features with unsupervised meaning average scores.
% Adapted from Tutkan et al., Information Processing and Management 52
% (2016), 885-910. X follows this repository's samples-by-features
% convention and may be a raw count BoW matrix or a binary adaptation.

if nargin < 3 || isempty(param)
    param = [];
end

X = sparse(double(X));
X(~isfinite(X) | X < 0) = 0;
[num_documents, num_features] = size(X);
max_features = min(max_features, num_features);

if max_features == 0
    idx = zeros(1, 0);
    return;
end

zero_tolerance = get_param(param, 1, 1e-12);
corpus_length = full(sum(X, 'all'));
document_lengths = full(sum(X, 2));
term_frequencies = full(sum(X, 1))';

scores = zeros(num_features, 1);
[document_index, feature_index, within_document_frequency] = find(X);

if corpus_length > zero_tolerance && ~isempty(document_index)
    length_ratio = corpus_length ./ document_lengths(document_index);
    total_frequency = term_frequencies(feature_index);

    log_combination = gammaln(total_frequency + 1) ...
        - gammaln(within_document_frequency + 1) ...
        - gammaln(total_frequency - within_document_frequency + 1);
    meaning = ((within_document_frequency - 1) .* log(length_ratio) ...
        - log_combination) ./ within_document_frequency;
    meaning(~isfinite(meaning)) = 0;

    scores = accumarray(feature_index, meaning, [num_features, 1], @sum, 0) ...
        / num_documents;
end

% Stable tie-breakers keep zero-score and binary-input rankings reusable.
document_frequency = full(sum(X > 0, 1))';
univariate_mad = full(mean(abs(X - mean(X, 1)), 1))';
[~, ranking] = sortrows( ...
    [-scores, -term_frequencies, -document_frequency, -univariate_mad], ...
    [1, 2, 3, 4]);
idx = reshape(ranking(1:max_features), 1, []);
end

function value = get_param(param, index, default_value)
if numel(param) >= index && isfinite(param(index))
    value = param(index);
else
    value = default_value;
end
end

