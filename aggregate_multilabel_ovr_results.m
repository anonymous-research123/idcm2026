clear; clc;

% Merge one-vs-rest text experiment results into the existing JSON summary.
% Label-level task folders such as Enron_label_005.mat are aggregated back
% to their source dataset name, e.g. Enron, by macro-averaging across labels.
addpath('tool');

base_dir = './results_ml';
target_json = 'results_ml_summary.json';
output_json_name = 'results_ml_summary';

num_features_for_classifiers = 5;
max_search_features = 300;
remove_datasets = {};

if exist(target_json, 'file')
    results = loadStructFromJSON(target_json);
else
    results = struct();
end

% Remove legacy text datasets that should no longer be part of this summary.
for i = 1:numel(remove_datasets)
    key = matlab.lang.makeValidName(remove_datasets{i});
    if isfield(results, key)
        results = rmfield(results, key);
        fprintf('Removed dataset from JSON: %s\n', key);
    end
end

task_dirs = dir(base_dir);
ovr_results = struct();

for i = 1:numel(task_dirs)
    task_name = task_dirs(i).name;
    if ~task_dirs(i).isdir || startsWith(task_name, '.')
        continue;
    end

    tokens = regexp(task_name, '^(.*)_label_(\d+)\.mat$', 'tokens', 'once');
    if isempty(tokens)
        fprintf('[Skip] Not an OvR task folder: %s\n', task_name);
        continue;
    end

    source_key = matlab.lang.makeValidName(tokens{1});
    label_index = str2double(tokens{2});
    task_path = fullfile(base_dir, task_name);
    algorithms = dir(task_path);

    fprintf('\nProcessing OvR task: %s (source=%s, label=%d)\n', ...
        task_name, source_key, label_index);

    for j = 1:numel(algorithms)
        algorithm_name = algorithms(j).name;
        if ~algorithms(j).isdir || startsWith(algorithm_name, '.')
            continue;
        end

        algorithm_path = fullfile(task_path, algorithm_name);
        mat_files = dir(fullfile(algorithm_path, '*.mat'));
        if isempty(mat_files)
            fprintf('  [Skip] %s has no result .mat files.\n', algorithm_name);
            continue;
        end

        fprintf('  > Aggregating %s (%d files)\n', algorithm_name, numel(mat_files));
        task_metrics = calculate_algorithm_metrics( ...
            algorithm_path, mat_files, num_features_for_classifiers, ...
            max_search_features);

        algorithm_key = matlab.lang.makeValidName(algorithm_name);
        if ~isfield(ovr_results, source_key)
            ovr_results.(source_key) = struct();
        end
        if ~isfield(ovr_results.(source_key), algorithm_key)
            ovr_results.(source_key).(algorithm_key) = struct();
        end

        ovr_results.(source_key).(algorithm_key) = append_task_metrics( ...
            ovr_results.(source_key).(algorithm_key), task_metrics, label_index);
    end
end

source_names = fieldnames(ovr_results);
for i = 1:numel(source_names)
    source_key = source_names{i};
    algorithm_names = fieldnames(ovr_results.(source_key));

    if ~isfield(results, source_key)
        results.(source_key) = struct();
    end

    for j = 1:numel(algorithm_names)
        algorithm_key = algorithm_names{j};
        results.(source_key).(algorithm_key) = summarize_label_macro( ...
            ovr_results.(source_key).(algorithm_key));
    end
end

saveStructAsJSON(output_json_name, results);
fprintf('Saved multi-label OvR summary: %s\n', target_json);

function task_metrics = calculate_algorithm_metrics( ...
    algorithm_path, mat_files, num_features_for_classifiers, max_search_features)

eval_metrics = struct( ...
    'gini', [], ...
    'uniqueness', [], ...
    'pdp', [], ...
    'ent_rat', [], ...
    'time', [], ...
    'mi', [], ...
    'nmi', [], ...
    'table_acc_nb', [], ...
    'table_acc_tree', [], ...
    'min_feat', []);

for k = 1:numel(mat_files)
    file_path = fullfile(algorithm_path, mat_files(k).name);
    data = load(file_path);

    if ~isfield(data, 'features') || ~isfield(data, 'train_subset') ...
            || ~isfield(data, 'train_gnd') || ~isfield(data, 'time')
        fprintf('    [Warning] Skipping malformed file: %s\n', mat_files(k).name);
        continue;
    end

    train_samples = data.train_subset;
    idx = data.features;
    train_gnd = data.train_gnd;
    t = data.time;

    idx = idx(~isnan(idx) & idx > 0 & idx <= size(train_samples, 2));
    if ~isempty(idx)
        is_all_nan = arrayfun(@(c) all(isnan(train_samples(:, c))), idx);
        idx = idx(~is_all_nan);
    end

    if isempty(idx) || isempty(train_samples) || isempty(train_gnd)
        fprintf('    [Warning] Skipping file %s: empty data or indices.\n', ...
            mat_files(k).name);
        continue;
    end

    actual_max_scan = min(max_search_features, numel(idx));
    idx_for_min = idx(1:actual_max_scan);
    [min_k_val, ~] = calculate_min_features(train_samples, idx_for_min);
    eval_metrics.min_feat(end + 1) = min_k_val;

    idx_K = idx(1:min(num_features_for_classifiers, numel(idx)));
    X_new = train_samples(:, idx_K);
    if isempty(X_new)
        continue;
    end

    eval_metrics.gini(end + 1) = gini_impurity(X_new);
    eval_metrics.uniqueness(end + 1) = uniqueness(X_new);
    eval_metrics.pdp(end + 1) = PDP(X_new);
    eval_metrics.ent_rat(end + 1) = ent_s(X_new) / (ent_s(train_samples) + eps);
    eval_metrics.time(end + 1) = t;
    eval_metrics.nmi(end + 1) = nmi_s(X_new, train_gnd);
    eval_metrics.mi(end + 1) = mi(X_new, train_gnd);

    [table_acc_nb, ~, table_acc_tree, ~] = acc_nb_tree(X_new, train_gnd);
    eval_metrics.table_acc_nb(end + 1) = table_acc_nb;
    eval_metrics.table_acc_tree(end + 1) = table_acc_tree;
end

task_metrics = struct();
fields = fieldnames(eval_metrics);
for f = 1:numel(fields)
    field = fields{f};
    values = eval_metrics.(field);
    if isempty(values)
        task_metrics.([field '_mean']) = NaN;
        task_metrics.([field '_std']) = NaN;
    else
        task_metrics.([field '_mean']) = mean(values, 'omitnan');
        task_metrics.([field '_std']) = std(values, 'omitnan');
    end
end
end

function accumulator = append_task_metrics(accumulator, task_metrics, label_index)
metric_names = fieldnames(task_metrics);
for i = 1:numel(metric_names)
    metric_name = metric_names{i};
    value = task_metrics.(metric_name);
    if ~isfield(accumulator, metric_name)
        accumulator.(metric_name) = [];
    end
    accumulator.(metric_name)(end + 1) = value;
end

if ~isfield(accumulator, 'ovr_label_indices')
    accumulator.ovr_label_indices = [];
end
accumulator.ovr_label_indices(end + 1) = label_index;
end

function summary = summarize_label_macro(accumulator)
summary = struct();
metric_names = fieldnames(accumulator);

for i = 1:numel(metric_names)
    metric_name = metric_names{i};
    if strcmp(metric_name, 'ovr_label_indices')
        continue;
    end

    values = accumulator.(metric_name);
    values = values(isfinite(values));
    if isempty(values)
        summary.(metric_name) = NaN;
    else
        % The incoming field already ends in _mean or _std. For the merged
        % dataset-level JSON, keep the same field names and macro-average
        % across OvR labels.
        summary.(metric_name) = mean(values, 'omitnan');
    end
end

summary.ovr_task_count = numel(unique(accumulator.ovr_label_indices));
summary.ovr_label_indices = unique(accumulator.ovr_label_indices);
end

function [min_k, final_pdp] = calculate_min_features(X, selected_indices)
max_k = length(selected_indices);
min_k = NaN;
final_pdp = 0;

for k = 1:max_k
    current_features = selected_indices(1:k);
    subset_X = X(:, current_features);
    score = PDP(subset_X);

    if score >= 0.999999
        min_k = k;
        final_pdp = score;
        return;
    end
    final_pdp = score;
end
end

function res = PDP(X)
n = size(X, 1);
if n == 0
    res = 0;
    return;
end
uni_vec = unique(X, 'rows');
res = size(uni_vec, 1) / n;
end




