clear; clc;
addpath('tool');

% Aggregate standard single-label experiment results.
base_dir = './results_sl';
datasets = dir(base_dir);
results = struct();

num_features_for_classifiers = 5;
max_search_features = 300;
for i = 1:length(datasets)
    dataset_name = datasets(i).name;
    
    if datasets(i).isdir && ~startsWith(dataset_name, '.')
        % Load the original dataset if it is available.
        ds_full_path = fullfile('sl_data', dataset_name);
        if exist(ds_full_path, 'file')
            data0 = load(ds_full_path); %#ok<NASGU>
        end
        
        dataset_path = fullfile(base_dir, dataset_name);
        algorithms = dir(dataset_path);
        
        fprintf('Processing Dataset: %s\n', dataset_name);
        
        for j = 1:length(algorithms)
            algorithm_name = algorithms(j).name;
            
            if algorithms(j).isdir && ~startsWith(algorithm_name, '.')
                if ismember(algorithm_name, {'BSUFS', 'PROPQ'})
                    fprintf('  > Skipping Algorithm: %s\n', algorithm_name);
                    continue;
                end

                fprintf('  > Processing Algorithm: %s\n', algorithm_name);

                algorithm_path = fullfile(dataset_path, algorithm_name);
                mat_files = dir(fullfile(algorithm_path, '*.mat'));
                
                % Metric buffers.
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
                
                for k = 1:length(mat_files)
                    file_path = fullfile(algorithm_path, mat_files(k).name);
                    
                    data = load(file_path);
                    train_samples = data.train_subset;
                    idx = data.features;
                    train_gnd = data.train_gnd;
                    t = data.time;
                    
                    % Validate selected feature indices.
                    idx = idx(~isnan(idx) & idx > 0 & idx <= size(train_samples, 2));
                    if ~isempty(idx)
                        is_all_nan = arrayfun(@(c) all(isnan(train_samples(:, c))), idx);
                        idx = idx(~is_all_nan);
                    end
                    
                    % Skip malformed or empty runs.
                    if isempty(idx) || isempty(train_samples) || isempty(train_gnd)
                        fprintf('    [Warning] Skipping file %s: No valid features or empty data.\n', mat_files(k).name);
                        continue;
                    end

                    % Estimate the minimum number of selected features needed for PDP saturation.
                    actual_max_scan = min(max_search_features, numel(idx));
                    idx_for_min = idx(1:actual_max_scan);
                    [min_k_val, ~] = calculate_min_features(train_samples, idx_for_min);
                    eval_metrics.min_feat(end+1) = min_k_val;
                    
                    % Evaluate classifiers using the first K selected features.
                    Kf = num_features_for_classifiers;
                    if Kf > 0
                        idx_K = idx(1:min(Kf, numel(idx)));
                    else
                        idx_K = idx;
                    end
                    
                    X_new = train_samples(:, idx_K);
                    if isempty(X_new)
                        fprintf('    [Warning] Skipping calculation for %s: X_new is empty.\n', mat_files(k).name);
                        continue;
                    end

                    % Compute evaluation metrics.
                    gini = gini_impurity(X_new);
                    uniq = uniqueness(X_new);
                    pdp_val = PDP(X_new);
                    ent  = ent_s(X_new) / (ent_s(train_samples) + eps);
                    
                    %[table_acc_nb, ~, table_acc_tree, ~, tree_prec, tree_rec, tree_f1, tree_auc] = acc_nb_tree(X_new, train_gnd);
                    [table_acc_nb, ~, table_acc_tree, ~] = acc_nb_tree(X_new, train_gnd);
                    nmi_val = nmi_s(X_new, train_gnd);
                    mi_val = mi(X_new, train_gnd);
                    % km = kmeans_rng(X_new, train_gnd, 10, train_samples);

                    % km_acc_val = km.acc(1);
                    % km_nmi_val = km.nmi(1);
                    
                    % -----------------------------------------------------
                    % 寃곌낵 ?섏쭛
                    % Store run-level metrics.
                    eval_metrics.gini(end+1) = gini;
                    eval_metrics.uniqueness(end+1) = uniq;
                    eval_metrics.pdp(end+1) = pdp_val;
                    eval_metrics.ent_rat(end+1) = ent;
                    eval_metrics.time(end+1) = t;
                    eval_metrics.nmi(end+1) = nmi_val;
                    eval_metrics.mi(end+1) = mi_val;
                    eval_metrics.table_acc_nb(end+1) = table_acc_nb;
                    eval_metrics.table_acc_tree(end+1) = table_acc_tree;
                    % eval_metrics.km_acc(end+1) = km_acc_val;
                    % eval_metrics.km_nmi(end+1) = km_nmi_val;
                end
                
                % Average metrics across runs.
                result_struct = struct();
                fields = fieldnames(eval_metrics);
                for f = 1:length(fields)
                    field = fields{f};
                    values = eval_metrics.(field);
                    
                    if isempty(values)
                        result_struct.([field '_mean']) = NaN;
                        result_struct.([field '_std'])  = NaN;
                    else
                        result_struct.([field '_mean']) = mean(values, 'omitnan');
                        result_struct.([field '_std'])  = std(values, 'omitnan');
                    end
                end
                
                % Store results using valid MATLAB field names.
                [~, dataset_name2, ~] = fileparts(datasets(i).name);
                [~, algorithm_name2, ~] = fileparts(algorithms(j).name);
                dataset_name2 = matlab.lang.makeValidName(dataset_name2);
                algorithm_name2 = matlab.lang.makeValidName(algorithm_name2);
                
                results.(dataset_name2).(algorithm_name2) = result_struct;
            end
        end
    end
end

% =========================================================================
% 寃곌낵 ???% =========================================================================
output_json_name = 'results_sl_summary';
saveStructAsJSON(output_json_name, results);
fprintf('Saved single-label summary: %s.json\n', output_json_name);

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
    n = size(X,1);
    if n == 0
        res = 0;
        return;
    end
    uni_vec = unique(X, "rows");
    uni = size(uni_vec,1);
    res = uni/n;
end



