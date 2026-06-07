clear; clc;

% Run single-label UFS experiments derived from multi-label text datasets.
% Each eligible label becomes an independent one-vs-rest binary task.
addpath(genpath('algs'));
addpath('tool');

data_dir = './ml_data/';
output_dir = './results_ml/';
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

cross_val = 10;
max_num_features = 50;

% Skip extremely imbalanced OvR tasks. Relax these values if every label is
% required, but tiny positive classes are not useful for hold-out evaluation.
min_class_samples = 30;
min_positive_ratio = 0.05;

[~, param_struct] = load_expset('experiment.json');
file_list = dir(fullfile(data_dir, '*.mat'));
result = struct('dataset_name', {}, 'source_dataset', {}, ...
    'ovr_label_index', {}, 'positive_count', {}, 'negative_count', {}, ...
    'algorithms', {});
result_index = 0;

for dataset_index = 1:length(file_list)
    source_name = file_list(dataset_index).name;
    source_path = fullfile(data_dir, source_name);
    source = load(source_path, 'fea', 'gnd');

    if ~isfield(source, 'fea') || ~isfield(source, 'gnd')
        warning('Skipping %s: expected variables fea and gnd.', source_name);
        continue;
    end
    if size(source.fea, 1) ~= size(source.gnd, 1)
        warning('Skipping %s: fea and gnd row counts do not match.', source_name);
        continue;
    end

    % Text features are represented as term presence or absence. This keeps
    % Enron/Langlog/Medical unchanged and converts Stackex counts to binary.
    orig_fea = double(source.fea > 0);
    multi_gnd = source.gnd > 0;
    num_documents = size(multi_gnd, 1);

    fprintf('\n############# Start dataset %s #############\n', source_name);
    for label_index = 1:size(multi_gnd, 2)
        gnd = double(multi_gnd(:, label_index));
        positive_count = sum(gnd == 1);
        negative_count = sum(gnd == 0);
        positive_ratio = positive_count / num_documents;

        if positive_count < min_class_samples || negative_count < min_class_samples ...
                || positive_ratio < min_positive_ratio ...
                || positive_ratio > (1 - min_positive_ratio)
            fprintf('Skip label %03d: positive=%d, negative=%d, ratio=%.4f\n', ...
                label_index, positive_count, negative_count, positive_ratio);
            continue;
        end

        result_index = result_index + 1;
        [~, source_stem] = fileparts(source_name);
        task_name = sprintf('%s_label_%03d.mat', source_stem, label_index);
        fprintf('\n===== Start OvR task %s: positive=%d, negative=%d =====\n', ...
            task_name, positive_count, negative_count);

        result(result_index).dataset_name = task_name;
        result(result_index).source_dataset = source_name;
        result(result_index).ovr_label_index = label_index;
        result(result_index).positive_count = positive_count;
        result(result_index).negative_count = negative_count;
        result(result_index).algorithms = repmat(struct( ...
            'name', '', 'features', NaN(max_num_features, cross_val)), ...
            1, length(param_struct));

        for algorithm_index = 1:length(param_struct)
            alg = param_struct(algorithm_index).alg;
            temp_param = param_struct(algorithm_index).param;
            fprintf('----- Start algorithm %s -----\n', alg);

            exp_path = fullfile(output_dir, task_name, alg);
            if ~exist(exp_path, 'dir')
                mkdir(exp_path);
            end

            mat_files = dir(fullfile(exp_path, '*.mat'));
            existing_runs = length(mat_files);
            remaining_runs = max(0, cross_val - existing_runs);
            fprintf('Existing runs: %d / %d, remaining: %d\n', ...
                existing_runs, cross_val, remaining_runs);

            result(result_index).algorithms(algorithm_index).name = alg;

            for run_index = 1:remaining_runs
                split_num = existing_runs + run_index;
                fprintf('Iteration %d / %d\n', split_num, cross_val);

                % Stratification is important for imbalanced OvR tasks.
                cv = cvpartition(gnd, 'HoldOut', 0.2);
                train_idx = training(cv);
                test_idx = test(cv);
                train_fea = orig_fea(train_idx, :);
                train_gnd = gnd(train_idx);

                t1 = tic;
                idx = ufs_alg(alg, train_fea, train_gnd, ...
                    max_num_features, temp_param);
                elapsed_time = toc(t1);

                idx = reshape(idx, [], 1);
                if length(idx) < max_num_features
                    idx(end + 1:max_num_features) = NaN;
                elseif length(idx) > max_num_features
                    idx = idx(1:max_num_features);
                end

                result(result_index).algorithms(algorithm_index) ...
                    .features(:, split_num) = idx;
                features = result(result_index).algorithms(algorithm_index) ...
                    .features(:, split_num);

                timestamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
                filename = fullfile(exp_path, sprintf( ...
                    'data_file_%s_%04d.mat', timestamp, randi(10000)));

                train_subset = train_fea;
                time = elapsed_time;
                save(filename, 'features', 'train_subset', 'time', ...
                    'train_idx', 'test_idx', 'train_gnd', 'source_name', ...
                    'label_index', 'positive_count', 'negative_count');
            end
        end
    end
end

save(fullfile(output_dir, 'FINAL_RESULT.mat'), 'result');
fprintf('\nAll OvR text experiments completed.\n');

function [m, p] = load_expset(filename)
s = loadStructFromJSON(filename);
m = s.max_fea;
p = s.param_struct;
end


