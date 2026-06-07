function idx = LBPSO(X, max_features, param)
%LBPSO Rank text features using link-based binary particle swarm optimization.
% Adapted from Kushwaha and Pant, Future Generation Computer Systems 82
% (2018), 190-199. The original method returns a variable-size subset. This
% adapter places the best subset first and uses elite selection frequency to
% complete a reusable ranking for this repository's unified UFS interface.

if nargin < 3 || isempty(param)
    param = [];
end

X = double(X);
X(~isfinite(X)) = 0;
[~, num_features] = size(X);
max_features = min(max_features, num_features);

if max_features == 0
    idx = zeros(1, 0);
    return;
end

population_size = max(4, round(get_param(param, 1, 80)));
max_iter        = max(1, round(get_param(param, 2, 100)));
c1              = get_param(param, 3, 2.2);
c2              = get_param(param, 4, 2.2);
cross_rate      = clamp(get_param(param, 5, 0.2), 0, 1);
mutation_rate   = clamp(get_param(param, 6, 0.2), 0, 1);
initial_nodes   = max(2, round(get_param(param, 7, 4)));
new_edges       = max(1, round(get_param(param, 8, 2)));
w_max           = get_param(param, 9, 0.9);
w_min           = get_param(param, 10, 0.4);
velocity_limit  = abs(get_param(param, 11, 6));

initial_nodes = min(initial_nodes, population_size);
new_edges = min(new_edges, initial_nodes - 1);

positions = rand(population_size, num_features) >= 0.5;
positions = ensure_nonempty_rows(positions);
velocities = zeros(population_size, num_features);

fitness = score_population(X, positions);
pbest_positions = positions;
pbest_fitness = fitness;
[best_fitness, best_index] = max(pbest_fitness);
best_mask = pbest_positions(best_index, :);

adjacency = build_ba_topology(population_size, initial_nodes, new_edges);
link_matrix = adjacency * adjacency;

for iter = 1:max_iter
    inertia = w_max + (w_min - w_max) * ((iter - 1) / max(1, max_iter - 1));
    nbest_positions = select_neighbor_best( ...
        pbest_positions, pbest_fitness, adjacency, link_matrix);

    r1 = rand(population_size, num_features);
    r2 = rand(population_size, num_features);
    velocities = inertia .* velocities ...
        + c1 .* r1 .* (double(pbest_positions) - double(positions)) ...
        + c2 .* r2 .* (double(nbest_positions) - double(positions));
    velocities = min(max(velocities, -velocity_limit), velocity_limit);

    probabilities = 1 ./ (1 + exp(-velocities));
    positions = rand(population_size, num_features) < probabilities;
    positions = apply_crossover(positions, cross_rate);
    positions = apply_mutation(positions, nbest_positions, mutation_rate);
    positions = ensure_nonempty_rows(positions);

    fitness = score_population(X, positions);
    improved = fitness > pbest_fitness;
    pbest_positions(improved, :) = positions(improved, :);
    pbest_fitness(improved) = fitness(improved);

    [iteration_best, best_index] = max(pbest_fitness);
    if iteration_best > best_fitness
        best_fitness = iteration_best;
        best_mask = pbest_positions(best_index, :);
    end
end

idx = build_ranking(X, best_mask, pbest_positions, pbest_fitness, max_features);
end

function value = get_param(param, index, default_value)
if numel(param) >= index && isfinite(param(index))
    value = param(index);
else
    value = default_value;
end
end

function value = clamp(value, low, high)
value = min(max(value, low), high);
end

function positions = ensure_nonempty_rows(positions)
empty_rows = find(~any(positions, 2));
for row = empty_rows'
    positions(row, randi(size(positions, 2))) = true;
end
end

function fitness = score_population(X, positions)
fitness = zeros(size(positions, 1), 1);
for particle = 1:size(positions, 1)
    fitness(particle) = score_mask(X, positions(particle, :));
end
end

function fitness = score_mask(X, mask)
selected = X(:, mask);
if isempty(selected)
    fitness = -inf;
    return;
end

document_means = mean(selected, 2);
fitness = mean(abs(selected - document_means), 'all');
if ~isfinite(fitness)
    fitness = -inf;
end
end

function adjacency = build_ba_topology(population_size, initial_nodes, new_edges)
adjacency = false(population_size);
adjacency(1:initial_nodes, 1:initial_nodes) = true;
adjacency(1:population_size + 1:end) = false;

for node = (initial_nodes + 1):population_size
    degrees = sum(adjacency(1:(node - 1), 1:(node - 1)), 2);
    targets = weighted_sample_without_replacement(degrees, new_edges);
    adjacency(node, targets) = true;
    adjacency(targets, node) = true;
end
end

function selected = weighted_sample_without_replacement(weights, count)
available = (1:numel(weights))';
selected = zeros(1, min(count, numel(weights)));

for index = 1:numel(selected)
    current_weights = weights(available);
    if ~any(current_weights > 0)
        pick = randi(numel(available));
    else
        threshold = rand * sum(current_weights);
        pick = find(cumsum(current_weights) >= threshold, 1, 'first');
    end
    selected(index) = available(pick);
    available(pick) = [];
end
end

function nbest_positions = select_neighbor_best( ...
    pbest_positions, pbest_fitness, adjacency, link_matrix)

population_size = size(pbest_positions, 1);
nbest_positions = false(size(pbest_positions));

for particle = 1:population_size
    neighbors = find(adjacency(particle, :));
    if isempty(neighbors)
        [~, best_neighbor] = max(pbest_fitness);
    else
        influence = link_matrix(particle, neighbors);
        candidate_fitness = pbest_fitness(neighbors);
        [~, order] = sortrows([-influence(:), -candidate_fitness(:)], [1, 2]);
        best_neighbor = neighbors(order(1));
    end
    nbest_positions(particle, :) = pbest_positions(best_neighbor, :);
end
end

function positions = apply_crossover(positions, cross_rate)
population_size = size(positions, 1);
for particle = 1:population_size
    donor = randi(population_size - 1);
    if donor >= particle
        donor = donor + 1;
    end
    crossover = rand(1, size(positions, 2)) < cross_rate;
    positions(particle, crossover) = positions(donor, crossover);
end
end

function positions = apply_mutation(positions, nbest_positions, mutation_rate)
[population_size, num_features] = size(positions);
for particle = 1:population_size
    parents = randperm(population_size, min(2, population_size));
    difference = xor(positions(parents(1), :), positions(parents(end), :));
    mutation = rand(1, num_features) < mutation_rate;
    positions(particle, mutation) = xor( ...
        nbest_positions(particle, mutation), difference(mutation));
end
end

function idx = build_ranking(X, best_mask, pbest_positions, pbest_fitness, max_features)
fitness_weights = pbest_fitness - min(pbest_fitness);
if ~any(fitness_weights > 0)
    fitness_weights = ones(size(fitness_weights));
end

selection_score = double(pbest_positions)' * fitness_weights(:);
univariate_mad = mean(abs(X - mean(X, 1)), 1)';
univariate_mad(~isfinite(univariate_mad)) = 0;

best_priority = double(best_mask(:));
[~, ranking] = sortrows( ...
    [-best_priority, -selection_score, -univariate_mad], [1, 2, 3]);
idx = ranking(1:max_features)';
end
