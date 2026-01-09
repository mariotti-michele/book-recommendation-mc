function [best_params, error_grid] = svt_grid_search(train_tune, test_tune, test_matrix, tau_values, delta_values, max_iter)

    num_tau   = length(tau_values);
    num_delta = length(delta_values);

    error_grid = zeros(num_tau, num_delta);

    best_error  = Inf;
    best_params = struct('tau', [], 'delta', []);

    for i = 1:num_tau
        for j = 1:num_delta

            tau   = tau_values(i);
            delta = delta_values(j);

            [completedMatrix, ~, ~] = svt(train_tune, test_matrix, tau, delta, max_iter);
            completedMatrix = max(1, min(10, completedMatrix));

            rmse = calculate_RMSE(test_tune, completedMatrix);
            error_grid(i, j) = rmse;

            fprintf("(tau=%d, delta=%g) RMSE = %.4f\n", tau, delta, rmse);

            if rmse < best_error
                best_error = rmse;
                best_params.tau   = tau;
                best_params.delta = delta;
            end
        end
    end
end
