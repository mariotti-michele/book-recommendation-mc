function [best_params, error_grid] = matrix_fact_gd_grid_search(train_tune, test_tune, test_matrix, ...
                                                               r_values, lambda_values, lr_values, max_iter)
% r_values: val per rango r
% lambda_values: val per regolarizzazione lambda
% lr_values: val per learning rate

    error_grid = zeros(length(r_values), length(lambda_values), length(lr_values));
    best_error = Inf;

    best_params = struct('r', [], 'lambda', [], 'lr', []);

    for i = 1:length(r_values)
        for j = 1:length(lambda_values)
            for k = 1:length(lr_values)

                r_rank = r_values(i);
                lambda = lambda_values(j);
                lr     = lr_values(k);

                [completedMatrix, ~, ~] = matrix_fact_gd(train_tune, test_matrix, r_rank, lambda, max_iter, lr);
                completedMatrix = max(1, min(10, completedMatrix));

                rmse = calculate_RMSE(test_tune, completedMatrix);
                error_grid(i, j, k) = rmse;

                fprintf("(r=%d, lambda=%g, lr=%g) RMSE = %.4f\n", r_rank, lambda, lr, rmse);

                if rmse < best_error
                    best_error = rmse;
                    best_params.r      = r_rank;
                    best_params.lambda = lambda;
                    best_params.lr     = lr;
                end
            end
        end
    end
end
