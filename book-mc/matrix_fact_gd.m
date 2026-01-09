function [M_hat, timing, error_history] = matrix_fact_gd(M, test_matrix, r, lambda, max_iter, lr)

    [n_users, n_items] = size(M);
    
    rng(42);
    A = rand(n_users, r);
    B = rand(n_items, r);

    error_history = zeros(max_iter, 1);

    M = full(M);
    mask = M > 0;

    epsilon = 1e-4;
    tic;

    for iter = 1:max_iter

        for i = 1:n_users
            for j = 1:n_items
                if mask(i, j)
                    e_ij = dot(A(i, :), B(j, :)) - M(i, j);
                    for k = 1:r
                        A(i, k) = A(i, k) - 2 * lr * (e_ij * B(j, k) + lambda * A(i, k));
                        B(j, k) = B(j, k) - 2 * lr * (e_ij * A(i, k) + lambda * B(j, k));
                    end
                end
            end
        end

        M_hat = A * B';

        error_history(iter) = calculate_RMSE(test_matrix, M_hat);

        current_loss = 0;
        for i = 1:n_users
            for j = 1:n_items
                if mask(i, j)
                    e_ij = dot(A(i, :), B(j, :)) - M(i, j);
                    current_loss = current_loss + e_ij^2;
                end
            end
        end
        current_loss = current_loss + lambda * (norm(A, 'fro')^2 + norm(B, 'fro')^2);

        if iter > 1
            delta_loss = abs(current_loss - previous_loss) / abs(previous_loss);
            if delta_loss < epsilon
                fprintf('MF GD: convergenza raggiunta dopo %d iterazioni\n', iter);
                error_history = error_history(1:iter);
                break;
            end
        end
        previous_loss = current_loss;
    end

    timing.total = toc;
end
