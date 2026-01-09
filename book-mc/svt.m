function [M_hat, timing, error_history] = svt(M, test_matrix, tau, delta, max_iter)
    
    M = full(M);
    omega = M > 0;

    [n_users, n_items] = size(M);

    M_hat = zeros(n_users, n_items);
    Y = zeros(n_users, n_items);

    epsilon = 1e-4;
    error_history = zeros(max_iter, 1);

    tic;
    for k = 1:max_iter

        [U, S, V] = svd(Y, 'econ');

        % soft-thresholding sui valori singolari
        S_thresh = diag(max(diag(S) - tau, 0));
        M_hat = U * S_thresh * V';

        % aggiornamento di Y (solo sulle entry osservate)
        residual = omega .* (M - M_hat);
        Y = Y + delta * residual;

        % salvo RMSE per grafico
        error_history(k) = calculate_RMSE(test_matrix, M_hat);

        % controllo convergenza
        current_loss = tau * sum(diag(S_thresh)) + 0.5 * norm(M_hat, 'fro')^2;
        if k > 1
            delta_loss = abs(current_loss - previous_loss) / abs(previous_loss);
            if delta_loss < epsilon
                fprintf('SVT: convergenza raggiunta dopo %d iterazioni\n', k);
                error_history = error_history(1:k);
                break;
            end
        end
        previous_loss = current_loss;
    end
    timing.total = toc;
end
