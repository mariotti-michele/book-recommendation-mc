function rmse = calculate_RMSE(test_matrix, predicted_matrix)

    [rows_test, cols_test] = find(test_matrix);
    real_values = test_matrix(sub2ind(size(test_matrix), rows_test, cols_test));
    predicted_values = predicted_matrix(sub2ind(size(predicted_matrix), rows_test, cols_test));
    n_test = length(real_values);

    mse = sum((real_values - predicted_values).^2) / n_test;
    rmse = sqrt(mse);
end
