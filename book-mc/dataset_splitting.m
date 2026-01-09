function [train_matrix, test_matrix] = dataset_splitting(M, test_ratio, seed)

    rng(seed);

    [n_users, n_items] = size(M);
    train_matrix = sparse(n_users, n_items);
    test_matrix  = sparse(n_users, n_items);

    for user = 1:n_users
        rated_items = find(M(user, :));
        n_ratings   = length(rated_items);

        if n_ratings > 0
            n_test = round(n_ratings * test_ratio);
            n_test = min(n_test, n_ratings - 1); % almeno 1 rating in training

            perm = randperm(n_ratings);

            test_idx  = rated_items(perm(1:n_test));
            train_idx = rated_items(perm(n_test+1:end));

            test_matrix(user,  test_idx)  = M(user, test_idx);
            train_matrix(user, train_idx) = M(user, train_idx);
        end
    end

    assert(nnz(train_matrix) + nnz(test_matrix) == nnz(M), ...
           'Total number of ratings mismatch');
end
