function [X, timing] = pos_sdp(M)

    [n_users, n_items] = size(M);
    omega = find(M);

    tic;
    cvx_begin sdp quiet
        variable X(n_users, n_items)
        variable W1(n_users, n_users) semidefinite
        variable W2(n_items, n_items) semidefinite

        minimize(trace(W1) + trace(W2))

        subject to
            X(omega) == M(omega)
            [W1, X; X', W2] >= 0
    cvx_end
    timing = toc;
end
