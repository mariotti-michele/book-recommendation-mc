clc
clear
close all

%% LOAD DATASET

filename = 'dataset/Ratings.csv';

opts = detectImportOptions(filename, 'VariableNamingRule', 'preserve');
opts = setvartype(opts, 'ISBN', 'string');

ratings_table = readtable(filename, opts);

head(ratings_table)

userId   = ratings_table.("User-ID");
bookIsbn = ratings_table.ISBN;
rating   = ratings_table.("Book-Rating");

%% RIMOZIONE RATING NULLI

mask_explicit = rating > 0;
userId   = userId(mask_explicit);
bookIsbn = bookIsbn(mask_explicit);
rating   = rating(mask_explicit);

%% MAPPATURA ID UTENTE E LIBRO SU INDICI CONSECUTIVI

unique_users = unique(userId);
unique_books = unique(bookIsbn);

[~, userId_mapped] = ismember(userId, unique_users);    % utenti 1..n_users
[~, bookId_mapped] = ismember(bookIsbn, unique_books);  % libri  1..n_books

n_users = numel(unique_users);
n_books = numel(unique_books);

disp(['Numero totale utenti: ', num2str(n_users)]);
disp(['Numero totale libri: ', num2str(n_books)]);

ratings_matrix = sparse(userId_mapped, bookId_mapped, rating, n_users, n_books);

%% SELEZIONE DEI TOP 700 LIBRI PIÙ POPOLARI

% numero di rating non nulli per libro
book_popularity = sum(ratings_matrix > 0, 1);

% ordina per popolarità decrescente
[~, sorted_book_idx] = sort(book_popularity, 'descend');

top_k_books = min(700, n_books);
top_books_idx = sorted_book_idx(1:top_k_books);

% selezione sotto-matrice con tutti gli utenti, ma solo i 700 libri più popolari
subset_ratings_matrix = ratings_matrix(:, top_books_idx);

disp(['Numero libri selezionati: ', num2str(top_k_books)]);

%% ANALISI PER SCEGLIERE LA SOGLIA DI RATING MINIMI PER UTENTE

user_ratings_count = sum(subset_ratings_matrix > 0, 2);  % n_users x 1

thresholds = [10, 15, 20, 25];

disp('Analisi numero utenti che rimangono per diverse soglie');
for t = thresholds
    n_users_keep = sum(user_ratings_count >= t);
    disp(['Soglia >= ', num2str(t), ...
          ' rating  --> utenti tenuti: ', num2str(n_users_keep)]);
end

% valore scelto
min_ratings_per_user = 15;

users_with_enough_ratings = user_ratings_count >= min_ratings_per_user;

% matrice filtrata: solo gli utenti con più di 15 rating e i 700 libri più popolari
filtered_ratings_matrix = subset_ratings_matrix(users_with_enough_ratings, :);

[n_users_final, n_books_final] = size(filtered_ratings_matrix);
disp('Dimensioni matrice finale dopo il filtro utenti');
disp(['Utenti: ', num2str(n_users_final)]);
disp(['Libri : ', num2str(n_books_final)]);

dense_preview = full(filtered_ratings_matrix(1:min(10, n_users_final), ...
                                             1:min(10, n_books_final)));
disp('Preview prime 10 righe e prime 10 colonne matrice:');
disp(dense_preview);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% SPLIT TRAINING/TEST SET (50 realizzazioni, + 1 per validazione, per ogni test_ratio)

test_ratios = [0.1, 0.2, 0.3];
n_realizations = 50;
n_realizations_plus_val = n_realizations + 1;

base_seed = 12345;
seeds = base_seed + (1:n_realizations_plus_val); % vettore seeds

split_data = struct();

for i = 1:length(test_ratios)
    tr = test_ratios(i);

    split_data(i).test_ratio = tr;
    split_data(i).train_mats = cell(n_realizations_plus_val, 1);
    split_data(i).test_mats  = cell(n_realizations_plus_val, 1);

    for r = 1:n_realizations_plus_val
        seed_r = seeds(r) + 100000*i;   % per non riusare lo stesso seed tra ratio diversi

        [train_matrix, test_matrix] = dataset_splitting(filtered_ratings_matrix, tr, seed_r);

        split_data(i).train_mats{r} = train_matrix;
        split_data(i).test_mats{r}  = test_matrix;
    end

    disp('-------------------------------------------------------');
    disp(['Realization 1, test ratio: ', num2str(tr)]);
    disp(['Number of ratings in Observation matrix: ', num2str(nnz(split_data(i).train_mats{1}))]);
    disp(['Number of ratings in Test matrix: ', num2str(nnz(split_data(i).test_mats{1}))]);
end



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% NUCLEAR NORM MINIMIZATION

resultsNNM = struct();

for i = 1:length(test_ratios)
    rmse_vec = zeros(n_realizations, 1);
    time_vec = zeros(n_realizations, 1);

    for r = 1:n_realizations
        train_matrix = split_data(i).train_mats{r};
        test_matrix  = split_data(i).test_mats{r};

        [completedMatrixNNM, timeNNM] = nuclear_norm_min(train_matrix);

        % clipping sulla scala [1, 10]
        completedMatrixNNM = max(1, min(10, completedMatrixNNM));

        rmse_vec(r) = calculate_RMSE(test_matrix, completedMatrixNNM);
        time_vec(r) = timeNNM;
    end

    resultsNNM(i).test_ratio   = test_ratios(i);
    resultsNNM(i).rmse_mean    = mean(rmse_vec);
    resultsNNM(i).rmse_std     = std(rmse_vec);
    resultsNNM(i).time_mean_s  = mean(time_vec);
    resultsNNM(i).time_std_s   = std(time_vec);

    disp('-------------------------------------------------------');
    disp(['[NNM] Test Ratio: ', num2str(test_ratios(i))]);
    disp(['[NNM] RMSE mean ± std: ', num2str(resultsNNM(i).rmse_mean), ' ± ', num2str(resultsNNM(i).rmse_std)]);
    disp(['[NNM] Time mean ± std (s): ', num2str(resultsNNM(i).time_mean_s), ' ± ', num2str(resultsNNM(i).time_std_s)]);
end



%{
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% POSITIVE SEMIDEFINITE PROGRAM

resultsSDP = struct();

for i = 1:length(test_ratios)
   train_matrix = split_data(i).train_matrix;
   test_matrix  = split_data(i).test_matrix;

   [completedMatrixSDP, timeSDP] = pos_sdp(train_matrix);

   completedMatrixSDP = max(1, min(10, completedMatrixSDP));

   rmseSDP = calculate_RMSE(test_matrix, completedMatrixSDP);

   resultsSDP(i).test_ratio = test_ratios(i);
   resultsSDP(i).rmse       = rmseSDP;
   resultsSDP(i).time       = timeSDP;

   disp('-------------------------------------------------------');
   disp(['[SDP] Test Ratio: ', num2str(test_ratios(i))]);
   disp(['[SDP] RMSE:       ', num2str(rmseSDP)]);
   disp(['[SDP] Time (s):   ', num2str(timeSDP)]);
end

%}


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% SVT

max_iter = [950, 1020, 1130];
%{
tau_values = [5000, 10000, 50000];
delta_values = [0.1, 0.5, 1];
%per non rifare validazione
%}
tau_values = [10000];
delta_values = [0.5];

resultsSVT = struct();
error_history = [];
figure; hold on;

for i = 1:length(test_ratios)

    % tuning
    disp('----------------------------------------------')
    disp('Tuning:')
    train_tune = split_data(i).train_mats{n_realizations + 1};
    test_tune  = split_data(i).test_mats{n_realizations + 1};
    
    [best_params, ~] = svt_grid_search(train_tune, test_tune, test_matrix, ...
                                       tau_values, delta_values, max_iter(i));
    
    tau   = best_params.tau;
    delta = best_params.delta;


    % valutazione su 50 realizzazioni
    rmse_vec = zeros(n_realizations, 1);
    time_vec = zeros(n_realizations, 1);
    rmse_hist_mat = NaN(max_iter(i), n_realizations);

    for r = 1:n_realizations
        train_matrix = split_data(i).train_mats{r};
        test_matrix  = split_data(i).test_mats{r};

        [completed_matrixSVT, timeSVT, error_history] = ...
                svt(train_matrix, test_matrix, tau, delta, max_iter(i));

        completed_matrixSVT = max(1, min(10, completed_matrixSVT));

        rmse_vec(r) = calculate_RMSE(test_matrix, completed_matrixSVT);
        time_vec(r) = timeSVT.total;

        rmse_hist_mat(1:length(error_history), r) = error_history(:);

    end

    resultsSVT(i).test_ratio  = test_ratios(i);
    resultsSVT(i).tau         = tau;
    resultsSVT(i).delta       = delta;
    resultsSVT(i).rmse_mean   = mean(rmse_vec);
    resultsSVT(i).rmse_std    = std(rmse_vec);
    resultsSVT(i).time_mean_s = mean(time_vec);
    resultsSVT(i).time_std_s  = std(time_vec);

    mean_hist = mean(rmse_hist_mat, 2, 'omitnan');
    std_hist  = std(rmse_hist_mat, 0, 2, 'omitnan');

    plot(1:max_iter(i), mean_hist, '-', 'LineWidth', 1.5, ...
        'DisplayName', ['test ratio = ', num2str(test_ratios(i))]);

    x = (1:max_iter(i))';
    upper = mean_hist + std_hist;
    lower = mean_hist - std_hist;
    fill([x; flipud(x)], [upper; flipud(lower)], 'k', ...
        'FaceAlpha', 0.08, 'EdgeColor', 'none', 'HandleVisibility','off');

    disp('-------------------------------------------------------');
    disp(['[SVT] Test Ratio: ', num2str(test_ratios(i))]);
    disp(['[SVT] tau: ', num2str(tau), ', delta: ', num2str(delta)]);
    disp(['[SVT] RMSE mean ± std: ', num2str(resultsSVT(i).rmse_mean), ' ± ', num2str(resultsSVT(i).rmse_std)]);
    disp(['[SVT] Time mean ± std (s): ', num2str(resultsSVT(i).time_mean_s), ' ± ', num2str(resultsSVT(i).time_std_s)]);
end

hold off;
xlabel('Iterazione'); ylabel('RMSE');
title('Convergenza SVT: RMSE medio');
grid on; legend('show');


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% MATRIX FACTORIZATION CON GRADIENT DESCENT

max_iter = [2000, 2000, 2000];
%{
lr_values     = [0.00001, 0.0001, 0.001, 0.01];
%r_values      = [5, 10, 50, 100]; troppo alti -> overfitting
r_values      = [5, 10];
lambda_values = [0.01, 0.1, 1];
%per non rifare validazione
%}
lr_values     = [0.00001];
r_values      = [10];
lambda_values = [0.01];

resultsMF = struct();
error_history = [];

figure; hold on;

for i = 1:length(test_ratios)

    % tuning
    disp('----------------------------------------------')
    disp('Tuning:')
    train_tune = split_data(i).train_mats{n_realizations + 1};
    test_tune  = split_data(i).test_mats{n_realizations + 1};
    
    [best_params, ~] = matrix_fact_gd_grid_search(train_tune, test_tune, test_matrix, ...
                                                 r_values, lambda_values, lr_values, max_iter(i));
    
    r_rank = best_params.r;
    lambda = best_params.lambda;
    lr     = best_params.lr;

    % valutazione su 50 realizzazioni
    rmse_vec = zeros(n_realizations, 1);
    time_vec = zeros(n_realizations, 1);
    rmse_hist_mat = NaN(max_iter(i), n_realizations);

    for r = 1:n_realizations
        train_matrix = split_data(i).train_mats{r};
        test_matrix  = split_data(i).test_mats{r};

        [completed_matrixMF, timeMF, error_history] = ...
                matrix_fact_gd(train_matrix, test_matrix, r_rank, lambda, max_iter(i), lr);

        completed_matrixMF = max(1, min(10, completed_matrixMF));

        rmse_vec(r) = calculate_RMSE(test_matrix, completed_matrixMF);
        time_vec(r) = timeMF.total;

        rmse_hist_mat(1:length(error_history), r) = error_history(:);
    end

    resultsMF(i).test_ratio  = test_ratios(i);
    resultsMF(i).r           = r_rank;
    resultsMF(i).lambda      = lambda;
    resultsMF(i).lr          = lr;
    resultsMF(i).rmse_mean   = mean(rmse_vec);
    resultsMF(i).rmse_std    = std(rmse_vec);
    resultsMF(i).time_mean_s = mean(time_vec);
    resultsMF(i).time_std_s  = std(time_vec);

    mean_hist = mean(rmse_hist_mat, 2, 'omitnan');
    std_hist  = std(rmse_hist_mat, 0, 2, 'omitnan');

    plot(1:max_iter(i), mean_hist, '-', 'LineWidth', 1.5, ...
        'DisplayName', ['test ratio = ', num2str(test_ratios(i))]);

    x = (1:max_iter(i))';
    upper = mean_hist + std_hist;
    lower = mean_hist - std_hist;

    fill([x; flipud(x)], [upper; flipud(lower)], 'k', ...
        'FaceAlpha', 0.08, 'EdgeColor', 'none', 'HandleVisibility','off');

    disp('-------------------------------------------------------');
    disp(['[MF] Test Ratio: ', num2str(test_ratios(i))]);
    disp(['[MF] r: ', num2str(r_rank), ', lambda: ', num2str(lambda), ', lr: ', num2str(lr)]);
    disp(['[MF] RMSE mean ± std: ', num2str(resultsMF(i).rmse_mean), ' ± ', num2str(resultsMF(i).rmse_std)]);
    disp(['[MF] Time mean ± std (s): ', num2str(resultsMF(i).time_mean_s), ' ± ', num2str(resultsMF(i).time_std_s)]);
end


hold off;
xlabel('Iterazione'); ylabel('RMSE');
title('Convergenza Matrix Factorization: RMSE medio');
grid on; legend('show');

