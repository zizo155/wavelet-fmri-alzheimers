%% Reduce 100x100 Pearson to 7x7 — 3 FREQUENCY BANDS
%% --------------------------------------------------------------
%% LH + RH combined per network (Schaefer atlas) -> 7 networks.
%%
%% DIAGONAL: the within-network blocks are averaged EXCLUDING the
%% self-connections (the 1's on the main diagonal of the 100x100),
%% because those are always 1 by definition and would inflate the
%% within-network values - and unevenly, since small networks have
%% proportionally more of them than large ones.
%%
%% Negatives are KEPT in the figures (no zeroing).
%%
%% Features for the classification = lower triangle + diagonal
%%                                 = 7 + 21 = 28 values.
%% INPUT : pearson_magnitude_100_3.mat, pearson_phase_100_3.mat
%% OUTPUT: pearson_magnitude_7x7_3.mat, pearson_phase_7x7_3.mat
%%         labelled PNGs (plot_matrix_7x7) in FC_pngs_7x7_3band/
%% --------------------------------------------------------------
clear, close all, clc

%% 1. LOAD THE 3-BAND 100x100 MATRICES
load('pearson_magnitude_100_3.mat', 'pearson_magnitude');
load('pearson_phase_100_3.mat',     'pearson_phase');

[num_subjects, num_bands, n100, ~] = size(pearson_magnitude);
fprintf('Loaded: %d subjects, %d bands, %dx%d\n', ...
    num_subjects, num_bands, n100, n100);

band_labels = {'0.04-0.08Hz', '0.02-0.04Hz', '0.01-0.02Hz'};

%% 2. NETWORK LABELS (Schaefer 100, 7 networks, LH+RH combined)
%   1 = Visual           2 = SomatoMotor   3 = DorsalAttention
%   4 = SalVentAttention 5 = Limbic        6 = Control        7 = Default
network_labels_7 = [ ...
    1  1  1  1  1  1  1  1  1  ...     % LH Vis         (ROI  1- 9,  9 ROIs)
    2  2  2  2  2  2  ...               % LH SomMot      (ROI 10-15,  6 ROIs)
    3  3  3  3  3  3  3  3  ...         % LH DorsAttn    (ROI 16-23,  8 ROIs)
    4  4  4  4  4  4  4  ...            % LH SalVentAttn (ROI 24-30,  7 ROIs)
    5  5  5  ...                        % LH Limbic      (ROI 31-33,  3 ROIs)
    6  6  6  6  ...                     % LH Cont        (ROI 34-37,  4 ROIs)
    7  7  7  7  7  7  7  7  7  7  7  7  7  ...  % LH Default (ROI 38-50, 13 ROIs)
    1  1  1  1  1  1  1  1  ...         % RH Vis         (ROI 51-58,  8 ROIs)
    2  2  2  2  2  2  2  2  ...         % RH SomMot      (ROI 59-66,  8 ROIs)
    3  3  3  3  3  3  3  ...            % RH DorsAttn    (ROI 67-73,  7 ROIs)
    4  4  4  4  4  ...                  % RH SalVentAttn (ROI 74-78,  5 ROIs)
    5  5  ...                           % RH Limbic      (ROI 79-80,  2 ROIs)
    6  6  6  6  6  6  6  6  6  ...      % RH Cont        (ROI 81-89,  9 ROIs)
    7  7  7  7  7  7  7  7  7  7  7];   % RH Default     (ROI 90-100,11 ROIs)

net_names = ["Visual","SomatoMotor","DorsAttn","SalVentAttn", ...
             "Limbic","Control","Default"];
n = 7;

assert(numel(network_labels_7) == n100, ...
    'network_labels_7 has %d entries but the matrix has %d regions.', ...
    numel(network_labels_7), n100);

fprintf('Network sizes (LH+RH combined):\n');
for k = 1:n
    fprintf('   %d %-14s %d regions\n', k, net_names(k), sum(network_labels_7==k));
end

%% 3. REDUCE TO 7x7  (num_subjects x 3 x 7 x 7)
pearson_magnitude_7x7 = zeros(num_subjects, num_bands, n, n, 'single');
pearson_phase_7x7     = zeros(num_subjects, num_bands, n, n, 'single');

for subj = 1:num_subjects
    for b = 1:num_bands
        R_mag   = squeeze(pearson_magnitude(subj, b, :, :));  % (100 x 100)
        R_phase = squeeze(pearson_phase(subj, b, :, :));      % (100 x 100)

        for i = 1:n
            for j = 1:n
                idx_i = (network_labels_7 == i);  % ROIs of network i (LH+RH)
                idx_j = (network_labels_7 == j);  % ROIs of network j (LH+RH)

                sub_mag   = R_mag(idx_i, idx_j);
                sub_phase = R_phase(idx_i, idx_j);

                if i == j
                    % ---- within-network block: drop the self-connections ----
                    d = logical(eye(size(sub_mag)));
                    sub_mag(d)   = NaN;
                    sub_phase(d) = NaN;
                    pearson_magnitude_7x7(subj, b, i, j) = ...
                        mean(sub_mag(:),   'omitnan');
                    pearson_phase_7x7(subj, b, i, j)     = ...
                        mean(sub_phase(:), 'omitnan');
                else
                    pearson_magnitude_7x7(subj, b, i, j) = mean(sub_mag(:));
                    pearson_phase_7x7(subj, b, i, j)     = mean(sub_phase(:));
                end
            end
        end
    end
    if mod(subj,25)==0 || subj==num_subjects
        fprintf('7x7 reduction done for subject %d / %d\n', subj, num_subjects);
    end
end

%% 4. SAVE THE 7x7 MATRICES
save('pearson_magnitude_7x7_3.mat', 'pearson_magnitude_7x7', 'net_names', ...
     'network_labels_7', 'band_labels', 'num_bands', 'num_subjects', '-v7.3');
save('pearson_phase_7x7_3.mat',     'pearson_phase_7x7',     'net_names', ...
     'network_labels_7', 'band_labels', 'num_bands', 'num_subjects', '-v7.3');
fprintf('\nSaved: pearson_magnitude_7x7_3.mat and pearson_phase_7x7_3.mat\n');
fprintf('Shape: %s  (N x band x 7 x 7)\n', mat2str(size(pearson_magnitude_7x7)));

nFeat = n + n*(n-1)/2;
fprintf('Features for classification (lower triangle + diagonal): %d\n', nFeat);

%% 5. SAVE PNG PER SUBJECT — Virginia's visualisation style
%% --------------------------------------------------------------
%% Uses plot_matrix_7x7.m, which is Virginia's plot_matrix adapted
%% for a 7x7 network matrix (same grid, same network colour bars on
%% the left and bottom, same colorbar on the right), with the network
%% names written on the axes.
%% NEEDS on path: plot_matrix_7x7.m
%% Negatives are KEPT (colour range -1 to 1).
%% --------------------------------------------------------------
outdir = 'FC_pngs_7x7_3band';
if ~exist(outdir, 'dir'); mkdir(outdir); end

types     = {'magnitude','phase'};
type_data = {pearson_magnitude_7x7, pearson_phase_7x7};
color_range = [-1 1];                    % negatives kept

for subj = 1:num_subjects
    for t = 1:2
        for b = 1:num_bands
            M = squeeze(type_data{t}(subj, b, :, :));   % 7 x 7

            ttl = sprintf('Subject %d | %s | %s', subj, types{t}, band_labels{b});
            plot_matrix_7x7(M, ttl, color_range, net_names);

            fname = fullfile(outdir, sprintf('%s_subj%d_band%d_7x7.png', ...
                types{t}, subj, b));
            exportgraphics(gcf, fname, 'Resolution', 110);
            close(gcf);
        end
    end

    if mod(subj, 20) == 0
        close all force; drawnow;
        fprintf('--- Graphics reset at subject %d ---\n', subj);
    end
    fprintf('PNGs saved for subject %d / %d\n', subj, num_subjects);
end

fprintf('\nPNGs are in the folder: %s\n', outdir);
fprintf('\nAll done! 7x7 3-band matrices and PNGs saved.\n');