%% Reduce 100x100 Pearson to 7x7 (LH + RH combined per network, Schaefer atlas)
%% --------------------------------------------------------------
%% DIAGONAL: the within-network blocks are averaged EXCLUDING the
%% self-connections (the 1's on the main diagonal of the 100x100),
%% because those are always 1 by definition and would inflate the
%% within-network values - and unevenly, since small networks have
%% proportionally more of them than large ones.
%%
%% Negatives are KEPT in the figures 
%% --------------------------------------------------------------
clear, close, clc

% Load precomputed 100x100 matrices (from CWTPearson100.m)
load('pearson_magnitude_100.mat');  % pearson_magnitude, freqs, numScales, num_subjects
load('pearson_phase_100.mat');      % pearson_phase

%% Network labels for 7x7
% LH and RH regions of the SAME network -> SAME label (1 to 7)
%   1 = Visual          2 = SomatoMotor    3 = DorsalAttention
%   4 = SalVentAttention 5 = Limbic        6 = Control          7 = Default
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

assert(numel(network_labels_7) == 100, ...
    'network_labels_7 has %d entries, expected 100.', numel(network_labels_7));

%% Reduce to 7x7
% Shape: (num_subjects x numScales x 7 x 7)
pearson_magnitude_7x7 = zeros(num_subjects, numScales, n, n, 'single');
pearson_phase_7x7     = zeros(num_subjects, numScales, n, n, 'single');

for subj = 1:num_subjects
    for scale = 1:numScales
        R_mag   = squeeze(pearson_magnitude(subj, scale, :, :));  % (100 x 100)
        R_phase = squeeze(pearson_phase(subj, scale, :, :));      % (100 x 100)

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
                    pearson_magnitude_7x7(subj, scale, i, j) = ...
                        mean(sub_mag(:),   'omitnan');
                    pearson_phase_7x7(subj, scale, i, j)     = ...
                        mean(sub_phase(:), 'omitnan');
                else
                    pearson_magnitude_7x7(subj, scale, i, j) = mean(sub_mag(:));
                    pearson_phase_7x7(subj, scale, i, j)     = mean(sub_phase(:));
                end
            end
        end
    end
    fprintf('7x7 reduction done for subject %d / %d\n', subj, num_subjects);
end

%% Save 7x7 matrices
save('pearson_magnitude_7x7.mat', 'pearson_magnitude_7x7', 'net_names', ...
     'network_labels_7', 'freqs', 'numScales', 'num_subjects', '-v7.3');
save('pearson_phase_7x7.mat',     'pearson_phase_7x7',     'net_names', ...
     'network_labels_7', 'freqs', 'numScales', 'num_subjects', '-v7.3');
fprintf('\nSaved: pearson_magnitude_7x7.mat and pearson_phase_7x7.mat\n');

%% Save PNG for all subjects (7x7), negatives kept
for subj = 1:num_subjects

    % --- Magnitude ---
    fig1 = figure('Position', [100 100 1800 600], 'Visible', 'off', ...
                  'Renderer', 'painters');
    sgtitle(sprintf('Subject %d - Magnitude FC 7x7 (one matrix per scale)', subj), ...
        'FontSize', 14);
    for scale = 1:numScales
        subplot(3, 11, scale);
        M_plot = squeeze(pearson_magnitude_7x7(subj, scale, :, :));
        % negatives kept (no zeroing)
        imagesc(M_plot);
        colormap(jet);
        clim([-1 1]);
        title(sprintf('%.3f Hz', freqs(scale)), 'FontSize', 7);
        axis off;
    end
    drawnow;
    exportgraphics(fig1, sprintf('magnitude_subject%d_7x7.png', subj), ...
        'Resolution', 100);
    close(fig1);

    % --- Phase ---
    fig2 = figure('Position', [100 100 1800 600], 'Visible', 'off', ...
                  'Renderer', 'painters');
    sgtitle(sprintf('Subject %d - Phase FC 7x7 (one matrix per scale)', subj), ...
        'FontSize', 14);
    for scale = 1:numScales
        subplot(3, 11, scale);
        M_plot = squeeze(pearson_phase_7x7(subj, scale, :, :));
        % negatives kept (no zeroing)
        imagesc(M_plot);
        colormap(jet);
        clim([-1 1]);
        title(sprintf('%.3f Hz', freqs(scale)), 'FontSize', 7);
        axis off;
    end
    drawnow;
    exportgraphics(fig2, sprintf('phase_subject%d_7x7.png', subj), ...
        'Resolution', 100);
    close(fig2);

    fprintf('PNG saved for subject %d / %d\n', subj, num_subjects);

    if mod(subj, 20) == 0
        close all force;
        drawnow;
        fprintf('--- Graphics reset at subject %d ---\n', subj);
    end
end

fprintf('\nAll done! 7x7 matrices and PNGs saved.\n');