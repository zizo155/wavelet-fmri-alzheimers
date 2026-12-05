%% STEP 2 (7x7) — GROUP AVERAGE MATRICES, CN vs AD, 3 bands
%% --------------------------------------------------------------
%% Same as the 100x100 version but on the 7x7 network matrices.
%% Plotted with plot_matrix_7x7.m 
%% -> 12 matrices: 2 groups x 3 bands x 2 types.
%% Negatives are KEPT. The 7 network names are shown on the axes.
%% INPUT : pearson_magnitude_7x7_3.mat, pearson_phase_7x7_3.mat,
%%         dataset_zohreh.csv
%% OUTPUT: GroupAvg7x7_<type>_<group>_band<b>.png   (12 figures)
%%         GroupAvg7x7_matrices.mat
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. LOAD
load('pearson_magnitude_7x7_3.mat', 'pearson_magnitude_7x7', 'net_names');
load('pearson_phase_7x7_3.mat',     'pearson_phase_7x7');
[num_subjects, num_bands, n, ~] = size(pearson_magnitude_7x7);
fprintf('%dx%d | %d subjects | %d bands\n', n, n, num_subjects, num_bands);

T = readtable('dataset_zohreh.csv');
DX = string(T.DX);
isCN = (DX == "CN");
isAD = (DX == "MCI" | DX == "Dementia");
fprintf('CN: %d | AD: %d\n', sum(isCN), sum(isAD));

band_labels = {'0.04-0.08Hz','0.02-0.04Hz','0.01-0.02Hz'};
types       = {'magnitude','phase'};
type_data   = {pearson_magnitude_7x7, pearson_phase_7x7};
groups      = {'CN','AD'};
group_mask  = {isCN, isAD};
color_range = [-1 1];                      % negatives kept

%% 2. AVERAGE ACROSS SUBJECTS + VISUALISE
GroupAvg = struct();
for t = 1:2
    data4d = type_data{t};
    for g = 1:2
        mask = group_mask{g};
        for b = 1:num_bands
            M = squeeze(mean(data4d(mask, b, :, :), 1));    % 7 x 7
            GroupAvg.(types{t}).(groups{g}){b} = M;

            ttl = sprintf('%s | %s | %s', types{t}, groups{g}, band_labels{b});

            plot_matrix_7x7(M, ttl, color_range, net_names);

            fname = sprintf('GroupAvg7x7_%s_%s_band%d.png', types{t}, groups{g}, b);
            exportgraphics(gcf, fname, 'Resolution', 120);
            close(gcf);
            fprintf('Saved: %s\n', fname);
        end
    end
end

%% 3. SAVE
save('GroupAvg7x7_matrices.mat', 'GroupAvg', 'band_labels', 'types', 'groups', 'net_names');
fprintf('\nSaved: GroupAvg7x7_matrices.mat (12 matrices)\n');
fprintf('\n========== STEP 2 (7x7) DONE ==========\n');