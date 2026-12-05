%% POINT 4 — GROUP AVERAGE MATRICES (CN vs AD), 3 bands, mag & phase
%% --------------------------------------------------------------
%% For each frequency band, split subjects into CN and AD (AD = MCI +
%% Dementia), then average the 100x100 connectivity matrices across
%% the subjects in each group. Gives 12 matrices:
%%   2 groups x 3 bands x 2 types (mag/phase) = 12.
%%
%% Negatives are KEPT 
%%
%% INPUT : pearson_magnitude_100_3.mat, pearson_phase_100_3.mat,
%%         dataset_zohreh.csv
%% OUTPUT: GroupAvg_<type>_<group>_band<b>.png   (12 figures)
%%         GroupAvg_matrices.mat  (all 12 matrices stored)
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. LOAD CONNECTIVITY + LABELS
load('pearson_magnitude_100_3.mat', 'pearson_magnitude');
load('pearson_phase_100_3.mat',     'pearson_phase');
[num_subjects, num_bands, n, ~] = size(pearson_magnitude);

T = readtable('dataset_zohreh.csv');
DX = string(T.DX);
isCN = (DX == "CN");
isAD = (DX == "MCI" | DX == "Dementia");   % AD = MCI + Dementia
fprintf('CN: %d | AD (MCI+Dementia): %d\n', sum(isCN), sum(isAD));

band_labels = {'0.04-0.08Hz','0.02-0.04Hz','0.01-0.02Hz'};

%% 2. SET UP Plot Lable 
load label_7n_brain_matrix.mat        % provides brain_matrix
voxels  = 100;
network = 7;
vet_label = ["L-Visual","L-Somatomotor","L-Dorsal\_Attention","L-Ventral\_Attention",...
    "L-Limbic","L-Control","L-Default",...
    "R-Visual","R-Somatomotor","R-Dorsal\_Attention","R-Ventral\_Attention",...
    "R-Limbic","R-Control","R-Default"];
[vet_dist, vet_label, vet_color, vet_cum] = label(brain_matrix, voxels, network, vet_label);
color_range = [-1 1];                 % negatives kept

%% 3. COMPUTE THE 12 GROUP-AVERAGE MATRICES + VISUALIZE
types      = {'magnitude','phase'};
type_data  = {pearson_magnitude, pearson_phase};
groups     = {'CN','AD'};
group_mask = {isCN, isAD};

% storage
GroupAvg = struct();

for t = 1:2
    data4d = type_data{t};
    for g = 1:2
        mask = group_mask{g};
        for b = 1:num_bands
            % average across subjects in this group, this band
            M = squeeze(mean(data4d(mask, b, :, :), 1));   % 100x100

            GroupAvg.(types{t}).(groups{g}){b} = M;

            % visualize with function
            ttl = sprintf('%s | %s | %s', types{t}, groups{g}, band_labels{b});
            plot_matrix(M, ttl, color_range, voxels, vet_dist, vet_label, vet_color, vet_cum);
            colorbar;
            fname = sprintf('GroupAvg_%s_%s_band%d.png', types{t}, groups{g}, b);
            saveas(gcf, fname);
            close(gcf);
            fprintf('Saved: %s\n', fname);
        end
    end
end

%% 4. SAVE ALL 12 MATRICES
save('GroupAvg_matrices.mat', 'GroupAvg', 'band_labels', 'types', 'groups');
fprintf('\nSaved: GroupAvg_matrices.mat (12 matrices)\n');
fprintf('\n========== POINT 4 DONE ==========\n');