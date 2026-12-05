%% STEP 3 (100x100) — BINARIZE pos/neg + PERCENTAGE per group
%% --------------------------------------------------------------
%% For each subject/band/type:
%%   positive binary matrix = (M > 0)
%%   negative binary matrix = (M < 0)
%% For each group (CN, AD) the binary matrices are SUMMED and then
%% divided by the number of subjects in that group, x100.
%%
%% -> each value is the PERCENTAGE of subjects in that group having
%%    a positive (or negative) connection at that pair, so CN and AD
%%    are on the SAME 0-100%% scale and can be compared directly.
%%         dataset_zohreh.csv
%% OUTPUT: BinPct100_<type>_<sign>_<group>_band<b>.png
%%         BinPct100_matrices.mat
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. LOAD
load('pearson_magnitude_100_3.mat', 'pearson_magnitude');
load('pearson_phase_100_3.mat',     'pearson_phase');
[num_subjects, num_bands, n, ~] = size(pearson_magnitude);

Tbl  = readtable('dataset_zohreh.csv');
DX   = string(Tbl.DX);
isCN = (DX == "CN");
isAD = (DX == "MCI" | DX == "Dementia");
nCN  = sum(isCN);  nAD = sum(isAD);
fprintf('100x100 | CN: %d | AD: %d\n', nCN, nAD);

band_labels = {'0.04-0.08Hz','0.02-0.04Hz','0.01-0.02Hz'};
types       = {'magnitude','phase'};
type_data   = {pearson_magnitude, pearson_phase};
groups      = {'CN','AD'};
group_mask  = {isCN, isAD};
group_n     = [nCN, nAD];

%% 2. NETWORK LABELS 
load label_7n_brain_matrix.mat            % provides brain_matrix
voxels  = 100;
network = 7;
vet_label = ["L-Visual","L-Somatomotor","L-Dorsal\_Attention","L-Ventral\_Attention",...
    "L-Limbic","L-Control","L-Default",...
    "R-Visual","R-Somatomotor","R-Dorsal\_Attention","R-Ventral\_Attention",...
    "R-Limbic","R-Control","R-Default"];
[vet_dist, vet_label, vet_color, vet_cum] = label(brain_matrix, voxels, network, vet_label);

color_range = [0 100];        % percentage scale, same for both groups

%% 3. COMPUTE PERCENTAGE MATRICES
BinPct = struct();
for t = 1:2
    data4d = type_data{t};
    for g = 1:2
        idx = find(group_mask{g});
        Ng  = group_n(g);
        for b = 1:num_bands
            possum = zeros(n,n);
            negsum = zeros(n,n);
            for s = idx(:)'
                M = squeeze(data4d(s, b, :, :));
                possum = possum + double(M > 0);
                negsum = negsum + double(M < 0);
            end
            BinPct.(types{t}).(groups{g}).pos{b} = 100 * possum / Ng;
            BinPct.(types{t}).(groups{g}).neg{b} = 100 * negsum / Ng;
        end
    end
end
fprintf('Percentage matrices computed (0-100%% for both groups).\n');

%% 4. VISUALISE
signs     = {'pos','neg'};
sign_name = {'positive','negative'};
for t = 1:2
    for sgn = 1:2
        for g = 1:2
            for b = 1:num_bands
                M   = BinPct.(types{t}).(groups{g}).(signs{sgn}){b};
                ttl = sprintf('%s | %s | %s | %s  (%% of subjects)', ...
                    types{t}, sign_name{sgn}, groups{g}, band_labels{b});

                plot_matrix(M, ttl, color_range, voxels, ...
                    vet_dist, vet_label, vet_color, vet_cum);
                colorbar;

                fname = sprintf('BinPct100_%s_%s_%s_band%d.png', ...
                    types{t}, sign_name{sgn}, groups{g}, b);
                exportgraphics(gcf, fname, 'Resolution', 110);
                close(gcf);
                fprintf('Saved: %s\n', fname);
            end
        end
    end
end

%% 5. SAVE
save('BinPct100_matrices.mat', 'BinPct', 'band_labels', 'types', 'groups', 'nCN', 'nAD');
fprintf('\nSaved: BinPct100_matrices.mat\n');
fprintf('Values are PERCENTAGES (0-100) so CN and AD are comparable.\n');
fprintf('\n========== STEP 3 (100x100) DONE ==========\n');