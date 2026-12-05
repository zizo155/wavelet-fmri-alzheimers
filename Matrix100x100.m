%% NG1 - BINARIZED 100x100 PERCENTAGE MATRICES  (ONE FIGURE)
%% --------------------------------------------------------------
%% A single composite figure, 2 rows x 12 columns:
%%
%%         |     MAGNITUDE          |        PHASE
%%         | positive  | negative   | positive  | negative
%%         | B1 B2 B3  | B1 B2 B3   | B1 B2 B3  | B1 B2 B3
%%   CN    | [] [] []  | [] [] []   | [] [] []  | [] [] []
%%   AD    | [] [] []  | [] [] []   | [] [] []  | [] [] []
%%
%% Every cell is the PERCENTAGE of subjects in that group with a
%% connection of that sign at that pair of parcels, so CN and AD sit
%% on the same 0-100 scale despite their unequal sizes.
%%
%% FREQUENCY BANDS - the boundaries are exclusive on the lower edge
%% for the two upper bands, exactly as in Step1_Build_3band_matrices.m,
%% so every scale belongs to one band and one band only:
%%
%%   B1  0.01 <= f <= 0.02 Hz   ->  11 scales
%%   B2  0.02 <  f <= 0.04 Hz   ->  10 scales
%%   B3  0.04 <  f <= 0.08 Hz   ->  10 scales
%%
%% NEEDS on path : plot_matrix.m, label.m
%% INPUT  : pearson_magnitude_100_3.mat, pearson_phase_100_3.mat,
%%          label_7n_brain_matrix.mat, dataset_zohreh.csv
%% OUTPUT : NG1_binarized_100x100.png / .pdf   (one figure)
%%          panels in NG1_panels/
%% --------------------------------------------------------------
clear; close all; clc;
opengl software                     % avoids the graphics timeout

%% 1. LOAD
load('pearson_magnitude_100_3.mat', 'pearson_magnitude');
load('pearson_phase_100_3.mat',     'pearson_phase');
[num_subjects, num_bands, n, ~] = size(pearson_magnitude);

Tbl  = readtable('dataset_zohreh.csv');
DX   = string(Tbl.DX);
isCN = (DX == "CN");
isAD = (DX == "MCI" | DX == "Dementia");
nCN  = sum(isCN);  nAD = sum(isAD);
fprintf('%dx%d | CN: %d | AD: %d | bands: %d\n', n, n, nCN, nAD, num_bands);

% displayed low -> medium -> high; stored order is high, medium, low
band_order  = [3 2 1];
band_labels = {'B1:  0.01 \leq f \leq 0.02 Hz', ...
               'B2:  0.02 < f \leq 0.04 Hz', ...
               'B3:  0.04 < f \leq 0.08 Hz'};

types      = {'magnitude', 'phase'};
type_data  = {pearson_magnitude, pearson_phase};
groups     = {'CN', 'AD'};
group_mask = {isCN, isAD};
group_n    = [nCN, nAD];
signs      = {'pos', 'neg'};
sign_name  = {'positive', 'negative'};

color_range = [0 100];

%% 2. NETWORK LABELS FOR plot_matrix
load label_7n_brain_matrix.mat            % provides brain_matrix
voxels  = 100;
network = 7;
vet_label = ["L-Visual","L-Somatomotor","L-Dorsal\_Attention","L-Ventral\_Attention",...
    "L-Limbic","L-Control","L-Default",...
    "R-Visual","R-Somatomotor","R-Dorsal\_Attention","R-Ventral\_Attention",...
    "R-Limbic","R-Control","R-Default"];
[vet_dist, vet_label, vet_color, vet_cum] = label(brain_matrix, voxels, network, vet_label);

%% 3. PERCENTAGE MATRICES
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
fprintf('Percentage matrices computed.\n');

%% 4. WRITE THE 24 INDIVIDUAL PANELS
paneldir = 'NG1_panels';
if ~exist(paneldir, 'dir'); mkdir(paneldir); end

k = 0;
for t = 1:2
    for sgn = 1:2
        for g = 1:2
            for b = 1:num_bands
                M = BinPct.(types{t}).(groups{g}).(signs{sgn}){b};
                plot_matrix(M, '', color_range, voxels, ...
                    vet_dist, vet_label, vet_color, vet_cum);
                colorbar;
                fname = fullfile(paneldir, sprintf('%s_%s_%s_band%d.png', ...
                    types{t}, signs{sgn}, groups{g}, b));
                exportgraphics(gcf, fname, 'Resolution', 150);
                close(gcf);
                k = k + 1;
                if mod(k, 4) == 0, close all force; drawnow; end
            end
        end
    end
end
fprintf('%d panels written.\n', k);

%% 5. ASSEMBLE THE SINGLE COMPOSITE FIGURE
fig = figure('Position', [10 10 3000 620], 'Color', 'w');
tl  = tiledlayout(fig, 2, 12, 'TileSpacing', 'compact', 'Padding', 'compact');

for g = 1:2                                  % rows: CN then AD
    for t = 1:2                              % magnitude block, then phase block
        for sgn = 1:2                        % positive block, then negative
            for bb = 1:num_bands
                b = band_order(bb);
                nexttile;
                img = imread(fullfile(paneldir, sprintf('%s_%s_%s_band%d.png', ...
                    types{t}, signs{sgn}, groups{g}, b)));
                imshow(img);

                if g == 1
                    title(sprintf('%s, %s\n%s', types{t}, sign_name{sgn}, ...
                        band_labels{bb}), 'FontSize', 8, 'FontWeight', 'normal');
                end
                if t == 1 && sgn == 1 && bb == 1
                    ylabel(groups{g}, 'FontSize', 14, 'FontWeight', 'bold', ...
                        'Visible', 'on');
                end
            end
        end
    end
end

title(tl, ['Binarised connectivity, 100 \times 100: percentage of subjects ' ...
    'with a positive or negative connection'], ...
    'FontSize', 14, 'FontWeight', 'bold');

exportgraphics(fig, 'NG1_binarized_100x100.png', 'Resolution', 200);
exportgraphics(fig, 'NG1_binarized_100x100.pdf', 'ContentType', 'vector');
close(fig);
fprintf('Saved: NG1_binarized_100x100.png / .pdf\n');

save('NG1_BinPct100_matrices.mat', 'BinPct', 'band_labels', 'types', ...
     'groups', 'nCN', 'nAD');
fprintf('\n========== NG1 DONE ==========\n');