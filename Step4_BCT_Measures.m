%% POINT 6 — BCT FEATURES: local (6x100) + global (6), 3 bands
%% --------------------------------------------------------------
%% For every subject (all) and band (3), for BOTH magnitude and
%% phase, compute:
%%   - 6 LOCAL (node-level) measures, kept PER NODE (100 values each)
%%   - 6 GLOBAL measures (one value each)
%% Local efficiency is REMOVED. The per-node mean is NOT taken
%% (Ilaria point 6): we keep the full 100 values per local measure.
%%
%% Stored for easy classification:
%%   local_mag   : N_subjects x 3 x 6 x 100
%%   global_mag  : N_subjects x 3 x 6
%%   (and the phase versions)
%%
%% Preprocessing per matrix: diag 0, symmetric, positives only,
%% NO threshold, normalize to [0,1].
%%
%% INPUT : pearson_magnitude_100_3.mat, pearson_phase_100_3.mat
%% OUTPUT: BCT_features_perNode_3band.mat
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. BCT TOOLBOX
addpath(fullfile('..','..','external','BCT'));   % Brain Connectivity Toolbox, see README
if exist('degrees_und','file'); fprintf('BCT loaded!\n'); else
    fprintf('BCT NOT found!\n'); return; end

%% 2. LOAD
load('pearson_magnitude_100_3.mat', 'pearson_magnitude');
load('pearson_phase_100_3.mat',     'pearson_phase');
[num_subjects, num_bands, n, ~] = size(pearson_magnitude);
fprintf('%d subjects, %d bands, %dx%d\n', num_subjects, num_bands, n, n);

local_names  = {'degree','strength','clustering','betweenness', ...
                'eigenvector','participation'};       % 6 local (LE removed)
global_names = {'path_length','global_efficiency','modularity', ...
                'density','transitivity','assortativity'};  % 6 global
band_labels = {'0.04-0.08Hz','0.02-0.04Hz','0.01-0.02Hz'};
nLoc = numel(local_names);   % 6
nGlo = numel(global_names);  % 6

%% 3. STORAGE
% local : N x band x measure x node   |  global : N x band x measure
local_mag   = zeros(num_subjects, num_bands, nLoc, n);
local_phase = zeros(num_subjects, num_bands, nLoc, n);
global_mag   = zeros(num_subjects, num_bands, nGlo);
global_phase = zeros(num_subjects, num_bands, nGlo);

%% 4. MAIN LOOP
for subj = 1:num_subjects
    for b = 1:num_bands
        [Lm, Gm] = bct_perNode(squeeze(pearson_magnitude(subj,b,:,:)), n);
        [Lp, Gp] = bct_perNode(squeeze(pearson_phase(subj,b,:,:)),     n);
        local_mag(subj,b,:,:)   = Lm;   global_mag(subj,b,:)   = Gm;
        local_phase(subj,b,:,:) = Lp;   global_phase(subj,b,:) = Gp;
    end
    if mod(subj,25)==0 || subj==num_subjects
        fprintf('Done subject %d / %d\n', subj, num_subjects);
    end
end

%% 5. SAVE
% ---- (a) per-node (local) features ----
save('BCT_features_perNode.mat', ...
     'local_mag','local_phase','local_names','band_labels', ...
     'num_subjects','num_bands','-v7.3');

% ---- (b) global features ----
save('BCT_features_global.mat', ...
     'global_mag','global_phase','global_names','band_labels', ...
     'num_subjects','num_bands','-v7.3');



%% ============================================================
%% LOCAL FUNCTION: per-node local (6x100) + global (6)
%% ============================================================
function [Lmat, Gvec] = bct_perNode(M, n)
    % preprocessing (no threshold)
    M = M - diag(diag(M));
    M = (M + M')/2;
    M(M < 0) = 0;
    mx = max(M(:)); if mx > 0, M = M / mx; end

    Len = weight_conversion(M, 'lengths');

    % --- 6 LOCAL measures, per node (each is 1 x n) ---
    deg = degrees_und(M);                 % 1 x n
    str = strengths_und(M);               % 1 x n
    CC  = clustering_coef_wu(M)';         % 1 x n
    BC  = betweenness_wei(Len)' / ((n-1)*(n-2));   % 1 x n (normalized)
    EC  = eigenvector_centrality_und(M)'; % 1 x n
    [Ci, Q] = modularity_und(M);
    PC  = participation_coef(M, Ci)';     % 1 x n

    Lmat = [deg; str; CC; BC; EC; PC];    % 6 x n   (rows = measures)

    % --- 6 GLOBAL measures (scalars) ---
    D = distance_wei(Len);
    [L, GE] = charpath(D, 0, 0);
    dens = density_und(M);
    Tr   = transitivity_wu(M);
    AC   = assortativity_wei(M, 0);

    Gvec = [L, GE, Q, dens, Tr, AC];      % 1 x 6
end