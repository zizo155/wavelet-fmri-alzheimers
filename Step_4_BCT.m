%% STEP 4 (7x7) — BCT MEASURES: per-node + global, 3 bands
%% --------------------------------------------------------------
%% For every subject and band, for BOTH magnitude and phase:
%%   - 6 LOCAL (node-level) measures, kept PER NODE (6 x 7 values)
%%   - 6 GLOBAL measures (one value each)
%% Local efficiency is REMOVED (too slow). No per-node mean is taken.
%%
%% Saved in TWO SEPARATE FILES:
%%   BCT_features_perNode_7x7.mat -> local_mag, local_phase
%%   BCT_features_global_7x7.mat  -> global_mag, global_phase
%%
%% Preprocessing per matrix: diag 0, symmetric, positives only,
%% NO threshold, normalize [0,1].
%%
%% NOTE: a 7-node graph is very small, so measures such as
%% betweenness, modularity and path length have little room to vary
%% compared with the 100-node case. They are still computed, but
%% should be interpreted with that in mind.
%%
%% INPUT : pearson_magnitude_7x7_3.mat, pearson_phase_7x7_3.mat
%% OUTPUT: BCT_features_perNode_7x7.mat, BCT_features_global_7x7.mat
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. BCT TOOLBOX
addpath(fullfile('..','..','external','BCT'));   % Brain Connectivity Toolbox, see README
if exist('degrees_und','file'); fprintf('BCT loaded!\n'); else
    fprintf('BCT NOT found! Check the addpath line!\n'); return; end

%% 2. LOAD
load('pearson_magnitude_7x7_3.mat', 'pearson_magnitude_7x7');
load('pearson_phase_7x7_3.mat', 'pearson_phase_7x7');
MAG = pearson_magnitude_7x7;  PHA = pearson_phase_7x7;
[num_subjects, num_bands, n, ~] = size(MAG);
fprintf('%d subjects, %d bands, %dx%d\n', num_subjects, num_bands, n, n);

band_labels  = {'0.04-0.08Hz','0.02-0.04Hz','0.01-0.02Hz'};
local_names  = {'degree','strength','clustering','betweenness', ...
                'eigenvector','participation'};              % 6 local
global_names = {'path_length','global_efficiency','modularity', ...
                'density','transitivity','assortativity'};   % 6 global
nLoc = numel(local_names);
nGlo = numel(global_names);

%% 3. STORAGE
local_mag    = zeros(num_subjects, num_bands, nLoc, n);
local_phase  = zeros(num_subjects, num_bands, nLoc, n);
global_mag   = zeros(num_subjects, num_bands, nGlo);
global_phase = zeros(num_subjects, num_bands, nGlo);

%% 4. MAIN LOOP
for subj = 1:num_subjects
    for b = 1:num_bands
        [Lm, Gm] = bct_perNode(squeeze(MAG(subj,b,:,:)), n);
        [Lp, Gp] = bct_perNode(squeeze(PHA(subj,b,:,:)), n);
        local_mag(subj,b,:,:)   = Lm;   global_mag(subj,b,:)   = Gm;
        local_phase(subj,b,:,:) = Lp;   global_phase(subj,b,:) = Gp;
    end
    if mod(subj,25)==0 || subj==num_subjects
        fprintf('Done subject %d / %d\n', subj, num_subjects);
    end
end

%% 5. SAVE — TWO SEPARATE FILES
% ---- (a) PER-NODE (local) features ----
save('BCT_features_perNode_7x7.mat', ...
     'local_mag','local_phase','local_names','band_labels', ...
     'num_subjects','num_bands','-v7.3');
fprintf('\nSaved: BCT_features_perNode_7x7.mat\n');
fprintf('   local_mag / local_phase : %s  (N x band x 6 x %d)\n', ...
    mat2str(size(local_mag)), n);

% ---- (b) GLOBAL features ----
save('BCT_features_global_7x7.mat', ...
     'global_mag','global_phase','global_names','band_labels', ...
     'num_subjects','num_bands','-v7.3');
fprintf('Saved: BCT_features_global_7x7.mat\n');
fprintf('   global_mag / global_phase : %s  (N x band x 6)\n', ...
    mat2str(size(global_mag)));

fprintf('\n========== STEP 4 (7x7) DONE ==========\n');


%% ============================================================
%% LOCAL FUNCTION: preprocessing + per-node local + global
%% ============================================================
function [Lmat, Gvec] = bct_perNode(M, n)
    % ---- preprocessing (no threshold) ----
    M = M - diag(diag(M));        % zero diagonal
    M = (M + M')/2;               % symmetric
    M(M < 0) = 0;                 % positives only (measures need >= 0)
    mx = max(M(:)); if mx > 0, M = M / mx; end   % normalize to [0,1]

    Len = weight_conversion(M, 'lengths');

    % ---- 6 LOCAL measures, one value PER NODE (each 1 x n) ----
    deg = degrees_und(M);
    str = strengths_und(M);
    CC  = clustering_coef_wu(M)';
    if n > 2
        BC = betweenness_wei(Len)' / ((n-1)*(n-2));
    else
        BC = zeros(1,n);
    end
    EC  = eigenvector_centrality_und(M)';
    [Ci, Q] = modularity_und(M);
    PC  = participation_coef(M, Ci)';

    Lmat = [deg; str; CC; BC; EC; PC];     % 6 x n

    % ---- 6 GLOBAL measures (scalars) ----
    D = distance_wei(Len);
    [L, GE] = charpath(D, 0, 0);
    dens = density_und(M);
    Tr   = transitivity_wu(M);
    AC   = assortativity_wei(M, 0);

    Gvec = [L, GE, Q, dens, Tr, AC];       % 1 x 6
end