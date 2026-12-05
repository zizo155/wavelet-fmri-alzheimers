%% MEDIA — average the 31 scales into 3 frequency bands
%% --------------------------------------------------------------
%% Loads the saved scalograms, averages scales within 3 bands,
%% then computes connectivity (100x100) per band per subject.
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. LOAD SCALOGRAMS
load('scalograms_all.mat', 'mod_all', 'phase_all', 'freqs');


[num_subjects, num_roi, numScales, T] = size(mod_all);
fprintf('Loaded scalograms: %d subj, %d roi, %d scales, %d timepoints\n', ...
    num_subjects, num_roi, numScales, T);

%% 2. DEFINE THE 3 FREQUENCY BANDS
% Nominal limits. The pipeline stores the FASTEST band first.
% Band 1: 0.04 - 0.08 Hz   (higher freq)   -> 11 scales
% Band 2: 0.02 - 0.04 Hz                   -> 10 scales
% Band 3: 0.01 - 0.02 Hz   (lower freq)    -> 10 scales
% Effective intervals are left-closed: [0.04,0.08], [0.02,0.04), [0.01,0.02).
freq_bands = [0.04, 0.08;
              0.02, 0.04;
              0.01, 0.02];
num_freq_bands = 3;

%   HIGH   band 1: 0.04 <= f <= 0.08   -> 11 scales
%   MEDIUM band 2: 0.02 <= f <  0.04   -> 10 scales
%   LOW    band 3: 0.01 <= f <  0.02   -> 10 scales
% NOTE: the two boundary scales are stored as 0.04000000000000001 and
% 0.02000000000000001 Hz, i.e. slightly above the nominal values, so the
% strict ">" below places each of them in the band ABOVE the boundary.

band_idx = cell(num_freq_bands, 1);
for i = 1:num_freq_bands
    lo = freq_bands(i,1);
    hi = freq_bands(i,2);
    if i == num_freq_bands
        % lowest band: include the lower edge (0.01) -> >=
        band_idx{i} = find(freqs >= lo & freqs <= hi);
    else
        % high & medium bands: strict > on the lower edge. The boundary scales are
% stored slightly above 0.04 / 0.02 Hz, so they fall in these bands.
        band_idx{i} = find(freqs > lo & freqs <= hi);
    end
    fprintf('Band %d (%.2f-%.2f Hz): scales %s  -> %d scales\n', i, ...
        lo, hi, mat2str(band_idx{i}(:)'), numel(band_idx{i}));
end

%% 3. GROUP + AVERAGE THE SCALES
mag_grouped   = zeros(num_subjects, num_roi, num_freq_bands, T, 'single');
phase_grouped = zeros(num_subjects, num_roi, num_freq_bands, T, 'single');

for subj = 1:num_subjects
    fprintf('Averaging subject %d / %d...\n', subj, num_subjects);

    for roi = 1:num_roi
        
        mag_total   = squeeze(mod_all(subj, roi, :, :));   % (numScales x T)
        phase_total = squeeze(phase_all(subj, roi, :, :)); % (numScales x T)

        for i = 1:num_freq_bands
            idx = band_idx{i};
            mag_sub   = mag_total(idx, :);     % (scales_in_band x T)
            phase_sub = phase_total(idx, :);

            
            % Magnitude: plain mean across the scales in this band
            mag_grouped(subj, roi, i, :) = mean(mag_sub, 1);

            % Phase: magnitude-weighted circular mean.
            
            phase_grouped(subj, roi, i, :) = circ_mean(phase_sub, mag_sub, 1);

            
        end
    end
    fprintf('Subject %d done\n', subj);
end

%% 4. SAVE THE GROUPED SCALOGRAMS (284 x 100 x 3 x 192)
save('scalograms_grouped_3.mat', ...
     'mag_grouped', 'phase_grouped', 'freq_bands', 'num_freq_bands', ...
     'num_subjects', 'num_roi', 'T', '-v7.3');
fprintf('Saved: scalograms_grouped_3.mat  (%d x %d x %d x %d)\n', ...
    num_subjects, num_roi, num_freq_bands, T);

%% 5. CONNECTIVITY (100x100) PER BAND PER SUBJECT
pearson_magnitude = zeros(num_subjects, num_freq_bands, num_roi, num_roi, 'single');
pearson_phase     = zeros(num_subjects, num_freq_bands, num_roi, num_roi, 'single');

for subj = 1:num_subjects
    for band = 1:num_freq_bands
        % (num_roi x T) signals at this band
        mag_signals   = squeeze(mag_grouped(subj, :, band, :));   % (100 x T)
        phase_signals = squeeze(phase_grouped(subj, :, band, :)); % (100 x T)

        R_mag   = corrcoef(mag_signals');    % (100 x 100)
        R_phase = corrcoef(phase_signals');  % (100 x 100)

        pearson_magnitude(subj, band, :, :) = R_mag;
        pearson_phase(subj, band, :, :)     = R_phase;
    end
    fprintf('Pearson done for subject %d\n', subj);
end

%% 6. SAVE THE 3-BAND CONNECTIVITY MATRICES
save('pearson_magnitude_100_3.mat', 'pearson_magnitude', 'freq_bands', ...
     'num_freq_bands', 'num_subjects', '-v7.3');
save('pearson_phase_100_3.mat',     'pearson_phase',     'freq_bands', ...
     'num_freq_bands', 'num_subjects', '-v7.3');
fprintf('\nSaved: pearson_magnitude_100_3.mat and pearson_phase_100_3.mat\n');

%% 7. SAVE PNGs PER SUBJECT  
%% --------------------------------------------------------------
band_labels = {'0.04-0.08Hz', '0.02-0.04Hz', '0.01-0.02Hz'};

outdir = 'FC_pngs_3band';
if ~exist(outdir, 'dir'); mkdir(outdir); end


load label_7n_brain_matrix.mat            % provides brain_matrix
voxels  = 100;
network = 7;
vet_label = ["L-Visual","L-Somatomotor","L-Dorsal\_Attention","L-Ventral\_Attention",...
    "L-Limbic","L-Control","L-Default",...
    "R-Visual","R-Somatomotor","R-Dorsal\_Attention","R-Ventral\_Attention",...
    "R-Limbic","R-Control","R-Default"];
[vet_dist, vet_label, vet_color, vet_cum] = label(brain_matrix, voxels, network, vet_label);
color_range = [-1 1];                     % negatives kept

types     = {'magnitude','phase'};
type_data = {pearson_magnitude, pearson_phase};

for subj = 1:num_subjects
    for t = 1:2
        for band = 1:num_freq_bands
            M = squeeze(type_data{t}(subj, band, :, :));   % negatives kept

            ttl = sprintf('Subject %d | %s | %s', subj, types{t}, band_labels{band});
            plot_matrix(M, ttl, color_range, voxels, vet_dist, vet_label, vet_color, vet_cum);
            colorbar;

            fname = fullfile(outdir, sprintf('%s_subj%d_band%d.png', ...
                types{t}, subj, band));
            exportgraphics(gcf, fname, 'Resolution', 100);
            close(gcf);
        end
    end

    if mod(subj, 20) == 0
        close all force; drawnow;
        fprintf('  ...graphics cleaned at subject %d\n', subj);
    end
    fprintf('PNGs saved for subject %d / %d\n', subj, num_subjects);
end

fprintf('\nPNGs are in the folder: %s\n', outdir);
fprintf('\n========== MEDIA (3-band averaging) DONE ==========\n');