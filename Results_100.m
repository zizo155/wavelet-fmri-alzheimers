%% CWT Morlet transform of time series for every subject and ROI
clear, close, clc

% Load timeseries [284x192x100]
load('dataset_zohreh.mat', 'timeseries');

% Time Replication and Fs
TR = 3;                     % sampling period (seconds)
fs = 1/TR;                  % sampling frequency (Hz)
Fmin = 0.01;                % min freq (Hz)
Fmax = 0.08;                % max freq (Hz)
voices_per_octave = 10;     % voices per octave
wavelet_type = 'amor';      % analytical morlet

[num_subjects, T, num_roi] = size(timeseries);

%% Creation of a filter bank
fb = cwtfilterbank( ...
    'SignalLength', T, ...
    'SamplingFrequency', fs, ...
    'Wavelet', wavelet_type, ...
    'VoicesPerOctave', voices_per_octave, ...
    'FrequencyLimits', [Fmin Fmax]);

%% Frequencies
freqs = centerFrequencies(fb);
numScales = numel(freqs);
fprintf('Number of scales: %d\n', numScales);

%% Store magnitude and phase for all subjects and ROIs
% Shape: (num_subjects × num_roi × numScales × T)
mod_all   = zeros(num_subjects, num_roi, numScales, T, 'single');
phase_all = zeros(num_subjects, num_roi, numScales, T, 'single');

%% Apply CWT for every subject and every ROI
for subj = 1:num_subjects
    fprintf('Processing subject %d / %d...\n', subj, num_subjects);

    for roi = 1:num_roi
        % Select time series for this subject and ROI (192 timepoints)
        x = squeeze(timeseries(subj, :, roi));

        % Apply CWT using filter bank
        % cfs shape - - (numScales × T)
        [cfs, f] = wt(fb, x);

        % Remove the micro-oscillations
        cfs(abs(cfs) < 10e-6) = 0;

        % Magnitude - - abs() 
        mod_all(subj, roi, :, :) = abs(cfs);

        % Phase - - angle()
        phase_all(subj, roi, :, :) = angle(cfs);
    end

    fprintf('Subject %d done \n', subj);
end

%% Compute 31 Pearson correlation matrices (100×100) per subject

% Shape: (num_subjects × numScales × num_roi × num_roi)
pearson_magnitude = zeros(num_subjects, numScales, num_roi, num_roi, 'single');
pearson_phase     = zeros(num_subjects, numScales, num_roi, num_roi, 'single');

for subj = 1:num_subjects
    for scale = 1:numScales

        % Extract all ROI signals at this scale - - (num_roi × T)
        mag_signals   = squeeze(mod_all(subj, :, scale, :));    % (100 × 192)
        phase_signals = squeeze(phase_all(subj, :, scale, :));  % (100 × 192)

        % Pearson correlation 
        R_mag   = corrcoef(mag_signals');    % (100 × 100)
        R_phase = corrcoef(phase_signals');  % (100 × 100)

        % Store the 100×100 matrix for this subject and scale
        pearson_magnitude(subj, scale, :, :) = R_mag;
        pearson_phase(subj, scale, :, :)     = R_phase;

    end
    fprintf('Pearson done for subject %d \n', subj);
end

%% Save 100x100 matrices to .mat files
save('pearson_magnitude_100.mat', 'pearson_magnitude', 'freqs', 'numScales', 'num_subjects', '-v7.3');
save('pearson_phase_100.mat',     'pearson_phase',     'freqs', 'numScales', 'num_subjects', '-v7.3');
fprintf('\nSaved: pearson_magnitude_100.mat and pearson_phase_100.mat\n');
save('scalograms_all.mat', 'mod_all', 'phase_all', 'freqs', '-v7.3');


%% Save PNG for all 284 subjects (100x100)

for subj = 1:num_subjects

    % --- Magnitude ---
    fig1 = figure('Position', [100 100 1800 600], 'Visible', 'off');
    sgtitle(sprintf('Subject %d - Magnitude FC 100x100', subj));
    for scale = 1:numScales
        subplot(3, 11, scale);
        M_plot = squeeze(pearson_magnitude(subj, scale, :, :));
        M_plot(M_plot < 0) = 0;
        imagesc(M_plot);
        colormap(jet);
        clim([-1 1]);
        title(sprintf('%.3f Hz', freqs(scale)), 'FontSize', 7);
        axis off;
    end
    drawnow;
    exportgraphics(fig1, sprintf('magnitude_subject%d_100x100.png', subj), 'Resolution', 100);
    close(fig1);
    pause(0.05);

    % --- Phase ---
    fig2 = figure('Position', [100 100 1800 600], 'Visible', 'off');
    sgtitle(sprintf('Subject %d - Phase FC 100x100', subj));
    for scale = 1:numScales
        subplot(3, 11, scale);
        M_plot = squeeze(pearson_phase(subj, scale, :, :));
        M_plot(M_plot < 0) = 0;
        imagesc(M_plot);
        colormap(jet);
        clim([-1 1]);
        title(sprintf('%.3f Hz', freqs(scale)), 'FontSize', 7);
        axis off;
    end
    drawnow;
    exportgraphics(fig2, sprintf('phase_subject%d_100x100.png', subj), 'Resolution', 100);
    close(fig2);
    pause(0.05);

    % --- Graphics reset every 25 subjects ---
    if mod(subj, 25) == 0
        close all;
        pause(1);
        fprintf('--- Graphics reset at subject %d ---\n', subj);
    end

    fprintf('PNG saved for subject %d / %d\n', subj, num_subjects);
end
    
    
        
    


