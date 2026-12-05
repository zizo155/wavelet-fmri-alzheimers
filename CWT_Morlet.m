%% CWT computing of time series of a specific subject and ROI

clear,close,clc


load('dataset_prova.mat','data');


TR = 3;         % sampling period (seconds)

fs = 1/TR;      % sampling frequency (Hz)

Fmin = 0.01;    % min freq (Hz)

Fmax = 0.08;    % max freq (Hz)


voices_per_octave = 10;     % voices per octave

wavelet_type = 'amor';      % analytical morlet


subj_id = 1;

roi_id = 63;

x = squeeze(data(subj_id,:,roi_id));

%%
% application of cwt function to signal x
[wt,f] = cwt(x, wavelet_type, fs, ...
    "FrequencyLimits", [Fmin Fmax], ...
    "VoicesPerOctave", voices_per_octave); 

%%
% Plot of Mod and Phase
figure('Position',[100 100 700 700])

subplot(2,1,1),imagesc(abs(wt))

xlabel('Time points'), ylabel('Scales')

title('Mod CWT')

colorbar

axis xy


subplot(2,1,2),imagesc(angle(wt))

xlabel('Time points'), ylabel('Scales')

title('Phase CWT')

colorbar

axis xy

sgtitle(sprintf('Plot of CWT Subject: %d, ROI: %d',subj_id,roi_id))

%% CWT of Morlet computing of every time series

%% CWT Morlet transform of time series for every subject and ROI
clear, close,clc


% Load timeseries [2x192x100]
load('dataset_prova.mat','data');


% Time Replication and Fs
TR = 3;         % sampling period (seconds)

fs = 1/TR;      % sampling frequency (Hz)

Fmin = 0.01;    % min freq (Hz)

Fmax = 0.08;    % max freq (Hz)

voices_per_octave = 10;     % voices per octave

wavelet_type = 'amor';      % analytical morlet


[num_subjects, T, num_roi] = size(data);


%%
% creation of a filter bank
fb = cwtfilterbank( ...
    'SignalLength', T, ...
    'SamplingFrequency', fs, ...
    'Wavelet', wavelet_type, ...
    'VoicesPerOctave', voices_per_octave, ...
    'FrequencyLimits', [Fmin Fmax]);

%%
% Frequencies
freqs = centerFrequencies(fb);

numScales = numel(freqs);


mod_all = zeros(num_subjects, num_roi, numScales, T, 'single');

phase_all = zeros(num_subjects, num_roi, numScales, T, 'single');

%%
% Loop for the subjects
for subj = 1:num_subjects
    fprintf('Processing time series of subject %d / 392\n...\n',subj)

    
    % Loop for the ROI
    for roi = 1:num_roi


        % Select time points
        x = squeeze(data(subj,:,roi));


        % CWT Analytic Morlet
        [cfs,f] = wt(fb,x); % Wavelet frequencies at the different scales

        
        % Remove the micro-oscillations
        cfs(abs(cfs) < 10e-6) = 0;

        
        % Store the data
        mod_all(subj, roi, :, :) = single(abs(cfs));

        phase_all(subj, roi, :, :) = single(angle(cfs));

        clear x cfs 

    end

end

% Save the computed magnitude and phase data for all subjects and ROIs
save('cwt_results.mat', 'mod_all', 'phase_all', 'freqs', '-v7.3');

%% Plot of Module and Phase from file cwt_results

clear, close, clc


load cwt_results.mat


subj_id = 2;

roi_id = 72;


mod_plt = squeeze(mod_all(subj_id,roi_id,:,:));

phase_plt = squeeze(phase_all(subj_id, roi_id, :, :));


figure

subplot(2,1,1),imagesc(mod_plt)

xlabel('Time points'),ylabel('Scales'), colorbar

axis xy

title('Mod CWT')


subplot(2,1,2),imagesc(phase_plt)

xlabel('Time points'),ylabel('Scales'), colorbar

axis xy

title('Phase CWT')

sgtitle(sprintf('CWT of Subject: %d, ROI: %d',subj_id,roi_id))



