clear, clc;
% clear: command to clear the workspace from variables
% clc: command to clear the command window
%% Wavelet function

TR = 3;         % sampling period (seconds)
fs = 1/TR;      % sampling frequency (Hz)
N = 192;        % number of time points
Fmin = 0.01;    % min freq (Hz)
Fmax = 0.08;    % max freq (Hz)

voices_per_octave = 10;     % voices per octave
wavelet_type = 'amor';      % analytical morlet
Fc = 0.849;     % approximate central freq for 'amor' wavelet
%%
% create a bank of filters
fb = cwtfilterbank('SignalLength', N, ...
    'SamplingFrequency', fs, ...
    'Wavelet', wavelet_type, ...
    'FrequencyLimits', [Fmin Fmax], ...
    'VoicesPerOctave', voices_per_octave);

[psi, t] = wavelets(fb); 
% psi: time-domain wavelets, complex-valued matrix (31 scales x 192 time points)
% t: sampling instants, vector
%%
% Compute the center frequencies for the wavelet filter bank
% MATLAB implementation
frequencies = centerFrequencies(fb);    % output: wavelet bandpass center frequencies
scales = (Fc * fs) ./ frequencies;      % computation of scales based on the formula
%%
j = 0:30
% manual implementation
frequencies_manual = Fmax .* 2.^(- j /voices_per_octave);
disp(frequencies.')
disp(frequencies_manual);
% manual implementation
scale_min = (Fc * fs) ./ Fmax;  
scales_manual = scales(1) .* 2.^(j / voices_per_octave);
disp(scales.');
disp(scales_manual);
%%
% visualization of some indexes
indexes = [1, 11, 21, 31];
colors = lines(4);
figure('Name', 'Wavelet fMRI (0.01 - 0.08 Hz)', 'Color', 'w', 'Position', [100, 100, 900, 800]);

for i = 1:length(indexes)
    idx = indexes(i);
    wave = psi(idx, :);
    
    subplot(4, 1, i);
    plot(t, real(wave), 'Color', colors(i,:), 'LineWidth', 2); hold on;
    plot(t, abs(wave), 'k--', 'LineWidth', 1);
    
    grid on;
    % x-axis +/- 150 seconds
    xlim([-150 150]); 
    
    titolo = sprintf('Index %d | Freq: %.3f Hz | Scale: %.1f', ...
        idx, frequencies(idx), scales(idx));
    title(titolo, 'FontSize', 11);
    
    ylabel('Ampiezza');
    if i == length(indexes)
        xlabel('Tempo (secondi)');
    else
        xticklabels({});
    end
end
%% 
%