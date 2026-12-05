%% FIGURE — 7x7 group-average matrices across the 31 scales
%% --------------------------------------------------------------
%% One compact figure per (type, group) showing how the 7x7 network
%% pattern changes across all 31 scales, plus the 3-band boundaries.
%% Purpose: show WHY the 31 scales were collapsed into 3 bands
%% (neighbouring scales look alike; the change is gradual and
%%  follows the band structure).
%%
%% Also produces one summary figure per type comparing CN and AD
%% on the mean within-network and between-network connectivity
%% as a function of scale.
%%
%% Negatives are KEPT (colour range -1 to 1).
%%
%% INPUT : pearson_magnitude_7x7.mat, pearson_phase_7x7.mat
%%           (284 x 31 x 7 x 7, from ResultMatrix7x7.m)
%%         dataset_zohreh.csv
%% OUTPUT: Fig_7x7_scales_<type>_<group>.png     (4 figures)
%%         Fig_7x7_scaleprofile_<type>.png       (2 figures)
%% --------------------------------------------------------------
clear; close all; clc;

%% 1. LOAD
load('pearson_magnitude_7x7.mat', 'pearson_magnitude_7x7', 'net_names', 'freqs');
load('pearson_phase_7x7.mat',     'pearson_phase_7x7');

[num_subjects, numScales, n, ~] = size(pearson_magnitude_7x7);
fprintf('Loaded: %d subjects, %d scales, %dx%d\n', ...
    num_subjects, numScales, n, n);

Tbl  = readtable('dataset_zohreh.csv');
DX   = string(Tbl.DX);
isCN = (DX == "CN");
isAD = (DX == "MCI" | DX == "Dementia");
fprintf('CN: %d | AD: %d\n', sum(isCN), sum(isAD));

types     = {'magnitude','phase'};
type_data = {pearson_magnitude_7x7, pearson_phase_7x7};
groups    = {'CN','AD'};
gmask     = {isCN, isAD};

% band boundaries: which scales fall in each band
% HIGH 0.04<f<=0.08 | MEDIUM 0.02<f<=0.04 | LOW 0.01<=f<=0.02
band_of = zeros(1, numScales);
band_of(freqs >  0.04 & freqs <= 0.08) = 1;
band_of(freqs >  0.02 & freqs <= 0.04) = 2;
band_of(freqs >= 0.01 & freqs <= 0.02) = 3;
band_names = {'HIGH 0.04-0.08','MEDIUM 0.02-0.04','LOW 0.01-0.02'};
band_edge  = [find(diff(band_of) ~= 0)];   % last scale of each band

%% 2. FIGURE A — all 31 scales as a grid of small 7x7 matrices
for t = 1:2
    for g = 1:2
        fig = figure('Position',[30 30 1700 620],'Color','w','Visible','off');

        for s = 1:numScales
            M = squeeze(mean(type_data{t}(gmask{g}, s, :, :), 1));   % 7x7

            subplot(3, 11, s);
            imagesc(M); axis square; colormap(jet); clim([-1 1]);
            set(gca,'XTick',[],'YTick',[]);

            % colour the title by band so the grouping is visible
            switch band_of(s)
                case 1, c = [0.10 0.35 0.75];
                case 2, c = [0.10 0.55 0.30];
                otherwise, c = [0.80 0.45 0.05];
            end
            title(sprintf('s%d  %.3fHz', s, freqs(s)), ...
                'FontSize', 7, 'Color', c);
        end

        sgtitle(sprintf(['%s | %s group | 7x7 network matrices across all %d scales' ...
            '   (blue = high band, green = medium, orange = low)'], ...
            upper(types{t}), groups{g}, numScales), 'FontSize', 12);

        cb = colorbar('Position',[0.94 0.15 0.012 0.7]);
        cb.Label.String = 'connectivity';
        clim([-1 1]);

        fname = sprintf('Fig_7x7_scales_%s_%s.png', types{t}, groups{g});
        exportgraphics(fig, fname, 'Resolution', 150);
        close(fig);
        fprintf('Saved: %s\n', fname);
    end
end

%% 3. FIGURE B — scale profile: within- vs between-network, CN vs AD
diagMask = logical(eye(n));
offMask  = ~diagMask;

for t = 1:2
    within  = zeros(2, numScales);   % row 1 = CN, row 2 = AD
    between = zeros(2, numScales);

    for g = 1:2
        for s = 1:numScales
            M = squeeze(mean(type_data{t}(gmask{g}, s, :, :), 1));
            within(g,s)  = mean(M(diagMask));
            between(g,s) = mean(M(offMask));
        end
    end

    fig = figure('Position',[80 80 1000 430],'Color','w','Visible','off');

    subplot(1,2,1); hold on;
    plot(1:numScales, within(1,:), '-o', 'LineWidth',1.8, 'MarkerSize',4, ...
        'Color',[0.10 0.35 0.75], 'DisplayName','CN');
    plot(1:numScales, within(2,:), '-s', 'LineWidth',1.8, 'MarkerSize',4, ...
        'Color',[0.80 0.25 0.20], 'DisplayName','AD');
    for e = band_edge, xline(e+0.5,'k--','LineWidth',1); end
    hold off; grid on;
    xlabel('scale (1 = highest freq)'); ylabel('mean connectivity');
    title('Within-network (diagonal)', 'FontSize',10);
    legend('Location','best');

    subplot(1,2,2); hold on;
    plot(1:numScales, between(1,:), '-o', 'LineWidth',1.8, 'MarkerSize',4, ...
        'Color',[0.10 0.35 0.75], 'DisplayName','CN');
    plot(1:numScales, between(2,:), '-s', 'LineWidth',1.8, 'MarkerSize',4, ...
        'Color',[0.80 0.25 0.20], 'DisplayName','AD');
    for e = band_edge, xline(e+0.5,'k--','LineWidth',1); end
    hold off; grid on;
    xlabel('scale (1 = highest freq)'); ylabel('mean connectivity');
    title('Between-network (off-diagonal)', 'FontSize',10);
    legend('Location','best');

    sgtitle(sprintf(['%s | 7x7 connectivity across scales, CN vs AD' ...
        '   (dashed lines = the 3-band boundaries)'], upper(types{t})), ...
        'FontSize', 12);

    fname = sprintf('Fig_7x7_scaleprofile_%s.png', types{t});
    exportgraphics(fig, fname, 'Resolution', 150);
    close(fig);
    fprintf('Saved: %s\n', fname);
end

fprintf('\n========== FIGURES DONE ==========\n');