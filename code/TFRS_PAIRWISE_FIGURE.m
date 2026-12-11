% TFRS_PAIRWISE_FIGURE.m
% Redraws the pairwise objective trade-offs (paper Fig. 15) from the saved
% front pools, without a figure title. The scenario and epoch are stated in
% the caption instead. One legend sits above the three panels, so no legend
% covers a point. No simulation is run.
%
% resultsDir defaults to the results/ folder of this repository. The figures are
% written to <resultsDir>/paper_figures as PDF (vector) and PNG (600 dpi).

here = fileparts(mfilename('fullpath'));          % code/ folder of the repository
resultsDir = fullfile(here,'..','results');         % or a TFRS_Results_<timestamp> folder
outDir = fullfile(resultsDir,'paper_figures');
if ~exist(outDir,'dir'), mkdir(outDir); end

fields   = {'ServiceUtility','EnergyEfficiency_bitJ','TailLatency_ms'};
labels   = {'Service utility','Energy efficiency (bit/J)','P90 latency (ms)'};
maximize = [true true false];
pairs    = [1 2; 1 3; 2 3];
cDots = [0.30 0.60 0.85];      % blue dots: solutions of the 3-D front
cLine = [0.85 0.33 0.10];      % orange: 2-D non-dominated boundary

for N = [100 200 300]
    T = readtable(fullfile(resultsDir,sprintf('tfrs_front_pool_N%d.csv',N)));
    % Same scenario as in the simulator: the one whose front size is closest
    % to the median front size over all scenarios.
    mcs = unique(T.MonteCarlo);
    counts = arrayfun(@(m) sum(T.MonteCarlo==m), mcs);
    [~,ix] = min(abs(counts - median(counts)));
    S = T(T.MonteCarlo==mcs(ix),:);
    fprintf('N = %d: scenario %d, %d solutions\n', N, mcs(ix), height(S));

    fig = figure('Color','w','Units','centimeters','Position',[2 2 30 11]);
    axs = gobjects(1,3);
    for k = 1:3
        a = pairs(k,1); b = pairs(k,2);
        x = S.(fields{a}); y = S.(fields{b});
        idx = nondominated2(x, y, maximize(a), maximize(b));
        [xf,ord] = sort(x(idx)); yf = y(idx); yf = yf(ord);

        axs(k) = subplot(1,3,k); hold on; grid on; box on;
        % plot (not scatter), so the dot also shows in the exported legend
        h1 = plot(x, y, 'o', 'LineStyle', 'none', 'MarkerSize', 4, ...
                  'MarkerFaceColor', cDots, 'MarkerEdgeColor', cDots);
        h2 = plot(xf, yf, ':o', 'Color', cLine, 'LineWidth', 1.8, ...
                  'MarkerSize', 6, 'MarkerEdgeColor', cLine, 'MarkerFaceColor', 'w');
        xlabel(labels{a}); ylabel(labels{b});
        set(gca, 'FontSize', 11);
        pad_axes(gca, x, y);              % margin so no point sits on the frame
    end
    % One legend above the three panels, so no panel legend covers a point.
    % Fixed layout: room above for the legend and below for the axis labels.
    for k = 1:3
        axs(k).Position([2 4]) = [0.17 0.66];
    end
    lg = legend(axs(1), [h1 h2], {'3-D Pareto solutions','2-D non-dominated boundary'}, ...
                'Orientation', 'horizontal', 'FontSize', 11, 'Box', 'off');
    lg.Units = 'normalized';
    lg.Position(1) = 0.5 - lg.Position(3)/2;
    lg.Position(2) = 0.90;

    base = fullfile(outDir, sprintf('tfrs_pairwise_objective_tradeoffs_N%d', N));
    if exist('exportgraphics') > 0                % built in since R2020a
        exportgraphics(fig, [base '.pdf'], 'ContentType', 'vector');
        exportgraphics(fig, [base '.png'], 'Resolution', 600);
    else
        set(fig, 'PaperUnits', 'centimeters', 'PaperPosition', [0 0 30 11], 'PaperSize', [30 11]);
        print(fig, [base '.pdf'], '-dpdf');
        print(fig, [base '.png'], '-dpng', '-r600');
    end
    close(fig);
end

function idx = nondominated2(x, y, maxX, maxY)
% Indices of the points that no other point dominates in the (x, y) plane.
A = [x(:) y(:)];
if ~maxX, A(:,1) = -A(:,1); end
if ~maxY, A(:,2) = -A(:,2); end
n = size(A,1); keep = true(n,1);
for i = 1:n
    dom = all(A >= A(i,:), 2) & any(A > A(i,:), 2);
    dom(i) = false;
    if any(dom), keep(i) = false; end
end
idx = find(keep);
end

function pad_axes(ax, x, y)
% Axis limits with a 6% margin on every side.
rx = max(x) - min(x); if rx == 0, rx = abs(max(x)) + 1; end
ry = max(y) - min(y); if ry == 0, ry = abs(max(y)) + 1; end
xlim(ax, [min(x) - 0.06*rx, max(x) + 0.06*rx]);
ylim(ax, [min(y) - 0.06*ry, max(y) + 0.06*ry]);
end