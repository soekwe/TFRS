% TFRS_PAPER_FIGURES.m
% =========================================================================
% Draws the figures of the revised paper from the CSV files written by
% TFRS_SIMULATION.m. No simulation is run here.
%
% Every curve shows the mean over the scenarios, and the error bars (or shaded
% bands) show the 95% confidence interval of the mean, mean +/- t*s/sqrt(n),
% with the t quantile for n-1 degrees of freedom.
%
% Inputs
%   resultsDir : folder with the result CSV files. By default, the results/ folder
%                of this repository, which holds every file used in the paper.
%   earlierDir : folder with the threshold and malicious-device sweeps. In this
%                repository these files are also in results/, so it defaults to
%                resultsDir. Set both to a TFRS_Results_<timestamp> folder to draw
%                the figures of your own run.
%
% Figures written to <resultsDir>/paper_figures (PNG at 600 dpi and PDF):
%   framework_offloading_vs_density   (Fig. 4)   URF, offload ratio, RB load, outage
%   framework_reliability_vs_density  (Fig. 5)   DSR, UAR, AC
%   retransmission_effects            (Fig. 6)   RB load and outage with retransmissions
%   framework_objectives_vs_density   (Fig. 7)   objectives and minimum relay lifetime
%   epoch_trajectories_N100 / _N300   (Figs. 8, 9)
%   trust_weight_vs_density           (Fig. 10)  TFRS against trust as a weight
%   component_epoch_trajectories      (Fig. 11)  per-epoch component analysis
%   trust_threshold_sensitivity       (Fig. 12)
%   behavioural_robustness            (Fig. 13)
%   ack_loss_robustness               (Fig. 14)  ACK losses not caused by the relay
% Fig. 15 is drawn by TFRS_PAIRWISE_FIGURE.m.
% =========================================================================

clearvars; close all; clc;

here = fileparts(mfilename('fullpath'));             % code/ folder of the repository
resultsDir = fullfile(here,'..','results');            % or a TFRS_Results_<timestamp> folder
earlierDir = '';                                       % empty: same folder as resultsDir


if isempty(resultsDir)                       % newest results folder in the current folder
    d = dir(fullfile(pwd,'TFRS_Results_*'));
    d = d([d.isdir]);
    if isempty(d), error('Set resultsDir to the folder of the revision run.'); end
    [~,k] = max([d.datenum]);
    resultsDir = fullfile(d(k).folder,d(k).name);
end
if isempty(earlierDir), earlierDir = resultsDir; end

S = figure_style();
S.outDir = fullfile(resultsDir,'paper_figures');
if ~exist(S.outDir,'dir'), mkdir(S.outDir); end
fprintf('Reading results from %s\n',resultsDir);

%% Main comparison (Figs. 4-7, 10)
fw = read_csv(resultsDir,'framework_raw_results.csv');
if ~isempty(fw)
    main3 = {'TFRS','CAO_SOCIAL','MILITANO_COALITION'};

    % Fig. 4: offloading and gNB relief
    fig = new_figure(S,[1100 800]);
    density_panel(S,fw,main3,'URF','Unreliable-relayed fraction',[2 2 1],true);
    density_panel(S,fw,main3,'OffloadRatio','Offload ratio',[2 2 2],true);
    density_panel(S,fw,main3,'UuLoad','gNB RB load',[2 2 3],true);
    density_panel(S,fw,main3,'OutageFraction','QoS outage fraction',[2 2 4],true);
    save_figure(S,fig,'framework_offloading_vs_density');

    % Fig. 5: reliability and admissible-association coverage
    fig = new_figure(S,[1300 420]);
    density_panel(S,fw,main3,'DSR','Delivery success ratio',[1 3 1],false);
    density_panel(S,fw,main3,'UAR','Unreliable-association ratio',[1 3 2],true);
    density_panel(S,fw,main3,'AC','Admissible-association coverage',[1 3 3],true);
    save_figure(S,fig,'framework_reliability_vs_density');

    % Fig. 7: the three objectives and the minimum relay lifetime
    fig = new_figure(S,[1100 800]);
    density_panel(S,fw,main3,'ServiceUtility','Aggregate service utility',[2 2 1],false);
    density_panel(S,fw,main3,'EnergyEfficiency_bitJ','Energy efficiency (bit/J)',[2 2 2],false);
    ax = density_panel(S,fw,main3,'SelectedRelayLifetime_h', ...
        'Minimum relay lifetime (h)',[2 2 3],false);
    yl = ylim(ax); ylim(ax,[min(yl(1),9) yl(2)]);
    plot(ax,xlim(ax),[10 10],'k--','LineWidth',1.2,'HandleVisibility','off');
    text(ax,min(xlim(ax))+5,10.25,'T^{req} = 10 h','FontSize',S.font-2);
    density_panel(S,fw,main3,'TailLatency_ms','90th-percentile latency (ms)',[2 2 4],true);
    save_figure(S,fig,'framework_objectives_vs_density');

    % Fig. 10: TFRS against trust used as a weight (same mechanism, no admission gate)
    if any(strcmp(fw.Method,'TFRS_TRUST_WEIGHT'))
        tw = {'TFRS','TFRS_TRUST_WEIGHT'};
        fig = new_figure(S,[1100 800]);
        density_panel(S,fw,tw,'UAR','Unreliable-association ratio',[2 2 1],true);
        density_panel(S,fw,tw,'DSR','Delivery success ratio',[2 2 2],false);
        density_panel(S,fw,tw,'OutageFraction','QoS outage fraction',[2 2 3],true);
        density_panel(S,fw,tw,'UuLoad','gNB RB load',[2 2 4],true);
        save_figure(S,fig,'trust_weight_vs_density');
    end

    % Fig. 6: RB load and outage when retransmissions and forwarding losses are counted
    if has_col(fw,'UuLoadRetx')
        fig = new_figure(S,[1100 560]);
        retx_panel(S,fw,main3,'UuLoad','UuLoadRetx','gNB RB load',[1 2 1], ...
            'with retransmissions');
        retx_panel(S,fw,main3,'OutageFraction','EffOutageFraction', ...
            'QoS outage fraction',[1 2 2],'with forwarding losses');
        save_figure(S,fig,'retransmission_effects');
    end
end

%% Epoch trajectories (Figs. 8 and 9)
ep = read_csv(resultsDir,'framework_epoch_trajectories.csv');
if ~isempty(ep)
    main3 = {'TFRS','CAO_SOCIAL','MILITANO_COALITION'};
    for N = [100 300]
        if ~any(ep.NetworkSize==N), continue; end
        keep = ep.NetworkSize==N;
        fig = new_figure(S,[1100 800]);
        epoch_panel(S,ep,keep,'Method',main3,'DSR','Delivery success ratio',[2 2 1]);
        epoch_panel(S,ep,keep,'Method',main3,'UAR','Unreliable-association ratio',[2 2 2]);
        epoch_panel(S,ep,keep,'Method',main3,'TailLatency_ms','90th-percentile latency (ms)',[2 2 3]);
        epoch_panel(S,ep,keep,'Method',main3,'NumRelayed','Relayed devices',[2 2 4]);
        shared_legend(S,fig);                                   % one legend above the panels
        save_figure(S,fig,sprintf('epoch_trajectories_N%d',N));
    end
end

%% Component analysis per epoch (Fig. 11)
ab = read_csv(resultsDir,'ablation_epoch_trajectories.csv');
if ~isempty(ab)
    vars = {'TFRS_FULL','TFRS_NO_FEEDBACK','TFRS_NO_POOLING'};
    keep = true(numel(ab.Epoch),1);
    fig = new_figure(S,[1100 800]);
    epoch_panel(S,ab,keep,'Variant',vars,'UAR','Unreliable-association ratio',[2 2 1]);
    epoch_panel(S,ab,keep,'Variant',vars,'DSR','Delivery success ratio',[2 2 2]);
    epoch_panel(S,ab,keep,'Variant',vars,'TrustAUC','Trust-estimation AUC',[2 2 3]);
    epoch_panel(S,ab,keep,'Variant',vars,'FalseExclusion', ...
        'False-exclusion rate',[2 2 4]);
    shared_legend(S,fig);                                       % one legend above the panels
    save_figure(S,fig,'component_epoch_trajectories');
end

%% Threshold sweep (Fig. 12)
th = read_csv(earlierDir,'threshold_raw_results.csv');
if ~isempty(th)
    fig = new_figure(S,[1200 480]);
    ax = subplot(1,2,1); hold(ax,'on');
    names = {'DSR','UAR','AC'};
    for k = 1:3
        [x,m,c] = group_ci(th.TrustThreshold,th.(names{k}));
        draw_series(ax,S,x,m,c,S.series(k),names{k});
    end
    finish_axes(ax,S,'Admission threshold \Gamma','Ratio',[0 1]);
    xlim(ax,[0.48 0.92]);
    ax = subplot(1,2,2); hold(ax,'on');
    names = {'ServiceUtility','EnergyEfficiency_bitJ','SelectedRelayLifetime_h'};
    labels = {'Service utility','Energy efficiency','Minimum relay lifetime'};
    for k = 1:3
        % Paired normalisation: every threshold uses the same scenarios, so each
        % scenario is divided by its own value at Gamma = 0.7 before averaging.
        v = th.(names{k});
        rel = nan(size(v));
        for mc = unique(th.MonteCarlo(:))'
            sel = th.MonteCarlo == mc;
            ref = v(sel & abs(th.TrustThreshold-0.7) < 1e-9);
            if numel(ref) == 1 && ref ~= 0, rel(sel) = v(sel)/ref; end
        end
        [x,m,c] = group_ci(th.TrustThreshold,rel);
        draw_series(ax,S,x,m,c,S.series(k),labels{k});
    end
    finish_axes(ax,S,'Admission threshold \Gamma','Value relative to \Gamma = 0.7',[]);
    xlim(ax,[0.48 0.92]);
    save_figure(S,fig,'trust_threshold_sensitivity');
end

%% Malicious-device sweep (Fig. 13)
rb = read_csv(earlierDir,'robustness_raw_results.csv');
if ~isempty(rb)
    main3 = {'TFRS','CAO_SOCIAL','MILITANO_COALITION'};
    fig = new_figure(S,[1200 480]);
    sweep_panel(S,rb,'UnreliableFraction',main3,'DSR', ...
        'Fraction of malicious devices','Delivery success ratio',[1 2 1],[]);
    sweep_panel(S,rb,'UnreliableFraction',main3,'UAR', ...
        'Fraction of malicious devices','Unreliable-association ratio',[1 2 2],[0 NaN]);
    save_figure(S,fig,'behavioural_robustness');
end

%% ACK losses not caused by the relay (Fig. 14)
al = read_csv(resultsDir,'ack_loss_raw_results.csv');
if ~isempty(al)
    main3 = {'TFRS','CAO_SOCIAL','MILITANO_COALITION'};
    xl = 'Mean ACK loss not caused by the relay';
    fig = new_figure(S,[1100 800]);
    sweep_panel(S,al,'AckExtraLoss',main3,'TrustAUC',xl,'Trust-estimation AUC',[2 2 1],[]);
    sweep_panel(S,al,'AckExtraLoss',main3,'FalseExclusion',xl, ...
        'False-exclusion rate',[2 2 2],[0 NaN]);
    sweep_panel(S,al,'AckExtraLoss',main3,'UAR',xl,'Unreliable-association ratio',[2 2 3],[0 NaN]);
    sweep_panel(S,al,'AckExtraLoss',main3,'DSR',xl,'Delivery success ratio',[2 2 4],[]);
    save_figure(S,fig,'ack_loss_robustness');
end

fprintf('Figures written to %s\n',S.outDir);


%% =========================================================================
%% Local functions
%% =========================================================================

function S = figure_style()
% One style for every figure, as in the submitted paper.
S.font = 13;
S.lw = 1.8;
S.ms = 7;
S.cap = 5;
S.dpi = 600;
S.methods = {'TFRS','CAO_SOCIAL','MILITANO_COALITION','TFRS_TRUST_WEIGHT', ...
    'TFRS_FULL','TFRS_NO_FEEDBACK','TFRS_NO_POOLING'};
S.labels = {'TFRS','Cao-Social','Militano-Coalition','TFRS (trust as weight)', ...
    'TFRS','Without ACK feedback','Without pooling'};
S.colors = {[0.85 0.33 0.10],[0 0 0],[0.00 0.45 0.74],[0.49 0.18 0.56], ...
    [0.85 0.33 0.10],[0.47 0.67 0.19],[0.49 0.18 0.56]};
S.markers = {'s','v','o','d','s','^','d'};
S.series = struct('color',{[0.00 0.45 0.74],[0.85 0.33 0.10],[0.93 0.69 0.13]}, ...
    'marker',{'o','s','^'});
end

function st = method_style(S,name)
k = find(strcmp(S.methods,name),1);
if isempty(k)
    st = struct('color',[0.4 0.4 0.4],'marker','o','label',strrep(name,'_','-'));
else
    st = struct('color',S.colors{k},'marker',S.markers{k},'label',S.labels{k});
end
end

function T = read_csv(folder,name)
f = fullfile(folder,name);
if exist(f,'file') ~= 2
    fprintf('  %s not found, figure skipped\n',name);
    T = [];
    return;
end
T = readtable(f,'TextType','char');
end

function yes = has_col(T,name)
if isstruct(T)
    yes = isfield(T,name);
else
    yes = any(strcmp(T.Properties.VariableNames,name));
end
end

function fig = new_figure(S,sz)
fig = figure('Color','w','Position',[60 60 sz(1) sz(2)]);
set(fig,'DefaultAxesFontSize',S.font);
end

function [x,m,c] = group_ci(g,v)
% Mean and 95% confidence half-width of v for every value of g.
x = unique(g(:));
m = nan(size(x)); c = zeros(size(x));
for k = 1:numel(x)
    y = v(g == x(k));
    y = y(isfinite(y));
    if isempty(y), continue; end
    m(k) = mean(y);
    if numel(y) > 1
        c(k) = t975(numel(y)-1)*std(y)/sqrt(numel(y));
    end
end
end

function t = t975(df)
% 97.5% quantile of Student's t distribution (base MATLAB, no toolbox).
xb = betaincinv(0.05,df/2,0.5);
t = sqrt(df*(1/xb - 1));
end

function draw_series(ax,S,x,m,c,st,label)
% Mean with 95% CI error bars.
h = errorbar(ax,x,m,c);
set(h,'LineStyle','-','Color',st.color,'LineWidth',S.lw,'Marker',st.marker, ...
    'MarkerSize',S.ms,'MarkerFaceColor','w','DisplayName',label);
try, set(h,'CapSize',S.cap); catch, end
end

function finish_axes(ax,S,xl,yl,ylims)
grid(ax,'on'); box(ax,'on');
xlabel(ax,xl); ylabel(ax,yl);
set(ax,'FontSize',S.font);
if ~isempty(ylims)
    cur = ylim(ax);
    if isnan(ylims(1)), ylims(1) = cur(1); end
    if isnan(ylims(2)), ylims(2) = cur(2); end
    ylim(ax,ylims);
end
legend(ax,'Location','best');
end

function ax = density_panel(S,T,methods,metric,ylab,pos,fromZero)
% Metric versus number of devices, one curve per method, 95% CI error bars.
% fromZero = true starts the y-axis at zero, so differences are not exaggerated.
ax = subplot(pos(1),pos(2),pos(3)); hold(ax,'on');
nM = numel(methods);
for k = 1:nM
    mask = strcmp(T.Method,methods{k});
    if ~any(mask), continue; end
    [x,m,c] = group_ci(T.NetworkSize(mask),T.(metric)(mask));
    dx = (k - (nM+1)/2)*3;                      % small offset so bars do not overlap
    st = method_style(S,methods{k});
    draw_series(ax,S,x+dx,m,c,st,st.label);
end
lim = [];
if fromZero, lim = [0 NaN]; end
finish_axes(ax,S,'Number of devices',ylab,lim);
xlim(ax,[min(T.NetworkSize)-15, max(T.NetworkSize)+15]);
end

function retx_panel(S,T,methods,metricA,metricB,ylab,pos,tag)
% Solid: metric as in the paper. Dashed: with retransmissions (RB load) or with
% forwarding losses (outage); tag names the dashed curves in the legend.
ax = subplot(pos(1),pos(2),pos(3)); hold(ax,'on');
nM = numel(methods);
for k = 1:nM
    mask = strcmp(T.Method,methods{k});
    if ~any(mask), continue; end
    st = method_style(S,methods{k});
    dx = (k - (nM+1)/2)*3;
    [x,m,c] = group_ci(T.NetworkSize(mask),T.(metricA)(mask));
    draw_series(ax,S,x+dx,m,c,st,st.label);
    [x,m,c] = group_ci(T.NetworkSize(mask),T.(metricB)(mask));
    h = errorbar(ax,x+dx,m,c);
    set(h,'LineStyle','--','Color',st.color,'LineWidth',S.lw,'Marker',st.marker, ...
        'MarkerSize',S.ms,'MarkerFaceColor',st.color, ...
        'DisplayName',[st.label ' (' tag ')']);
    try, set(h,'CapSize',S.cap); catch, end
end
finish_axes(ax,S,'Number of devices',ylab,[0 NaN]);
xlim(ax,[min(T.NetworkSize)-15, max(T.NetworkSize)+15]);
lg = legend(ax,'Location','southoutside','FontSize',S.font-3);   % below the axes
try, lg.NumColumns = 2; catch, end
end

function sweep_panel(S,T,xvar,methods,metric,xl,ylab,pos,ylims)
ax = subplot(pos(1),pos(2),pos(3)); hold(ax,'on');
nM = numel(methods);
xs = unique(T.(xvar));
step = 0.012*(max(xs)-min(xs));
for k = 1:nM
    mask = strcmp(T.Method,methods{k});
    if ~any(mask), continue; end
    xv = T.(xvar); yv = T.(metric);
    [x,m,c] = group_ci(xv(mask),yv(mask));
    dx = (k - (nM+1)/2)*step;
    st = method_style(S,methods{k});
    draw_series(ax,S,x+dx,m,c,st,st.label);
end
finish_axes(ax,S,xl,ylab,ylims);
pad = 0.05*(max(xs)-min(xs));
xlim(ax,[min(xs)-pad, max(xs)+pad]);
end

function epoch_panel(S,T,keep,groupVar,groups,metric,ylab,pos)
% Mean per epoch with a shaded 95% CI band; dashed line = behaviour change.
ax = subplot(pos(1),pos(2),pos(3)); hold(ax,'on');
G = T.(groupVar);
for k = 1:numel(groups)
    mask = keep & strcmp(G,groups{k});
    if ~any(mask), continue; end
    [x,m,c] = group_ci(T.Epoch(mask),T.(metric)(mask));
    st = method_style(S,groups{k});
    ok = isfinite(m);
    fill(ax,[x(ok);flipud(x(ok))],[m(ok)-c(ok);flipud(m(ok)+c(ok))],st.color, ...
        'FaceAlpha',0.15,'EdgeColor','none','HandleVisibility','off');
    plot(ax,x(ok),m(ok),'-','Color',st.color,'LineWidth',S.lw,'Marker',st.marker, ...
        'MarkerSize',S.ms,'MarkerFaceColor','w','DisplayName',st.label);
end
yl = ylim(ax);
plot(ax,[3 3],yl,'k--','LineWidth',1.2,'HandleVisibility','off');
ylim(ax,yl);
finish_axes(ax,S,'Decision epoch',ylab,[]);
ep = unique(T.Epoch(keep));
xlim(ax,[min(ep)-0.2, max(ep)+0.2]);           % axis ends at the last epoch
set(ax,'XTick',min(ep):max(ep));
end

function save_figure(S,fig,name)
f = fullfile(S.outDir,name);
if exist('exportgraphics','file')
    exportgraphics(fig,[f '.png'],'Resolution',S.dpi);
    exportgraphics(fig,[f '.pdf'],'ContentType','vector');
else
    print(fig,[f '.png'],'-dpng',sprintf('-r%d',S.dpi));
    print(fig,[f '.pdf'],'-dpdf');
end
fprintf('  %s\n',name);
end

function shared_legend(S,fig)
% Replace the per-panel legends with one horizontal legend above all panels.
axs = findobj(fig,'Type','axes');
for a = axs', legend(a,'off'); end
for a = axs', a.Position(4) = 0.94*a.Position(4); end   % room at the top
lg = legend(axs(end),'Orientation','horizontal','FontSize',S.font,'Box','off');
lg.Units = 'normalized';
lg.Position(1) = 0.5 - lg.Position(3)/2;               % centred
lg.Position(2) = 0.955;                                 % above the panels
end