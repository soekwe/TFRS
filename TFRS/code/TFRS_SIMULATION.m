% TFRS_SIMULATION.m
% =========================================================================
% Trust-Feasible Relay Selection (TFRS) for dense NR sidelink IoT networks
%
% Simulation code for:
%   S. O. Ekwe and J. B. Mwangama, "Trust-Feasible Relay Selection: Trust as an
%   Admission Condition for UE-to-Network Relaying in Dense NR Sidelink IoT
%   Networks," Telecom (MDPI), 2026.
%
% The script runs the closed-loop evaluation of the paper: a single NR cell with
% layer-2 UE-to-network relaying, in which TFRS and two adapted baselines
% (Cao-Social and Militano-Coalition) select relays and transmit powers in every
% epoch. At epoch 3, a quarter of the altruistic devices become compromised
% relays, and every scheme must adapt.
%
% Experiments (all outputs are written to the output folder):
%   [1]  Behavioural priors: ridge prior (TFRS) and Random-Forest prior.
%   [2]  Main comparison versus network density, with the epoch trajectories
%        around the behaviour change and the results by service class.
%   [3]  Admission-threshold sensitivity.
%   [4]  Robustness to the share of malicious devices.
%   [5]  Component analysis: one TFRS component removed at a time, with the
%        result of every epoch, and TFRS with trust used only as a weight.
%   [5b] ACK losses not caused by the relay (revision).
%   The main comparison [2] also runs TFRS with trust used only as a weight, and
%   every experiment reports the RB load with retransmissions and the outage with
%   the forwarding losses (revision). p.run_mode in init_params selects the
%   experiments: 'revision' (default) or 'full'. The paper figures are drawn by
%   TFRS_PAPER_FIGURES.m.
%   [6]  Ridge versus Random-Forest prior on synthetic pairs, on real
%        UNSW-IoTraffic data, and inside the closed loop.
%   [7]  Solver benchmark: MOEA/D versus NSGA-II and NSGA-III.
%   [8]  Paired statistics: Wilcoxon signed-rank test, Holm correction, and
%        rank-biserial effect size.
%   [9]  Scaling from 100 to 800 devices.
%   [10] Compact tables used in the paper (paper_*.csv).
%
% Requirements
%   MATLAB R2021b or later (the paper results were produced with R2023a).
%   Statistics and Machine Learning Toolbox (TreeBagger for the Random-Forest
%   prior and signrank for the paired tests).
%
% Real-data test (experiment [6])
%   The UNSW-IoTraffic flow files are not redistributed. Download them and set
%   p.unsw_dataset_root in init_params, or place a prepared pair-window file at
%   p.unsw_pair_csv. Without the data, the real-data test is skipped.
%
% Run modes (init_params)
%   p.quick_debug = true  : short test run with small Monte Carlo budgets
%   p.quick_debug = false : settings used for the paper (several hours)
%
% Notation in the code versus the paper
%   honest device             = altruistic device
%   latent reliability, lat   = forwarding probability l_{j,i}
%   qEst                      = trust score q_hat_{j,i}
%   beta_kappa, beta_gamma    = prior strength kappa, ACK discount omega
%   pool_lambda               = pooling cap zeta_max
%   feasibility_tolerance     = violation budget tau
%   drift                     = behaviour change (altruistic to compromised)
%   ablation                  = component analysis
% =========================================================================

clearvars; close all; clc;

params = init_params();
rng(params.random_seed,'twister');

% Experiments to run (see p.run_mode in init_params)
fullRun = strcmpi(params.run_mode,'full');
run_rf_prior   = fullRun;      % [1] Random-Forest prior and its comparison
run_threshold  = fullRun;      % [3]
run_robustness = fullRun;      % [4]
run_priorcmp   = fullRun;      % [6]
run_solver     = fullRun;      % [7]
run_scaling    = fullRun;      % [9]
if ~fullRun
    params.run_prior_comparison = false;
end

params.out_dir = create_output_dir('TFRS_Results');
fprintf('\n============================================================\n');
fprintf(' TFRS: trust-feasible closed-loop relay selection\n');
fprintf(' Run mode: %s\n', params.run_mode);
fprintf(' Solver: %s\n', params.main_solver);
fprintf(' Methods: %s (extra: %s)\n', strjoin(params.methods,', '), ...
    strjoin(params.extra_methods,', '));
fprintf(' Output folder: %s\n', params.out_dir);
fprintf('============================================================\n\n');
export_qos_requirement_table(params);
export_parameter_table(params);

%% 1. Behavioural priors: ridge regression (TFRS) and Random Forest (comparison)
fprintf('[1] Training behavioural prior models...\n');
ridge_prior = train_ridge_prior(params);
fprintf('    Ridge prior: R^2 = %.3f on held-out synthetic pairs\n', ridge_prior.R2);
rf_model = struct('ridge_w',ridge_prior.w,'ridge_b',ridge_prior.b,'rf_prior',[]);

prior_cmp_synthetic = table();
if run_rf_prior && (strcmpi(params.prior_model,'rf') || params.run_prior_comparison)
    if has_treebagger()
        [rf_model.rf_prior, prior_cmp_synthetic] = train_and_compare_priors(params, ridge_prior);
        writetable(prior_cmp_synthetic, fullfile(params.out_dir,'prior_comparison_synthetic.csv'));
        disp(prior_cmp_synthetic);
    elseif strcmpi(params.prior_model,'rf')
        error('p.prior_model = ''rf'' needs the Statistics and Machine Learning Toolbox (TreeBagger).');
    else
        warning('TreeBagger not available: prior-model comparison skipped.');
        params.run_prior_comparison = false;
    end
end
fprintf('    Prior model used by TFRS and the baselines: %s\n', params.prior_model);

%% 2. Main comparison versus network density (closed loop)
fprintf('[2] Running the closed-loop comparison...\n');
[framework_raw, pareto_by_N, qos_raw, relay_raw, framework_complexity_raw, epoch_raw] = ...
    run_framework_comparison(params, rf_model);

framework_summary = summarize_results(framework_raw, ...
    {'NetworkSize','Method'}, framework_metric_names());
qos_summary = summarize_results(qos_raw, ...
    {'NetworkSize','Method','DeviceType'}, service_qos_metric_names());
relay_summary = summarize_results(relay_raw, ...
    {'NetworkSize','Method'}, relay_resource_metric_names());
framework_complexity_summary = summarize_results(framework_complexity_raw, ...
    {'NetworkSize','Method'}, framework_complexity_metric_names());
epoch_summary = summarize_results(epoch_raw, ...
    {'NetworkSize','Method','Epoch'}, epoch_metric_names());

writetable(framework_raw, fullfile(params.out_dir,'framework_raw_results.csv'));
writetable(framework_summary, fullfile(params.out_dir,'framework_summary_results.csv'));
writetable(epoch_raw, fullfile(params.out_dir,'framework_epoch_trajectories.csv'));
writetable(epoch_summary, fullfile(params.out_dir,'framework_epoch_summary.csv'));
writetable(qos_raw, fullfile(params.out_dir,'qos_by_service_raw.csv'));
writetable(qos_summary, fullfile(params.out_dir,'qos_by_service_summary.csv'));
writetable(relay_raw, fullfile(params.out_dir,'relay_resource_raw.csv'));
writetable(relay_summary, fullfile(params.out_dir,'relay_resource_summary.csv'));
writetable(framework_complexity_raw, fullfile(params.out_dir,'framework_complexity_raw.csv'));
writetable(framework_complexity_summary, fullfile(params.out_dir,'framework_complexity_summary.csv'));

% Final TFRS solutions of every network size (three objectives)
for kk = 1:numel(pareto_by_N)
    N = pareto_by_N(kk).NetworkSize;

    if ~isempty(pareto_by_N(kk).SolutionPool)
        writetable(pareto_by_N(kk).SolutionPool, ...
            fullfile(params.out_dir,sprintf('tfrs_solution_pool_N%d.csv',N)));
        writetable(pareto_by_N(kk).SolutionEnvelope, ...
            fullfile(params.out_dir,sprintf('tfrs_solution_envelope_N%d.csv',N)));
    end

    if ~isempty(pareto_by_N(kk).FrontPool)
        writetable(pareto_by_N(kk).FrontPool, ...
            fullfile(params.out_dir,sprintf('tfrs_front_pool_N%d.csv',N)));
        writetable(pareto_by_N(kk).FrontEnvelope, ...
            fullfile(params.out_dir,sprintf('tfrs_front_envelope_N%d.csv',N)));
        if params.plot_pairwise_tradeoffs && fullRun
            plot_representative_run_pairwise_fronts(pareto_by_N(kk).FrontPool,params,N);
        end
    end
end

%% 3. Admission-threshold sensitivity (closed loop, TFRS)
threshold_summary = table();
if run_threshold
    fprintf('[3] Running the admission-threshold sensitivity...\n');
    threshold_raw = run_threshold_sensitivity(params, rf_model);
    threshold_summary = summarize_results(threshold_raw, {'TrustThreshold'}, sweep_metric_names());
    writetable(threshold_raw, fullfile(params.out_dir,'threshold_raw_results.csv'));
    writetable(threshold_summary, fullfile(params.out_dir,'threshold_summary_results.csv'));
end

%% 4. Robustness to malicious devices (closed loop, all methods)
robust_summary = table();
if run_robustness
    fprintf('[4] Running the malicious-device sweep...\n');
    robust_raw = run_robustness_experiment(params, rf_model);
    robust_summary = summarize_results(robust_raw, {'UnreliableFraction','Method'}, ...
        sweep_metric_names());
    writetable(robust_raw, fullfile(params.out_dir,'robustness_raw_results.csv'));
    writetable(robust_summary, fullfile(params.out_dir,'robustness_summary_results.csv'));
end

%% 5. Component analysis (closed loop), with per-epoch results
fprintf('[5] Running the component analysis...\n');
[ablation_raw, ablation_epoch_raw] = run_ablation_experiment(params, rf_model);
ablation_summary = summarize_results(ablation_raw, {'Variant'}, sweep_metric_names());
ablation_epoch_summary = summarize_results(ablation_epoch_raw, {'Variant','Epoch'}, ...
    ablation_epoch_raw.Properties.VariableNames(4:end));
writetable(ablation_raw, fullfile(params.out_dir,'ablation_raw_results.csv'));
writetable(ablation_summary, fullfile(params.out_dir,'ablation_summary_results.csv'));
writetable(ablation_epoch_raw, fullfile(params.out_dir,'ablation_epoch_trajectories.csv'));
writetable(ablation_epoch_summary, fullfile(params.out_dir,'ablation_epoch_summary.csv'));

%% 5b. ACK losses not caused by the relay (revision)
fprintf('[5b] Running the ACK-loss sweep...\n');
ackloss_raw = run_ack_loss_experiment(params, rf_model);
ackloss_summary = summarize_results(ackloss_raw, {'AckExtraLoss','Method'}, ...
    sweep_metric_names());
writetable(ackloss_raw, fullfile(params.out_dir,'ack_loss_raw_results.csv'));
writetable(ackloss_summary, fullfile(params.out_dir,'ack_loss_summary_results.csv'));

%% 6. Ridge versus Random-Forest prior (real data and closed loop)
if run_priorcmp && params.run_prior_comparison
    fprintf('[6] Comparing the ridge and Random-Forest priors...\n');
    prior_cmp_real = run_real_prior_comparison(params);
    if ~isempty(prior_cmp_real)
        writetable(prior_cmp_real, fullfile(params.out_dir,'prior_comparison_real.csv'));
        disp(prior_cmp_real);
    end
    prior_loop_raw = run_prior_closed_loop_comparison(params, rf_model);
    prior_loop_summary = summarize_results(prior_loop_raw, {'Prior'}, sweep_metric_names());
    writetable(prior_loop_raw, fullfile(params.out_dir,'prior_comparison_closed_loop_raw.csv'));
    writetable(prior_loop_summary, fullfile(params.out_dir,'prior_comparison_closed_loop_summary.csv'));
end

%% 7. Solver benchmark on the epoch-0 TFRS problem
solver_summary = table();
if run_solver
    fprintf('[7] Running the solver benchmark...\n');
    solver_raw = run_solver_benchmark(params, rf_model);
    solver_summary = summarize_results(solver_raw, {'Solver'}, ...
        {'Hypervolume','Runtime_s','FeasibleFraction','ParetoSize', ...
         'UniqueParetoSize','BestConstraintViolation'});
    writetable(solver_raw, fullfile(params.out_dir,'solver_raw_results.csv'));
    writetable(solver_summary, fullfile(params.out_dir,'solver_summary_results.csv'));
end

%% 8. Paired statistical analysis
fprintf('[8] Running the paired statistical analysis...\n');
stats_table = run_paired_statistics(framework_raw, params);
writetable(stats_table, fullfile(params.out_dir,'paired_statistical_tests_allN.csv'));
variant_stats = run_variant_statistics(framework_raw, params);
if ~isempty(variant_stats)
    writetable(variant_stats, fullfile(params.out_dir,'paired_tests_trust_weight_allN.csv'));
end

%% 9. Scaling with the number of devices (epoch-0 TFRS problem)
scalability_summary = table();
if run_scaling
    fprintf('[9] Running the scaling test...\n');
    scalability_raw = run_scalability_experiment(params, rf_model);
    scalability_summary = summarize_results(scalability_raw, {'NetworkSize'}, ...
        {'PhysicalEdges','AdmissibleEdges','PruningFraction','AC', ...
         'NumCommunities','MeanCommunitySize','DecisionDimension', ...
         'BuildTime_s','OptimiseTime_s','FeasibleFraction','ParetoSize'});
    writetable(scalability_raw, fullfile(params.out_dir,'scalability_raw_results.csv'));
    writetable(scalability_summary, fullfile(params.out_dir,'scalability_summary_results.csv'));
end

%% 10. Compact paper tables
fprintf('[10] Exporting compact paper tables...\n');
export_paper_tables(framework_summary,threshold_summary,solver_summary, ...
    ablation_summary,stats_table,scalability_summary,qos_summary,relay_summary,params);
if ~isempty(robust_summary)
    writetable(robust_summary,fullfile(params.out_dir,'paper_robustness_summary.csv'));
end

fprintf('\n============================================================\n');
fprintf(' Simulation complete.\n');
fprintf(' Results written to:\n %s\n', params.out_dir);
fprintf(' Draw the paper figures with TFRS_PAPER_FIGURES.m.\n');
fprintf('============================================================\n');

%% =========================================================================
%                               FUNCTIONS
% =========================================================================

function p = init_params()

p = struct();

% -------------------------------------------------------------------------
% Reproducibility and run mode
% -------------------------------------------------------------------------
p.random_seed = 17;
p.quick_debug = false;          % false reproduces the paper; true runs a short test

% Output
p.save_png = true;
p.save_pdf = true;
p.figure_font_size = 11;

% -------------------------------------------------------------------------
% Physical and network configuration
% -------------------------------------------------------------------------
p.f_c = 5.9e9;
p.cell_size_m = 300;           % one cell for every N, so the N sweep is a density sweep
p.cell_by_N = [];              % optional per-N cell sizes (not used)
p.BW_total_Hz = 100e6;
p.BW_SL_Hz = 20e6;             % sidelink pool (0 < BW_SL_Hz < BW_total_Hz)
p.RBs = 150;                   % RBs over BW_total_Hz
p.noise_figure_dB = 7;
p.pathloss_exponent = 2.2;     % PC5 log-distance exponent
p.shadow_sigma_dB = 3.0;       % PC5 shadowing [dB]
p.h_BS_m = 10;                 % UMi gNB height (TR 38.901)
p.h_UT_m = 1.5;                % device height
p.sf_umi_los_dB = 4;           % UMi-SC LOS shadow fading (TR 38.901 Table 7.4.1-1)
p.sf_umi_nlos_dB = 7.82;       % UMi-SC NLOS shadow fading
p.P_gNB_W = 2.0;
p.SINR_min_dB = -3;
p.PC5_range_m = 30;
p.max_community_size = 5;
p.sl_reuse_tile_m = 2*p.PC5_range_m;   % sidelink spatial-reuse tile [m]

% Outdoor-to-indoor loss, TR 38.901 Table 7.4.3-2, low-loss model:
% PL_tw = 5 - 10log10(0.3*10^(-L_glass/10) + 0.7*10^(-L_concrete/10)) at f_c
% (13.4 dB at 5.9 GHz); PL_in = 0.5*d_2D-in, d_2D-in = min of two U(0,25) m; sigma = 4.4 dB.
p.indoor_fraction = 0.40;
p.o2i_in_dB_per_m = 0.5;
p.o2i_d2din_max_m = 25;
p.o2i_sigma_dB = 4.4;

% Relay capability
p.min_relay_energy_norm = 0.40;
p.min_processing_norm = 0.25;
p.relay_max_uu_pl_dB = 110;    % a relay needs a Uu path loss <= this [dB]

% -------------------------------------------------------------------------
% Behavioural prior
%   'ridge' : ridge regression of the forwarding probability on PFR, SR, IF, RR
%   'rf'    : Random-Forest classifier, prior = P(reliable | features)
% Both are trained on the same synthetic pairs.
% -------------------------------------------------------------------------
p.prior_model = 'ridge';
p.run_prior_comparison = true;  % ridge versus RF: synthetic, real UNSW data, closed loop
p.prior_train_samples = 8000;   % synthetic pairs (a share prior_test_fraction is held out)
p.prior_test_fraction = 0.25;
p.rf_prior_trees = 200;
p.rf_prior_min_leaf = 5;
p.rf_prior_mtry = 2;            % predictors sampled per split

% Real UNSW-IoTraffic data for the prior comparison. The pair-window dataset is
% taken from p.unsw_pair_csv if it exists, otherwise from an earlier validation
% output in the working folder, otherwise built from the raw *_flows.csv files in
% p.unsw_dataset_root and cached to p.unsw_pair_csv.
p.unsw_pair_csv = fullfile(pwd,'real_rf_pair_window_dataset.csv');
p.unsw_dataset_root = fullfile(pwd,'flows');   % edit if the flows folder is elsewhere
p.unsw_search_previous_outputs = true;
p.unsw_window_hours = 24;
p.unsw_min_current_flows = 3;
p.unsw_min_future_flows = 3;
p.unsw_future_success_threshold = 0.75;
p.unsw_if_scale_quantile = 0.95;
p.unsw_use_protocol_response_files = true;
p.unsw_endpoint_id_mode = 'auto';             % 'auto', 'mac' or 'ip'
p.unsw_max_rows_per_file = Inf;               % e.g. 1e5 for a quick test
p.real_prior_train_fraction = 0.70;           % chronological train/test split

% Statistical inference
p.stats_bootstrap_samples = 2000;

% Behavioural population
p.default_malicious_fraction = 0.15;
p.default_selfish_fraction = 0.10;
p.unreliable_sweep = [0 0.10 0.20 0.30 0.40];   % malicious shares of the robustness sweep
p.robust_selfish_fraction = 0.10;

% Test packets per device and epoch, used only after optimisation
p.packets_per_device = 100;

% Interference and latency
p.iot_uu_max_dB = 6;                   % Uu interference over thermal at full load
p.iot_sl_max_dB = 6;                   % sidelink interference over thermal at full load
p.se_max = 7.4;                        % max spectral efficiency [bit/s/Hz] (256-QAM)
p.rb_cap_factor = 4;                   % max RB request of one flow / equal share
p.relay_processing_W_per_user = 0.020;
p.base_processing_delay_ms = 0.20;
p.base_scheduling_delay_ms = 0.30;
p.relay_processing_load_factor = 0.35;

% -------------------------------------------------------------------------
% Compared methods and figures
% -------------------------------------------------------------------------
p.methods = {'TFRS','CAO_SOCIAL','MILITANO_COALITION'};
% Extra method of the revision: TFRS with trust used only as a weight (no admission
% gate). It runs after the three methods above, with its own random seeds, so the
% results of TFRS and the baselines are identical with or without it. It is not one
% of the baselines of the paired tests; run_variant_statistics compares it with TFRS.
p.extra_methods = {'TFRS_TRUST_WEIGHT'};
p.hv_box_methods = p.methods;     % hypervolume box from the three original methods only
allMethods = [p.methods, p.extra_methods];
p.method_labels = containers.Map(allMethods, ...
    {'TFRS','Cao-Social','Militano-Coalition','TFRS (trust as weight)'});
p.method_colors = containers.Map(allMethods, ...
    {[0.85 0.33 0.10],[0.00 0.00 0.00],[0.00 0.45 0.74],[0.49 0.18 0.56]});
p.plot_pairwise_tradeoffs = true;     % pairwise objective trade-offs of the final fronts
p.tfrs_line_width = 2.2;              % TFRS drawn slightly thicker than the baselines

% Component analysis: each variant removes one component of TFRS
p.ablation_variants = {'TFRS_FULL','TFRS_NO_FEEDBACK','TFRS_NO_POOLING', ...
    'TFRS_NO_EXPLORE','TFRS_NO_COOP','TFRS_NO_SELECTIVE','TFRS_NO_TRUST', ...
    'TFRS_TRUST_WEIGHT'};          % last variant added in the revision

% ACK losses not caused by the relay (revision, Reviewer 1, comment 2).
% p.ack_extra_loss is the mean probability that a monitored packet is lost although
% the relay forwarded it (residual radio loss, late ACK, congestion). Half of it is
% spread evenly over all relayed pairs, and half grows with the number of devices
% that the relay serves. 0 = the model of the original submission.
p.ack_extra_loss = 0;
p.ack_loss_values = [0 0.05 0.10 0.20];   % values of the ACK-loss sweep
p.ack_loss_max = 0.5;                     % cap on the loss probability of one pair

% Which experiments to run.
%   'revision' : only what the revision needs (main comparison with the new metrics
%                and the trust-weighted variant, component analysis with per-epoch
%                results, ACK-loss sweep, paired statistics). The threshold and
%                malicious-device sweeps, prior comparison, solver benchmark and
%                scaling test are unchanged, so their earlier results stay valid.
%   'full'     : every experiment of the paper plus the revision experiments.
p.run_mode = 'revision';

% Solvers
p.solvers = {'NSGAII','NSGAIII','MOEAD'};
p.main_solver = 'MOEAD';          % solver inside the closed loop

% Device mix
p.device_types = {'sensor','actuator','computeNode', ...
    'environmentalMonitor','wearable','AR_VR_device','autonomous_vehicle'};
p.type_prob = [0.25 0.15 0.15 0.20 0.15 0.05 0.05];

% QoS latency requirements [ms]
p.latency_req.sensor = 100;
p.latency_req.actuator = 10;
p.latency_req.computeNode = 30;
p.latency_req.environmentalMonitor = 500;
p.latency_req.wearable = 50;
p.latency_req.AR_VR_device = 20;
p.latency_req.autonomous_vehicle = 10;

% Evolutionary search
p.feasibility_tolerance = 0.15;   % violation budget tau on the mean capped QoS shortfall
p.hv_reference_margin = 0.05;
p.crossover_rate = 0.90;
p.sbx_eta = 20;                   % SBX distribution index (NSGA)
p.pm_eta = 20;                    % polynomial-mutation distribution index (NSGA)
p.mutation_rate = 0.08;           % MOEA/D
p.mutation_sigma = 0.10;          % MOEA/D
p.moead_neighbours = 12;
p.initial_power_min = 0.65;
p.initial_max_power_fraction = 0.20;

% -------------------------------------------------------------------------
% Trust model, feedback, exploration, and relay-or-direct rule
% -------------------------------------------------------------------------
p.ridge_alpha = 1.0;          % ridge penalty lambda
p.beta_kappa = 4;             % prior strength kappa (pseudo-observations)
p.beta_gamma = 0.8;           % ACK discount omega per epoch
p.ack_packets = 20;           % ACK-monitored packets M per relayed device and epoch
p.pool_lambda = 0.5;          % pooling cap zeta_max
p.feature_noise_scale = 3;    % observation noise of the behavioural features
p.q_safe = 0.5;               % exploration floor on the trust score
p.explore_min_latency_ms = 50;% only devices with D_req >= this may explore
p.explore_suspend_on_failure = true;  % no exploration through a relay whose last-epoch
                                      % ACK success rate fell below the admission threshold
p.baselines_use_selective_rule = false; % baselines relay every community member via its head
p.tfrs_threshold = 0.70;      % admission threshold Gamma
p.tfrs_threshold_values = 0.50:0.10:0.90;
p.trust_threshold = 0.50;     % mutual-trust threshold of Militano-Coalition
p.selective_gain = 1.10;      % self-interested gain without the do-no-harm test
p.selective_gain_tfrs = 1.05; % TFRS self-interested gain (1 + epsilon)
p.tolerant_latency_ms = 50;   % D_req >= this -> delay-tolerant class
p.coop_rule = false;          % do-no-harm test (set per method)
p.latency_quantile = 0.90;    % latency objective = 90th-percentile latency
p.min_pe = 0.2;               % floor of the delivery probability used in rate and delay
p.Lreq_h = 10;                % required relay lifetime T_req [h]
p.adaptive = false;           % relay-or-direct rule (set per method in the loop)
p.obj_use_q = true;           % objectives use q*R and D/q when an estimate is present
p.gain_vec = [];              % per-device relay-or-direct gain (set in the loop)
p.n_epochs = 8;
p.drift_epoch = 3;            % 0-based epoch of the behaviour change t_c
p.drift_fraction = 0.25;      % share of altruistic devices that become compromised
p.drift_mu = 0.35;            % mean forwarding probability of a compromised device
p.feature_window = 4;         % epochs until the features fully reflect the change

% -------------------------------------------------------------------------
% Monte Carlo and optimisation budgets
% -------------------------------------------------------------------------
if p.quick_debug
    p.network_sizes = [100 200];
    p.fb_MC = 2;   p.fb_pop = 20; p.fb_gen = 8;
    p.hv_samples = 5000;
    p.sweep_network_size = 150; p.sweep_MC = 2;
    p.ack_loss_values = [0 0.20];
    p.ablation_network_size = 150; p.ablation_MC = 2;
    p.solver_network_size = 150; p.solver_MC = 2; p.solver_pop = 20; p.solver_gen = 10;
    p.scalability_sizes = [100 200 400 800]; p.scalability_MC = 2;
else
    p.network_sizes = [100 150 200 250 300];
    p.fb_MC = 20;  p.fb_pop = 60; p.fb_gen = 60;
    p.hv_samples = 40000;
    p.sweep_network_size = 150; p.sweep_MC = 15;
    p.ablation_network_size = 150; p.ablation_MC = 20;
    p.solver_network_size = 150; p.solver_MC = 20; p.solver_pop = 60; p.solver_gen = 120;
    p.scalability_sizes = [100 200 400 800]; p.scalability_MC = 10;
end
p.scalability_pop = p.fb_pop;
p.scalability_gen = p.fb_gen;

if p.BW_SL_Hz <= 0 || p.BW_SL_Hz >= p.BW_total_Hz
    error('p.BW_SL_Hz must lie strictly between 0 and p.BW_total_Hz.');
end

end


function export_parameter_table(p)
% Key simulation parameters, for the paper's parameter table.
names = {'Carrier frequency [GHz]','Cell size [m]','Total bandwidth [MHz]', ...
    'Sidelink pool [MHz]','RB width [kHz]','Sidelink reuse tile [m]', ...
    'Indoor fraction','O2I wall loss at f_c [dB]','Relay max Uu path loss [dB]', ...
    'PC5 range [m]','Max community size', ...
    'Admission threshold','Beta prior strength kappa','ACK discount gamma', ...
    'Pooling share lambda','Exploration floor q_safe','Exploring classes D_req >= [ms]', ...
    'TFRS self-interested gain','Delay-tolerant class D_req >= [ms]','Baseline gain','Required relay lifetime [h]', ...
    'Epochs','Behaviour-change epoch','Feature lag [epochs]','Population','Generations','Scenarios per N', ...
    'Uu IoT at full load [dB]','Sidelink IoT at full load [dB]','Max spectral efficiency [bit/s/Hz]', ...
    'Feature noise scale','Coverage tolerance (max mean capped deficit)','Latency objective quantile', ...
    'gNB height [m]','Device height [m]'};
vals = [p.f_c/1e9, p.cell_size_m, p.BW_total_Hz/1e6, p.BW_SL_Hz/1e6, ...
    1e-3*p.BW_total_Hz/p.RBs, p.sl_reuse_tile_m, p.indoor_fraction, ...
    o2i_wall_loss_dB(p.f_c/1e9), p.relay_max_uu_pl_dB, p.PC5_range_m, p.max_community_size, ...
    p.tfrs_threshold, p.beta_kappa, p.beta_gamma, p.pool_lambda, p.q_safe, ...
    p.explore_min_latency_ms, p.selective_gain_tfrs, p.tolerant_latency_ms, ...
    p.selective_gain, p.Lreq_h, p.n_epochs, p.drift_epoch, p.feature_window, ...
    p.fb_pop, p.fb_gen, p.fb_MC, p.iot_uu_max_dB, p.iot_sl_max_dB, p.se_max, ...
    p.feature_noise_scale, p.feasibility_tolerance, p.latency_quantile, p.h_BS_m, p.h_UT_m];
T = table(names(:),vals(:),'VariableNames',{'Parameter','Value'});
writetable(T,fullfile(p.out_dir,'simulation_parameters.csv'));
end

function L = o2i_wall_loss_dB(fGHz)
% 3GPP TR 38.901 Table 7.4.3-2, low-loss model, external-wall loss PL_tw [dB].
Lglass = 2 + 0.2*fGHz;
Lconcrete = 5 + 4*fGHz;
L = 5 - 10*log10(0.3*10^(-Lglass/10) + 0.7*10^(-Lconcrete/10));
end


function export_qos_requirement_table(p)
rows={};
for k=1:numel(p.device_types)
    t=p.device_types{k};
    a=type_attributes(t,p);
    rows(k,:)={t,p.type_prob(k),a.packet_bits,a.min_rate_bps,a.latency_ms, ...
        a.capacity_Wh,a.Pmax_W,a.Pbase_W}; %#ok<AGROW>
end
T=cell2table(rows,'VariableNames',{ ...
    'DeviceType','PopulationProbability','PacketBits','MinimumRate_bps', ...
    'LatencyRequirement_ms','BatteryCapacity_Wh','MaxTransmitPower_W', ...
    'BasePower_W'});
writetable(T,fullfile(p.out_dir,'qos_service_requirements.csv'));
end


%% =========================================================================
%% BEHAVIOURAL FEATURE GENERATOR AND RANDOM-FOREST HELPERS
%% =========================================================================

function [feat,label,latent] = sample_behaviour_features(behaviour,noiseScale)
% noiseScale (default 1) scales the observation noise of the four features.
if nargin < 2, noiseScale = 1; end

switch char(behaviour)
    case 'honest'
        mu = 0.92;
    case 'selfish'
        mu = 0.66;
    case 'malicious'
        mu = 0.30;
    case 'low_battery_unreliable'
        mu = 0.58;
    otherwise
        mu = 0.70;
end

latent = clamp01(mu + 0.10*randn);
label = double(latent >= 0.75);

pfr = clamp01(latent + noiseScale*0.08*randn);
rsr = clamp01(0.96*latent + noiseScale*0.09*randn);
interaction = clamp01(0.48 + noiseScale*0.16*randn + 0.10*(latent-0.5));
response = clamp01(0.93*latent + noiseScale*0.10*randn);

feat = [pfr rsr interaction response];

end

function prob = rf_positive_probability(model,X)

[~,score] = predict(model,X);
names = string(model.ClassNames);
pos = find(strcmpi(names,'reliable'),1);

if isempty(pos)
    error('Reliable class not found in Random Forest class names.');
end

prob = score(:,pos);
prob = min(max(prob,0),1);

end

function [fpr,tpr,thr,auc] = manual_roc(y,score)

thr = linspace(1,0,401)';
fpr = zeros(size(thr));
tpr = zeros(size(thr));

P = sum(y==1);
N = sum(y==0);

for k = 1:numel(thr)
    pred = score >= thr(k);
    tpr(k) = sum(pred & y==1)/max(P,1);
    fpr(k) = sum(pred & y==0)/max(N,1);
end

[fpr,ord] = sort(fpr);
tpr = tpr(ord);
thr = thr(ord);
auc = trapz(fpr,tpr);

end

function scn = generate_scenario(N,p,malicious_fraction,selfish_fraction,mc_id,rf_model)

rng(p.random_seed + 10000*N + 97*mc_id + round(1000*malicious_fraction),'twister');

p = deployment_params(p,N);

dev = init_devices(N,p);
dev = assign_behaviours(dev,malicious_fraction,selfish_fraction);

D = square_distance(dev.position,dev.position);
[gD2D,gBS,indoor,o2iLoss_dB] = generate_channels(dev.position,D,p);   % O2I

features = zeros(N,N,4);
trueLabel = false(N,N);
trueProb = zeros(N,N);

for j = 1:N
    for i = 1:N
        if i==j
            continue;
        end
        [feat,label,latent] = sample_behaviour_features(dev.behaviour{i},p.feature_noise_scale);
        % Pair-specific evidence creates directed observations.
        features(j,i,:) = feat;
        trueLabel(j,i) = logical(label);
        trueProb(j,i) = latent;
    end
end

X = reshape(features,[],4);

% Reliability prior from the behavioural features (ridge or RF, p.prior_model).
priorQ = reshape(prior_predict(rf_model,X,p.prior_model),N,N);
priorQ(1:N+1:end) = 0;

% scn.trust is the reliability input read by the baselines' rules. It is
% overwritten by the shared estimate in the closed loop. The RF is optional.
trust = priorQ;

% Relay eligibility also requires an adequate own Uu link (in the spirit of the
% Rel-17 UE-to-network relay criteria): a device with a poor gNB link cannot relay.
uuPL_dB = -10*log10(max(gBS,realmin));
capable = dev.energy_norm >= p.min_relay_energy_norm & ...
          dev.processing_norm >= p.min_processing_norm & ...
          uuPL_dB(:) <= p.relay_max_uu_pl_dB;

relayCapacity = max(1, min(p.max_community_size-1, ...
    1 + floor((p.max_community_size-2)*dev.processing_norm)));

scn = struct();
scn.N = N;
scn.devices = dev;
scn.D = D;
scn.gD2D = gD2D;
scn.gBS = gBS;
scn.indoor = indoor;
scn.o2iLoss_dB = o2iLoss_dB;
scn.features = features;
scn.trueReliable = trueLabel;
scn.trueReliabilityProb = trueProb;
scn.trust = trust;
scn.capable = capable(:);
scn.relayCapacity = relayCapacity(:);
scn.mc_id = mc_id;
scn.malicious_fraction = malicious_fraction;
scn.selfish_fraction = selfish_fraction;
scn.priorQ = priorQ;
scn.priorModels = rf_model;        % Prior models (ridge and, if trained, RF)
scn.ridge_w = rf_model.ridge_w;    % Needed to recompute the prior after drift
scn.ridge_b = rf_model.ridge_b;
scn.qEst = [];                     % posterior mean (set by the closed loop)
scn.qAdmit = [];                   % Admission score (posterior sample for explorers)
scn.cell_size_m = p.cell_size_m;
scn.tile = sidelink_tiles(dev.position,p);   % Sidelink reuse tile of each device

end

function tile = sidelink_tiles(pos,p)
% Index of the square sidelink-reuse tile containing each device.
nT = max(1,ceil(p.cell_size_m/p.sl_reuse_tile_m));
tx = min(nT,max(1,1+floor(pos(:,1)/p.sl_reuse_tile_m)));
ty = min(nT,max(1,1+floor(pos(:,2)/p.sl_reuse_tile_m)));
tile = (ty-1)*nT + tx;
end

function dev = init_devices(N,p)

dev = struct();
dev.position = p.cell_size_m * rand(N,2);
dev.type = cell(N,1);

dev.capacity_Wh = zeros(N,1);
dev.energy_Wh = zeros(N,1);
dev.energy_norm = zeros(N,1);
dev.processing_norm = zeros(N,1);
dev.priority = zeros(N,1);
dev.Pmax_W = zeros(N,1);
dev.Pbase_W = zeros(N,1);
dev.packet_bits = zeros(N,1);
dev.min_rate_bps = zeros(N,1);
dev.latency_req_ms = zeros(N,1);

cum = cumsum(p.type_prob);

for i=1:N
    t = p.device_types{find(rand<=cum,1,'first')};
    dev.type{i} = t;
    a = type_attributes(t,p);

    soc = 0.20 + 0.80*rand;
    dev.capacity_Wh(i) = a.capacity_Wh;
    dev.energy_Wh(i) = a.capacity_Wh*soc;
    dev.energy_norm(i) = soc;
    dev.processing_norm(i) = clamp01(a.processing + 0.08*randn);
    dev.priority(i) = a.priority;
    dev.Pmax_W(i) = a.Pmax_W;
    dev.Pbase_W(i) = a.Pbase_W;
    dev.packet_bits(i) = a.packet_bits;
    dev.min_rate_bps(i) = a.min_rate_bps;
    dev.latency_req_ms(i) = a.latency_ms;
end

dev.priority = normalize01(dev.priority);
dev.behaviour = repmat({'honest'},N,1);

end

function a = type_attributes(t,p)

switch char(t)
    case 'sensor'
        a = struct('capacity_Wh',4,'processing',0.30,'priority',0.35, ...
            'Pmax_W',0.10,'Pbase_W',0.020,'packet_bits',8e3,'min_rate_bps',5e4,'latency_ms',p.latency_req.sensor);
    case 'actuator'
        a = struct('capacity_Wh',6,'processing',0.45,'priority',0.85, ...
            'Pmax_W',0.20,'Pbase_W',0.035,'packet_bits',8e3,'min_rate_bps',1e6,'latency_ms',p.latency_req.actuator);
    case 'computeNode'
        a = struct('capacity_Wh',12,'processing',0.90,'priority',0.70, ...
            'Pmax_W',0.25,'Pbase_W',0.120,'packet_bits',64e3,'min_rate_bps',5e5,'latency_ms',p.latency_req.computeNode);
    case 'environmentalMonitor'
        a = struct('capacity_Wh',8,'processing',0.35,'priority',0.25, ...
            'Pmax_W',0.10,'Pbase_W',0.025,'packet_bits',12e3,'min_rate_bps',2e4,'latency_ms',p.latency_req.environmentalMonitor);
    case 'wearable'
        a = struct('capacity_Wh',5,'processing',0.50,'priority',0.60, ...
            'Pmax_W',0.12,'Pbase_W',0.040,'packet_bits',32e3,'min_rate_bps',2e5,'latency_ms',p.latency_req.wearable);
    case 'AR_VR_device'
        a = struct('capacity_Wh',18,'processing',0.95,'priority',0.90, ...
            'Pmax_W',0.25,'Pbase_W',0.180,'packet_bits',64e3,'min_rate_bps',5e6,'latency_ms',p.latency_req.AR_VR_device);
    case 'autonomous_vehicle'
        a = struct('capacity_Wh',80,'processing',1.00,'priority',1.00, ...
            'Pmax_W',0.30,'Pbase_W',0.250,'packet_bits',32e3,'min_rate_bps',4e6,'latency_ms',p.latency_req.autonomous_vehicle);
    otherwise
        error('Unknown device type.');
end

end

function dev = assign_behaviours(dev,malicious_fraction,selfish_fraction)

N = numel(dev.type);
idx = randperm(N);

nMal = min(N,round(malicious_fraction*N));
nSelf = min(N-nMal,round(selfish_fraction*N));

if nMal>0
    for i=idx(1:nMal)
        dev.behaviour{i} = 'malicious';
    end
end

if nSelf>0
    for i=idx(nMal+1:nMal+nSelf)
        dev.behaviour{i} = 'selfish';
    end
end

low = find(dev.energy_norm < 0.27);
for k=1:numel(low)
    if strcmp(dev.behaviour{low(k)},'honest')
        dev.behaviour{low(k)} = 'low_battery_unreliable';
    end
end

end

function [gD2D,gBS,indoor,o2i] = generate_channels(pos,D,p)
% Channels.
%   Uu (device-gNB): 3GPP TR 38.901 UMi-Street Canyon (Table 7.4.1-1) with the UMi LOS
%   probability (Table 7.4.2-1), h_BS = p.h_BS_m, h_UT = p.h_UT_m, gNB at the cell centre.
%   For indoor devices the LOS state uses d_2D-out and the O2I low-loss model applies.
%   PC5 (device-device): short-range log-distance model (exponent p.pathloss_exponent,
%   shadowing p.shadow_sigma_dB), plus O2I loss when exactly one end is indoor.

N = size(pos,1);
c = 299792458;
fGHz = p.f_c/1e9;
fspl1m = 20*log10(4*pi*p.f_c/c);

% ---- outdoor-to-indoor loss (TR 38.901 Table 7.4.3-2, low-loss model) -------------
indoor = rand(N,1) < p.indoor_fraction;
d2din = min(p.o2i_d2din_max_m*rand(N,1), p.o2i_d2din_max_m*rand(N,1));
o2i = o2i_wall_loss_dB(fGHz) + p.o2i_in_dB_per_m*d2din + p.o2i_sigma_dB*randn(N,1);
o2i = max(o2i,0) .* indoor;
d2din = d2din .* indoor;

% ---- PC5 -----------------------------------------------------------------------------
shadow = p.shadow_sigma_dB*randn(N,N);
shadow = triu(shadow,1);
shadow = shadow + shadow';
O2Ipair = o2i(:)*double(~indoor(:)') + double(~indoor(:))*o2i(:)';   % symmetric
PL = fspl1m + 10*p.pathloss_exponent*log10(max(D,1)) + shadow + O2Ipair;
gD2D = 10.^(-PL/10);
gD2D(1:N+1:end) = 0;

% ---- Uu: UMi-Street Canyon -----------------------------------------------------------
gNB = [p.cell_size_m/2 p.cell_size_m/2];
d2D = max(sqrt(sum((pos-gNB).^2,2)),10);
d2Dout = max(d2D - d2din,10);
d3D = sqrt(d2D.^2 + (p.h_BS_m - p.h_UT_m)^2);
prLOS = ones(N,1);
far = d2Dout > 18;
prLOS(far) = 18./d2Dout(far) + exp(-d2Dout(far)/36).*(1 - 18./d2Dout(far));
isLOS = rand(N,1) < prLOS;
PLlos = 32.4 + 21*log10(d3D) + 20*log10(fGHz);
PLnlos = max(PLlos, 35.3*log10(d3D) + 22.4 + 21.3*log10(fGHz) - 0.3*(p.h_UT_m - 1.5));
sf = randn(N,1);
PLbs = isLOS.*(PLlos + p.sf_umi_los_dB*sf) + (~isLOS).*(PLnlos + p.sf_umi_nlos_dB*sf) + o2i;
gBS = 10.^(-PLbs/10);

end

%% =========================================================================
%% FRAMEWORK-SPECIFIC RELAY STRUCTURES
%% =========================================================================

function S = build_framework_structure(scn,method,p,varargin)
% TFRS admission uses the estimated reliability scn.qEst (prior + ACK feedback)
% when it is available, otherwise the static prior trust scn.trust.
% The baselines read their reliability input through scn.trust, which the closed loop
% sets for each method. TFRS communities use no hand-tuned weights: the seed is the
% capable unassigned device that the most unassigned devices can admissibly reach, and
% its members are ranked by their relay advantage over their own Uu link.

trustThreshold = p.trust_threshold;
if ~isempty(varargin)
    trustThreshold = varargin{1};
end

N = scn.N;
offdiag = ~eye(N);
capHead = repmat(scn.capable(:).',N,1);
rangeMask = scn.D <= p.PC5_range_m;
physicalMask = rangeMask & offdiag & capHead;

meanIncomingTrust = mean(scn.trust,1)';
channelScore = relay_channel_score(scn);
needMask = scn.gD2D > repmat(scn.gBS(:),1,N);     % PC5 to relay beats own Uu

Tq = scn.trust;
thTFRS = trustThreshold;
if ~isempty(scn.qEst)
    Tq = scn.qEst;
    if isfield(scn,'qAdmit') && ~isempty(scn.qAdmit)
        Tq = scn.qAdmit;          % Optimistic posterior sample for explorers
    end
    if isempty(varargin)
        thTFRS = p.tfrs_threshold;
    end
end

switch upper(char(method))
    case 'TFRS'
        % Need-aware communities. A device joins relay i's community only if
        % its PC5 link to i is stronger than its own Uu link (it can gain from i);
        % members are ranked by that relay advantage. No hand-tuned weights.
        edgeMask = physicalMask & (Tq >= thTFRS);
        communityMask = edgeMask & needMask;
        seedScore = normalize01(sum(communityMask,1)');
        S = greedy_communities(scn,edgeMask,communityMask,seedScore,'advantage',p);
        S.method = method;
        return;

    case 'CAO_SOCIAL'
        edgeMask = physicalMask;
        seedScore = 0.35*normalize01(meanIncomingTrust) + ...
                    0.25*scn.devices.energy_norm + ...
                    0.25*channelScore + ...
                    0.15*scn.devices.processing_norm;
        memberMode = 'social_radio';

    case 'MILITANO_COALITION'
        mutualTrust = min(scn.trust,scn.trust');
        edgeMask = physicalMask & (mutualTrust >= trustThreshold);
        seedScore = 0.50*normalize01(mean(mutualTrust,1)') + ...
                    0.30*scn.devices.energy_norm + ...
                    0.20*channelScore;
        memberMode = 'mutual_trust';

    case 'TFRS_NO_TRUST'
        edgeMask = physicalMask;
        communityMask = edgeMask & needMask;                  % As TFRS, no trust
        seedScore = normalize01(sum(communityMask,1)');
        S = greedy_communities(scn,edgeMask,communityMask,seedScore,'advantage',p);
        S.method = method;
        return;

    otherwise
        error('Unknown framework method: %s',method);
end

S = greedy_communities(scn,edgeMask,edgeMask,seedScore,memberMode,p);
S.method = method;

end

function S = greedy_communities(scn,associationMask,communityMask,seedScore,memberMode,p)

N = scn.N;
unassigned = true(N,1);
communities = {};
candidateHeads = {};
seedList = [];

while any(unassigned)

    candidates = find(unassigned & scn.capable);

    if isempty(candidates)
        u = find(unassigned,1,'first');
        communities{end+1} = u; %#ok<AGROW>
        candidateHeads{end+1} = u; %#ok<AGROW>
        seedList(end+1) = u; %#ok<AGROW>
        unassigned(u) = false;
        continue;
    end

    coverage = zeros(numel(candidates),1);
    for a=1:numel(candidates)
        h = candidates(a);
        coverage(a) = sum(unassigned & communityMask(:,h));
    end

    key = coverage + 1e-3*normalize01(seedScore(candidates));
    [~,ix] = max(key);
    seed = candidates(ix);

    nbr = find(unassigned & communityMask(:,seed));
    nbr(nbr==seed) = [];

    if isempty(nbr)
        members = seed;
    else
        ms = community_member_score(scn,nbr,seed,memberMode,p);
        [~,ord] = sort(ms,'descend');
        maxMembers = min([p.max_community_size-1, scn.relayCapacity(seed), numel(nbr)]);
        chosen = nbr(ord(1:maxMembers));
        members = [seed; chosen(:)];
    end

    % Candidate heads must be able to serve every non-head member according
    % to the association mask and must have enough relay capacity.
    heads = [];
    for h = members(:)'
        if ~scn.capable(h)
            continue;
        end
        others = setdiff(members,h);
        if scn.relayCapacity(h) < numel(others)
            continue;
        end
        if isempty(others) || all(associationMask(others,h))
            heads(end+1) = h; %#ok<AGROW>
        end
    end

    if isempty(heads)
        heads = seed;
        valid = [seed; nbr(associationMask(nbr,seed))];
        if numel(valid) > p.max_community_size
            valid = valid(1:p.max_community_size);
        end
        members = valid;
    end

    communities{end+1} = members(:)'; %#ok<AGROW>
    candidateHeads{end+1} = heads(:)'; %#ok<AGROW>
    seedList(end+1) = seed; %#ok<AGROW>
    unassigned(members) = false;
end

coverage = mean(any(associationMask,2));

S = struct();
S.communities = communities;
S.candidateHeads = candidateHeads;
S.seeds = seedList(:);
S.associationMask = associationMask;
S.communityMask = communityMask;
S.coverage = coverage;
S.numCommunities = numel(communities);

end

function s = community_member_score(scn,nodes,seed,mode,p)

ch = normalize01(log10(scn.gD2D(nodes,seed)+eps));
tr = scn.trust(nodes,seed);
mutual = min(scn.trust(nodes,seed),scn.trust(seed,nodes)');
priority = scn.devices.priority(nodes);

switch mode
    case 'advantage'
        % Relay advantage of each candidate member (PC5 gain to the seed over
        % its own Uu gain), in dB.
        s = 10*log10(scn.gD2D(nodes,seed)+eps) - 10*log10(scn.gBS(nodes)+eps);
    case 'social_radio'
        s = 0.45*tr + 0.35*ch + 0.20*priority;
    case 'mutual_trust'
        s = 0.60*mutual + 0.25*ch + 0.15*priority;
    otherwise
        s = ch;
end

end

function score = relay_channel_score(scn)

g1 = normalize01(log10(max(scn.gBS,eps)));
G = scn.gD2D;
G(1:scn.N+1:end) = NaN;
g2 = normalize01(mean(log10(G),1,'omitnan')');
score = 0.45*g1 + 0.55*g2;

end


%% =========================================================================
%% MULTI-OBJECTIVE EVALUATION
%% =========================================================================

function [F,V,metrics,decoded] = evaluate_genome(z,scn,S,p)

decoded = decode_genome(z,scn,S,p);
metrics = evaluate_decoded(decoded,scn,S,p);

F = [metrics.ServiceUtility, ...
     metrics.EnergyEfficiency_bitJ, ...
    -metrics.TailLatency_ms];

V = metrics.ConstraintViolation;

end

function d = decode_genome(z,scn,S,p)

K = numel(S.communities);
N = scn.N;
Ddim = K + N;

if numel(z) ~= Ddim
    error('Genome dimension mismatch.');
end

z = min(max(z(:),0),1);

heads = zeros(K,1);
relayOf = (1:N)';

for k=1:K
    cand = S.candidateHeads{k};
    if isempty(cand)
        cand = S.communities{k}(1);
    end
    idx = 1 + floor(z(k)*numel(cand));
    idx = min(max(idx,1),numel(cand));
    heads(k) = cand(idx);

    members = S.communities{k};
    relayOf(members) = heads(k);
    relayOf(heads(k)) = heads(k);
end

powerFrac = z(K+1:K+N);
Ptx = max(1e-5,powerFrac .* scn.devices.Pmax_W);

d = struct();
d.heads = heads;
d.relayOf = relayOf;
d.Ptx = Ptx;
d.powerFrac = powerFrac;

end

%% -------------------------------------------------------------------------
%  Evaluation wrappers.
%  evaluate_decoded  : objectives as seen by the OPTIMISER (estimated reliability,
%                      scn.qEst, when p.obj_use_q is true; otherwise nominal objectives).
%  evaluate_realised : metrics REPORTED for the chosen configuration, evaluated under
%                      the TRUE current behaviour (scn.trueReliabilityProb).
%  Both apply the selective relay-or-direct rule when p.adaptive is true.
% -------------------------------------------------------------------------

function m = evaluate_decoded(d,scn,S,p)

qObj = [];
if p.obj_use_q && ~isempty(scn.qEst)
    qObj = scn.qEst;
end
m = evaluate_with_rule(d,scn,S,p,qObj);

end

function m = evaluate_realised(d,scn,S,p)

m = evaluate_with_rule(d,scn,S,p,scn.trueReliabilityProb);

end

function m = evaluate_with_rule(d,scn,S,p,qObj)
% Relay-or-direct rule for every device j assigned to relay i (one refinement pass),
% using the ESTIMATED reliability q_hat(j,i):
%   self-interested test (all methods):
%       q_hat*R_rel >= g*R_dir  and  D_rel/q_hat <= max(D_dir, D_req)
%   Cooperative offloading test (TFRS, p.coop_rule): "save resources, do no harm"
%       SE_Uu(i) > SE_Uu(j)                  (relay carries j's bits with fewer gNB RBs)
%       q_hat*R_rel >= min(R_dir, R_min)     (rate may fall only to what j needs)
%       D_rel/q_hat <= max(D_dir, D_req)     (delay may rise only to what j tolerates)
% j keeps the relay if either test passes; otherwise it uses its own Uu link.

if p.adaptive && ~isempty(scn.qEst)
    N = scn.N;
    ar = (1:N)';
    a = evaluate_decoded_core(d,scn,S,p,[]);

    rel = d.relayOf(:) ~= ar;
    idx = find(rel);
    qh = ones(N,1);
    qh(idx) = min(max(scn.qEst(sub2ind([N N],idx,d.relayOf(idx))),p.min_pe),1);

    g = p.selective_gain*ones(N,1);
    if ~isempty(p.gain_vec), g = p.gain_vec(:); end
    dev = scn.devices;

    okSelf = (a.RateRelayAll .* qh >= g .* a.RateDirectAll) & ...
             (a.LatencyRelayAll ./ qh <= max(a.LatencyDirectAll,dev.latency_req_ms(:)));
    okCoop = false(N,1);
    if p.coop_rule
        okCoop = (a.SEuu(d.relayOf(:)) > a.SEuu) & ...
            (a.RateRelayAll .* qh >= min(a.RateDirectAll,dev.min_rate_bps(:))) & ...
            (a.LatencyRelayAll ./ qh <= max(a.LatencyDirectAll,dev.latency_req_ms(:)));
    end

    revert = rel & ~(okSelf | okCoop);
    d.relayOf = d.relayOf(:);
    d.relayOf(revert) = ar(revert);
end

m = evaluate_decoded_core(d,scn,S,p,qObj);

end

function m = evaluate_decoded_core(d,scn,S,p,q)
% Physical model.
%   Flows: every device has one flow. A relayed flow uses PC5 (member -> head) and then
%   the head's Uu link (UE-to-network relay); a direct flow uses its own Uu link.
%   Resources: QoS-aware RB allocation in each pool. A flow requests the RBs that
%   deliver its required rate R_req at the spectral efficiency of the link carrying it,
%       n_f = R_req,f / (BW_RB * SE_f),   R_req = max(R_min, L_packet/(0.5*D_req)),
%   (capped at p.rb_cap_factor x the equal share). If sum(n_f) <= pool, every flow
%   gets n_f and the leftover RBs are shared equally; otherwise all requests are scaled
%   down proportionally and extra scheduling rounds occur. Relaying a device with a
%   poor Uu link through a head with a good Uu link therefore REDUCES the gNB RB demand.
%   Pools: Uu = p.BW_total_Hz - p.BW_SL_Hz; sidelink = p.BW_SL_Hz, reused across square
%   tiles of p.sl_reuse_tile_m (flows whose head lies in the same tile share the pool).
%   Interference: interference-over-thermal (IoT) that grows with the pool's RB
%   utilisation, up to p.iot_uu_max_dB / p.iot_sl_max_dB at full load. Spectral
%   efficiency per direction is capped at p.se_max (256-QAM).
%   Latency: transmission (+ PC5 hop, store-and-forward) + processing + scheduling.

N = scn.N;
dev = scn.devices;
relayOf = d.relayOf(:);
heads = unique(d.heads(:));
Ptx = d.Ptx(:);
ar = (1:N)';

relayedMask = relayOf ~= ar;
relayedIdx = find(relayedMask);
load = accumarray(relayOf(relayedMask),1,[N 1]);
nRelayed = numel(relayedIdx);

Rreq = max(dev.min_rate_bps(:), dev.packet_bits(:)./(0.5*1e-3*dev.latency_req_ms(:)));

BW_RB = p.BW_total_Hz / max(p.RBs,1);
RB_SL = max(1,floor(p.BW_SL_Hz/BW_RB));
RB_Uu = max(1,p.RBs - RB_SL);

% ---------------- Uu: one flow per device, carried by its serving Uu link -----------
uuNode = relayOf;                        % link (device) that carries flow j over Uu
noiseUu = thermal_noise_W(RB_Uu*BW_RB/N,p.noise_figure_dB);   % equal-share reference
rhoUu = 1;
for pass = 1:2                           % utilisation <-> interference fixed point
    I_BS = rhoUu*(10^(p.iot_uu_max_dB/10)-1)*noiseUu;      % load-scaled IoT
    sinrDLuu = p.P_gNB_W*scn.gBS(:)/(noiseUu+I_BS);
    sinrULuu = Ptx.*scn.gBS(:)/(noiseUu+I_BS);
    SEuu = 0.5*(min(log2(1+sinrDLuu),p.se_max) + min(log2(1+sinrULuu),p.se_max));
    [rbUu,utilUu,roundsUu] = qos_rb_allocation(Rreq,SEuu(uuNode),RB_Uu,BW_RB,p);
    rhoUu = min(1,utilUu);
end
Ruu = rbUu*BW_RB.*SEuu(uuNode);          % Uu rate of every flow

% direct alternative of relayed flows: own Uu link with the same leftover share
RdirAlt = Ruu;
if nRelayed > 0
    need0 = min(Rreq(relayedIdx)./(BW_RB*max(SEuu(relayedIdx),1e-3)), p.rb_cap_factor*RB_Uu/N);
    extra = max(0,RB_Uu - sum(min(Rreq./(BW_RB*max(SEuu(uuNode),1e-3)),p.rb_cap_factor*RB_Uu/N)))/N;
    scale = min(1,RB_Uu/max(utilUu*RB_Uu,eps));
    RdirAlt(relayedIdx) = (need0*scale + extra)*BW_RB.*SEuu(relayedIdx);
end

% ---------------- PC5: relayed flows, per reuse tile of the serving head -----------
Rsl = inf(N,1);
sinrSL = inf(N,1);
roundsSL = zeros(N,1);
nTiles = max(scn.tile);
slUtil = zeros(nTiles,1);
for t = unique(scn.tile(relayOf(relayedIdx)))'
    f = relayedIdx(scn.tile(relayOf(relayedIdx))==t);
    nf = numel(f);
    noiseSL = thermal_noise_W(RB_SL*BW_RB/max(nf,1),p.noise_figure_dB);
    rho = 1;
    for pass = 1:2
        I_SL = rho*(10^(p.iot_sl_max_dB/10)-1)*noiseSL;    % load-scaled IoT
        h = relayOf(f);
        sDL2 = Ptx(h).*scn.gD2D(sub2ind([N N],h,f))/(noiseSL+I_SL);
        sUL1 = Ptx(f).*scn.gD2D(sub2ind([N N],f,h))/(noiseSL+I_SL);
        SEsl = 0.5*(min(log2(1+sDL2),p.se_max) + min(log2(1+sUL1),p.se_max));
        [rbSL,u,rnd] = qos_rb_allocation(Rreq(f),SEsl,RB_SL,BW_RB,p);
        rho = min(1,u);
    end
    Rsl(f) = rbSL*BW_RB.*SEsl;
    sinrSL(f) = min(sDL2,sUL1);
    roundsSL(f) = rnd;
    slUtil(t) = u;
end

% ---------------- per-flow rate, latency, delivery ----------------------------------
rate = zeros(N,1);
latency_ms = zeros(N,1);
txDelay_ms = zeros(N,1);
procDelay_ms = zeros(N,1);
schedDelay_ms = zeros(N,1);
minSINR = zeros(N,1);
successProb = zeros(N,1);
rateDirectAll = nan(N,1);
rateRelayAll = nan(N,1);
latDirectAll = nan(N,1);
latRelayAll = nan(N,1);
totalPower = dev.Pbase_W + Ptx + load*p.relay_processing_W_per_user;

for j = 1:N
    i = relayOf(j);
    bits = dev.packet_bits(j);
    if i == j
        rate(j) = Ruu(j);
        minSINR(j) = min(sinrDLuu(j),sinrULuu(j));
        behaviourProb = 1;
        txDelay = 1000*bits/max(rate(j),1);
        procDelay = p.base_processing_delay_ms;
        schedDelay = p.base_scheduling_delay_ms*roundsUu;
        rateDirectAll(j) = rate(j);
        latDirectAll(j) = txDelay + procDelay + schedDelay;
    else
        rate(j) = min(Rsl(j),Ruu(j));
        minSINR(j) = min([sinrSL(j) sinrDLuu(i) sinrULuu(i)]);
        behaviourProb = scn.trueReliabilityProb(j,i);
        txDelay = 1000*bits*(1/max(Rsl(j),1) + 1/max(Ruu(j),1));     % store-and-forward
        procDelay = p.base_processing_delay_ms * ...
            (1 + p.relay_processing_load_factor * ...
            load(i)/max(dev.processing_norm(i),0.1));
        schedDelay = p.base_scheduling_delay_ms*(roundsSL(j) + roundsUu);
        rateRelayAll(j) = rate(j);
        rateDirectAll(j) = RdirAlt(j);
        latDirectAll(j) = 1000*bits/max(RdirAlt(j),1) + p.base_processing_delay_ms + ...
            p.base_scheduling_delay_ms*roundsUu;
    end
    txDelay_ms(j) = txDelay;
    procDelay_ms(j) = procDelay;
    schedDelay_ms(j) = schedDelay;
    latency_ms(j) = txDelay + procDelay + schedDelay;
    if i ~= j
        latRelayAll(j) = latency_ms(j);
    end

    sinr_dB = 10*log10(max(minSINR(j),eps));
    radioProb = 1/(1+exp(-(sinr_dB-p.SINR_min_dB)/2));
    qosProb = min(1, rate(j)/max(dev.min_rate_bps(j),1));
    successProb(j) = clamp01(behaviourProb*radioProb*(0.6+0.4*qosProb));
end

% Reliability-aware objectives (q = estimate for the optimiser, truth for reports).
pe = ones(N,1);
if ~isempty(q) && nRelayed > 0
    pe(relayedIdx) = min(max(q(sub2ind([N N],relayedIdx,relayOf(relayedIdx))),p.min_pe),1);
end
serviceUtility = sum(log(1 + rate.*pe/1e6));
EE = sum(rate.*pe)/max(sum(totalPower),eps);

% Relay lifetime only over heads that actually forward traffic.
forwardingHeads = find(load>0);
if isempty(forwardingHeads)
    selectedLifetime = NaN;
    forwardingLife = [];
else
    forwardingLife = dev.energy_Wh(forwardingHeads)./max(totalPower(forwardingHeads),eps);
    selectedLifetime = min(forwardingLife);
end

tailLatency = quantile_local(latency_ms./pe,p.latency_quantile);   % P90 latency

sinr_dB_all = 10*log10(max(minSINR,eps));
sinrDef = max(0,p.SINR_min_dB - sinr_dB_all);
rateDef = max(0,dev.min_rate_bps-rate)./max(dev.min_rate_bps,1);
latDef = max(0,latency_ms-dev.latency_req_ms)./max(dev.latency_req_ms,1);

sinrViolation = mean(sinrDef/max(abs(p.SINR_min_dB),1));
rateViolation = mean(rateDef);
latencyViolation = mean(latDef);
% Soft QoS constraint (violation budget). Each device's normalised deficit is capped at 1,
% so a device in outage counts once; feasible if the mean is <= p.feasibility_tolerance.
devDeficit = min(1, sinrDef/max(abs(p.SINR_min_dB),1) + rateDef + latDef);
V = mean(devDeficit);

% Relay participation condition: a forwarding relay must last at least L_req.
lifetimeViolation = 0;
if p.Lreq_h > 0 && isfinite(selectedLifetime)
    lifetimeViolation = max(0,p.Lreq_h - selectedLifetime)/p.Lreq_h;
end
V = V + lifetimeViolation;

% Reported only (revision): service with the forwarding losses of the true relay
% behaviour. A relayed flow needs 1/l transmissions per delivered packet, so
%   - its Uu RBs are counted 1/l times (conservative: a packet dropped on the uplink
%     before the Uu hop would not use Uu RBs again), and
%   - its effective rate is l*R and its effective latency D/l, as in the objectives
%     but with the true forwarding probability l instead of the trust score.
% l is floored at p.min_pe, as in the objectives. Direct flows have l = 1.
ellF = ones(N,1);
if nRelayed > 0
    ellF(relayedIdx) = max(scn.trueReliabilityProb( ...
        sub2ind([N N],relayedIdx,relayOf(relayedIdx))),p.min_pe);
end
needCap = min(Rreq./(BW_RB*max(SEuu(uuNode),1e-3)), p.rb_cap_factor*RB_Uu/N);
uuLoadRetx = sum(needCap./ellF)/RB_Uu;
rateEff = rate.*ellF;
latEff = latency_ms./ellF;
rateDefE = max(0,dev.min_rate_bps-rateEff)./max(dev.min_rate_bps,1);
latDefE = max(0,latEff-dev.latency_req_ms)./max(dev.latency_req_ms,1);
devDeficitE = min(1, sinrDef/max(abs(p.SINR_min_dB),1) + rateDefE + latDefE);
effOutage = mean(devDeficitE > 0);
effViolation = mean(devDeficitE) + lifetimeViolation;

nBad = 0;
if nRelayed == 0
    UAR = 0;
else
    bad = ~scn.trueReliable(sub2ind([N N],relayedIdx,relayOf(relayedIdx)));
    UAR = mean(bad);
    nBad = sum(bad);
end

m = struct();
m.ServiceUtility = serviceUtility;
m.EnergyEfficiency_bitJ = EE;
m.SelectedRelayLifetime_h = selectedLifetime;
m.TailLatency_ms = tailLatency;
m.ConstraintViolation = V;
m.OutageFraction = mean(devDeficit > 0);
m.UuLoadRetx = uuLoadRetx;                     % gNB RB load counting retransmissions
m.EffOutageFraction = effOutage;               % outage with l*R and D/l
m.EffConstraintViolation = effViolation;       % V(z) with l*R and D/l
m.SINRViolation = sinrViolation;
m.RateViolation = rateViolation;
m.LatencyViolation = latencyViolation;
m.NumSINRViolations = sum(sinr_dB_all < p.SINR_min_dB);
m.NumRateViolations = sum(rate < dev.min_rate_bps);
m.NumLatencyViolations = sum(latency_ms > dev.latency_req_ms);
m.ExpectedDSR = mean(successProb);
m.UAR = UAR;
m.UnreliableRelayedFraction = nBad/N;          % Share of ALL devices
m.OffloadRatio = nRelayed/N;
m.UuLinks = N - nRelayed;                      % Devices holding a Uu link
m.UuLoad = utilUu;                             % gNB RB demand / Uu RBs
m.SEuu = SEuu;                                 % Uu spectral efficiency of each device
m.SLLoad = max([slUtil;0]);                    % Busiest sidelink tile
m.AC = S.coverage;
m.RateSatisfaction = mean(rate >= dev.min_rate_bps);
m.LatencySatisfaction = mean(latency_ms <= dev.latency_req_ms);
m.SINRSatisfaction = mean(sinr_dB_all >= p.SINR_min_dB);
m.JointQoSSatisfaction = mean((rate >= dev.min_rate_bps) & ...
    (latency_ms <= dev.latency_req_ms) & ...
    (sinr_dB_all >= p.SINR_min_dB));
m.Rate_bps = rate;
m.Latency_ms = latency_ms;
m.MinSINR = minSINR;
m.SuccessProbability = successProb;
m.TotalPower_W = totalPower;
m.Heads = heads;
m.RelayOf = relayOf;
m.LifetimeViolation = lifetimeViolation;
m.RateDirectAll = rateDirectAll;
m.RateRelayAll = rateRelayAll;
m.LatencyDirectAll = latDirectAll;
m.LatencyRelayAll = latRelayAll;
m.NumRelayed = nRelayed;
m.ActiveLinks = N + nRelayed;
m.SchedulingRounds = roundsUu;
m.RB_Bandwidth_Hz = BW_RB;
m.TransmissionDelay_ms = txDelay_ms;
m.ProcessingDelay_ms = procDelay_ms;
m.SchedulingDelay_ms = schedDelay_ms;
m.MeanTransmissionDelay_ms = mean(txDelay_ms);
m.MeanProcessingDelay_ms = mean(procDelay_ms);
m.MeanSchedulingDelay_ms = mean(schedDelay_ms);
m.MeanRate_Mbps = mean(rate)/1e6;
m.MinRate_Mbps = min(rate)/1e6;
m.P10Rate_Mbps = quantile_local(rate/1e6,0.10);
m.MeanLatency_ms = mean(latency_ms);
m.P95Latency_ms = quantile_local(latency_ms,0.95);
m.Load = load;
m.ForwardingHeads = forwardingHeads(:);
m.ForwardingRelayLifetime_h = forwardingLife;

end

function [rb,util,rounds] = qos_rb_allocation(Rreq,SE,RBtot,BW_RB,p)
% QoS-aware RB allocation in one pool. Each flow requests the RBs that give its
% required rate at its spectral efficiency (capped at p.rb_cap_factor x equal share).
% Under-load: request + equal share of the leftover. Over-load: proportional scaling.
F = numel(Rreq);
if F == 0
    rb = zeros(0,1); util = 0; rounds = 0; return;
end
need = Rreq(:)./(BW_RB*max(SE(:),1e-3));
need = min(need, p.rb_cap_factor*RBtot/F);
tot = sum(need);
util = tot/RBtot;
if tot <= RBtot
    rb = need + (RBtot - tot)/F;
    rounds = 1;
else
    rb = need*RBtot/tot;
    rounds = ceil(util);
end
end

function m = finalize_delivery_metric(m,p,seed)

old = rng;
rng(seed,'twister');
succ = 0;
att = 0;

for j=1:numel(m.SuccessProbability)
    trials = rand(p.packets_per_device,1) < m.SuccessProbability(j);
    succ = succ + sum(trials);
    att = att + numel(trials);
end

m.DSR = succ/max(att,1);
rng(old);

end


%% =========================================================================
%% NSGA-II / NSGA-III
%% =========================================================================

function sol = solve_moo(scn,S,p,solver,popSize,generations)

dim = numel(S.communities) + scn.N;

switch upper(char(solver))
    case 'NSGAII'
        sol = solve_nsga(scn,S,p,dim,popSize,generations,false);
    case 'NSGAIII'
        sol = solve_nsga(scn,S,p,dim,popSize,generations,true);
    case 'MOEAD'
        sol = solve_moead(scn,S,p,dim,popSize,generations);
    otherwise
        error('Unknown solver: %s',solver);
end

end

function X = initialize_population(popSize,dim,K,N,p)
% Generate a diverse population with feasibility-oriented power genes.
% The first K genes select candidate relay heads. The following N genes are
% normalized UE transmit-power fractions.

X = rand(popSize,dim);

if N > 0 && K+N <= dim
    powerCols = K + (1:N);
    pmin = min(max(p.initial_power_min,0),1);
    X(:,powerCols) = pmin + (1-pmin)*rand(popSize,N);

    nMax = min(popSize,max(1,round(p.initial_max_power_fraction*popSize)));
    X(1:nMax,powerCols) = 1;
end

end

function sol = solve_nsga(scn,S,p,dim,popSize,generations,useNSGAIII)

K = numel(S.communities);
X = initialize_population(popSize,dim,K,scn.N,p);
[F,V] = evaluate_population(X,scn,S,p);

% ----------------------------------------------------------------------
% Feasible-solution archive
% Store every numerically feasible objective vector when it is FIRST
% evaluated. This archive describes the feasible objective space explored
% during optimisation; it is not restricted to the final population.
% ----------------------------------------------------------------------
feasibleArchiveF = F(V <= p.feasibility_tolerance,:);

% Maintain a compact non-dominated envelope separately. This avoids an
% expensive O(n^2) Pareto search over the full dense archive later.
[feasibleEnvelopeF,~] = nondominated_objective_set(feasibleArchiveF);

history = cell(generations,1);
historyBestViolation = zeros(generations,1);
historyFeasibleFraction = zeros(generations,1);

for g=1:generations

    [rank,fronts] = fast_nondominated_sort(F,V,p.feasibility_tolerance);
    crowd = crowding_all(F,fronts);

    Q = zeros(popSize,dim);
    q = 1;
    while q <= popSize
        a = tournament_pick(rank,crowd);
        b = tournament_pick(rank,crowd);
        [c1,c2] = crossover_mutate(X(a,:),X(b,:),p);
        Q(q,:) = c1;
        if q+1<=popSize
            Q(q+1,:) = c2;
        end
        q = q+2;
    end

    [Fq,Vq] = evaluate_population(Q,scn,S,p);

    % Archive newly evaluated feasible offspring BEFORE environmental
    % selection. Therefore dominated-but-feasible operating points are
    % retained for the feasible objective-space cloud.
    archiveMask = Vq <= p.feasibility_tolerance;
    if any(archiveMask)
        newFeasibleF = Fq(archiveMask,:);
        feasibleArchiveF = [ ...
            feasibleArchiveF; ...
            newFeasibleF]; %#ok<AGROW>

        % Exact archive envelope can be updated from the previous envelope
        % plus only the newly evaluated feasible batch.
        [feasibleEnvelopeF,~] = nondominated_objective_set([ ...
            feasibleEnvelopeF; newFeasibleF]);
    end

    XR = [X;Q];
    FR = [F;Fq];
    VR = [V;Vq];

    if useNSGAIII
        keep = environmental_nsga3(FR,VR,popSize,p.feasibility_tolerance);
    else
        keep = environmental_nsga2(FR,VR,popSize,p.feasibility_tolerance);
    end

    X = XR(keep,:);
    F = FR(keep,:);
    V = VR(keep);

    history{g} = feasible_front(F,V,p.feasibility_tolerance);
    historyBestViolation(g) = min(V);
    historyFeasibleFraction(g) = mean(V <= p.feasibility_tolerance);
end

[trueFrontF,trueFrontIdx] = feasible_front(F,V,p.feasibility_tolerance);
hasFeasibleFinalFront = ~isempty(trueFrontIdx);

% Keep a least-infeasible fallback only for routines that require a
% representative solution. It is never labelled or counted as Pareto-feasible.
if hasFeasibleFinalFront
    frontF = trueFrontF;
    frontIdx = trueFrontIdx;
else
    [~,best] = min(V);
    frontIdx = best;
    frontF = F(best,:);
end

% Final constraint diagnostics for the least-violating member. These are
% especially useful when no strict feasible solution has yet been found.
[bestConstraintViolation,bestIdx] = min(V);
[~,~,bestConstraintMetrics] = evaluate_genome(X(bestIdx,:)',scn,S,p);

sol = struct();
sol.X = X;
sol.F = F;
sol.V = V;
sol.FrontF = frontF;
sol.FrontX = X(frontIdx,:);
sol.TrueFrontF = trueFrontF;
sol.TrueFrontX = X(trueFrontIdx,:);
sol.HasFeasibleFinalFront = hasFeasibleFinalFront;
sol.FeasibleArchiveF = feasibleArchiveF;
sol.FeasibleEnvelopeF = feasibleEnvelopeF;
sol.HistoryFronts = history;
sol.HistoryBestViolation = historyBestViolation;
sol.HistoryFeasibleFraction = historyFeasibleFraction;
sol.FeasibleFraction = mean(V <= p.feasibility_tolerance);
sol.BestConstraintViolation = bestConstraintViolation;
sol.BestSINRViolation = bestConstraintMetrics.SINRViolation;
sol.BestRateViolation = bestConstraintMetrics.RateViolation;
sol.BestLatencyViolation = bestConstraintMetrics.LatencyViolation;
sol.BestNumSINRViolations = bestConstraintMetrics.NumSINRViolations;
sol.BestNumRateViolations = bestConstraintMetrics.NumRateViolations;
sol.BestNumLatencyViolations = bestConstraintMetrics.NumLatencyViolations;

end

function keep = environmental_nsga2(F,V,N,tol)

[~,fronts] = fast_nondominated_sort(F,V,tol);
keep = [];

for f=1:numel(fronts)
    idx = fronts{f};
    if isempty(idx), continue; end

    if numel(keep)+numel(idx) <= N
        keep = [keep idx]; %#ok<AGROW>
    else
        cd = crowding_distance(F(idx,:));
        [~,ord] = sort(cd,'descend');
        need = N-numel(keep);
        keep = [keep idx(ord(1:need))]; %#ok<AGROW>
        break;
    end
end

keep = keep(:);

end

function keep = environmental_nsga3(F,V,N,tol)

[~,fronts] = fast_nondominated_sort(F,V,tol);
selected = [];
last = [];

for f=1:numel(fronts)
    idx = fronts{f};
    if isempty(idx), continue; end
    if numel(selected)+numel(idx) <= N
        selected = [selected idx]; %#ok<AGROW>
    else
        last = idx;
        break;
    end
end

if numel(selected) >= N
    keep = selected(1:N)';
    return;
end

need = N-numel(selected);
allIdx = [selected last];

Fn = normalize_objectives(F(allIdx,:));
R = generate_reference_directions(size(F,2),N);

[assoc,dist] = associate_reference(Fn,R);

rho = zeros(size(R,1),1);
for s=1:numel(selected)
    local = find(allIdx==selected(s),1);
    rho(assoc(local)) = rho(assoc(local))+1;
end

lastLocal = zeros(numel(last),1);
for i=1:numel(last)
    lastLocal(i) = find(allIdx==last(i),1);
end

chosen = [];
available = true(numel(last),1);

while numel(chosen)<need && any(available)

    refsWithCandidates = unique(assoc(lastLocal(available)));
    if isempty(refsWithCandidates), break; end

    minRho = min(rho(refsWithCandidates));
    rCandidates = refsWithCandidates(rho(refsWithCandidates)==minRho);
    r = rCandidates(randi(numel(rCandidates)));

    cand = find(available & assoc(lastLocal)==r);
    if isempty(cand)
        rho(r)=inf;
        continue;
    end

    if rho(r)==0
        [~,ii] = min(dist(lastLocal(cand)));
        pick = cand(ii);
    else
        pick = cand(randi(numel(cand)));
    end

    chosen(end+1) = last(pick); %#ok<AGROW>
    available(pick)=false;
    rho(r)=rho(r)+1;
end

if numel(chosen)<need
    rem = last(available);
    chosen = [chosen rem(1:min(need-numel(chosen),numel(rem)))]; %#ok<AGROW>
end

keep = [selected chosen]';
keep = keep(1:min(N,numel(keep)));

end

function [rank,fronts] = fast_nondominated_sort(F,V,tol)

N = size(F,1);
S = cell(N,1);
n = zeros(N,1);
rank = inf(N,1);
fronts = {};

front1 = [];

for i=1:N
    for j=i+1:N
        dij = constraint_dominates(F(i,:),V(i),F(j,:),V(j),tol);
        dji = constraint_dominates(F(j,:),V(j),F(i,:),V(i),tol);

        if dij
            S{i}(end+1)=j; %#ok<AGROW>
            n(j)=n(j)+1;
        elseif dji
            S{j}(end+1)=i; %#ok<AGROW>
            n(i)=n(i)+1;
        end
    end
end

for i=1:N
    if n(i)==0
        rank(i)=1;
        front1(end+1)=i; %#ok<AGROW>
    end
end

fronts{1}=front1;
f=1;

while f<=numel(fronts) && ~isempty(fronts{f})
    Q=[];
    for i=fronts{f}
        for j=S{i}
            n(j)=n(j)-1;
            if n(j)==0
                rank(j)=f+1;
                Q(end+1)=j; %#ok<AGROW>
            end
        end
    end
    if ~isempty(Q)
        fronts{f+1}=unique(Q,'stable'); %#ok<AGROW>
    end
    f=f+1;
end

end

function yes = constraint_dominates(Fa,Va,Fb,Vb,tol)
fa = Va<=tol;
fb = Vb<=tol;

if fa && ~fb
    yes = true;
elseif ~fa && fb
    yes = false;
elseif ~fa && ~fb
    yes = Va < Vb;
else
    yes = all(Fa>=Fb) && any(Fa>Fb);
end

end

function crowd = crowding_all(F,fronts)

crowd = zeros(size(F,1),1);

for f=1:numel(fronts)
    idx = fronts{f};
    if isempty(idx), continue; end
    crowd(idx) = crowding_distance(F(idx,:));
end

end

function d = crowding_distance(F)

N=size(F,1);
M=size(F,2);
d=zeros(N,1);

if N<=2
    d(:)=inf;
    return;
end

for m=1:M
    [v,ord]=sort(F(:,m));
    d(ord(1))=inf;
    d(ord(end))=inf;
    span=max(v)-min(v);
    if span<=eps, continue; end
    for k=2:N-1
        if isfinite(d(ord(k)))
            d(ord(k))=d(ord(k))+(v(k+1)-v(k-1))/span;
        end
    end
end

end

function idx = tournament_pick(rank,crowd)

N=numel(rank);
a=randi(N); b=randi(N);

if rank(a)<rank(b)
    idx=a;
elseif rank(b)<rank(a)
    idx=b;
elseif crowd(a)>crowd(b)
    idx=a;
elseif crowd(b)>crowd(a)
    idx=b;
else
    idx=[a b];
    idx=idx(randi(2));
end

end

function [c1,c2] = crossover_mutate(a,b,p)
% Simulated binary crossover + polynomial mutation on [0,1] genes
% (Deb & Agrawal), the variation operators NSGA-II/III were designed with.
D = numel(a); c1 = a; c2 = b;
if rand < p.crossover_rate
    for k = 1:D
        if rand <= 0.5 && abs(a(k)-b(k)) > 1e-12
            u = rand;
            if u <= 0.5
                bq = (2*u)^(1/(p.sbx_eta+1));
            else
                bq = (1/(2*(1-u)))^(1/(p.sbx_eta+1));
            end
            c1(k) = 0.5*((1+bq)*a(k) + (1-bq)*b(k));
            c2(k) = 0.5*((1-bq)*a(k) + (1+bq)*b(k));
        end
    end
end
c1 = poly_mutate(c1,1/D,p.pm_eta);
c2 = poly_mutate(c2,1/D,p.pm_eta);
c1 = min(max(c1,0),1);
c2 = min(max(c2,0),1);
end

function x = poly_mutate(x,pm,eta)
for k = 1:numel(x)
    if rand < pm
        u = rand;
        if u < 0.5
            dlt = (2*u)^(1/(eta+1)) - 1;
        else
            dlt = 1 - (2*(1-u))^(1/(eta+1));
        end
        x(k) = x(k) + dlt;          % genes live on [0,1]
    end
end
end

function [F,V] = evaluate_population(X,scn,S,p)

N=size(X,1);
F=zeros(N,3);
V=zeros(N,1);

for i=1:N
    [F(i,:),V(i)] = evaluate_genome(X(i,:)',scn,S,p);
end

end

function [frontF,idx] = feasible_front(F,V,varargin)

if isempty(varargin)
    tol = 1e-12;
else
    tol = varargin{1};
end

feas = find(V<=tol);

if isempty(feas)
    frontF=[];
    idx=[];
    return;
end

dom=false(numel(feas),1);
for a=1:numel(feas)
    for b=1:numel(feas)
        if a==b, continue; end
        if all(F(feas(b),:)>=F(feas(a),:)) && any(F(feas(b),:)>F(feas(a),:))
            dom(a)=true;
            break;
        end
    end
end

idx=feas(~dom);
frontF=F(idx,:);

end

function [Fnd,idx] = nondominated_objective_set(F)
% Return the non-dominated rows of an objective matrix in which every
% objective is already oriented for maximization.
%
% For this simulator:
%   F = [ServiceUtility, EnergyEfficiency, -WorstLatency]

if isempty(F)
    Fnd = [];
    idx = [];
    return;
end

N = size(F,1);
dominated = false(N,1);

for i = 1:N

    if dominated(i)
        continue;
    end

    for j = 1:N

        if i==j
            continue;
        end

        if all(F(j,:) >= F(i,:)) && any(F(j,:) > F(i,:))
            dominated(i) = true;
            break;
        end
    end
end

idx = find(~dominated);
Fnd = F(idx,:);

% Remove duplicate objective points while preserving the first occurrence
% and the associated Monte Carlo metadata.
if ~isempty(Fnd)

    rounded = round(Fnd,10);
    [~,ia] = unique(rounded,'rows','stable');

    idx = idx(ia);
    Fnd = F(idx,:);
end

end

function [Fu,idx] = unique_objective_points(F)
% Remove numerically near-identical objective vectors.
%
% Objective scales differ substantially, so duplicate detection is performed
% after objective-wise normalization.

if isempty(F)
    Fu = [];
    idx = [];
    return;
end

lo = min(F,[],1);
hi = max(F,[],1);

Fn = (F-lo)./max(hi-lo,1e-12);

[~,idx] = uniquetol( ...
    Fn, ...
    1e-6, ...
    'ByRows',true, ...
    'DataScale',1);

idx = sort(idx);
Fu = F(idx,:);

end

function T = unique_pareto_table_rows(T)
% Remove numerically near-identical objective rows while preserving the
% metadata of the first retained occurrence.

if isempty(T)
    return;
end

F = [ ...
    T.ServiceUtility, ...
    T.EnergyEfficiency_bitJ, ...
    T.TailLatency_ms];

[~,idx] = unique_objective_points(F);

T = T(idx,:);

end


%% =========================================================================
%% MOEA/D
%% =========================================================================

function sol = solve_moead(scn,S,p,dim,popSize,generations)

W = generate_reference_directions(3,popSize);
popSize = size(W,1);

K = numel(S.communities);
X = initialize_population(popSize,dim,K,scn.N,p);
[F,V] = evaluate_population(X,scn,S,p);

% ----------------------------------------------------------------------
% Feasible-solution archive
% Store every feasible objective vector when first evaluated so that the
% explored feasible objective space is available independently of the
% final MOEA/D population.
% ----------------------------------------------------------------------
feasibleArchiveF = F(V <= p.feasibility_tolerance,:);
[feasibleEnvelopeF,~] = nondominated_objective_set(feasibleArchiveF);

D = square_distance(W,W);
[~,ord] = sort(D,2,'ascend');
T = min(p.moead_neighbours,popSize);
B = ord(:,1:T);

history = cell(generations,1);
historyBestViolation = zeros(generations,1);
historyFeasibleFraction = zeros(generations,1);

for g=1:generations

    zIdeal = max(F,[],1);
    zNadir = min(F,[],1);
    scale = max(zIdeal-zNadir,1e-9);

    for i=1:popSize

        neigh = B(i,:);
        if numel(neigh)>=2
            rr = neigh(randperm(numel(neigh),2));
        else
            rr = [i i];
        end

        child = X(i,:) + 0.5*(X(rr(1),:)-X(rr(2),:));
        mm = rand(1,dim) < p.mutation_rate;
        child(mm) = child(mm) + p.mutation_sigma*randn(1,sum(mm));
        child = min(max(child,0),1);

        [Fc,Vc] = evaluate_genome(child',scn,S,p);

        % Archive every newly evaluated feasible child, irrespective of
        % whether neighbourhood replacement subsequently accepts it.
        if Vc <= p.feasibility_tolerance
            feasibleArchiveF = [feasibleArchiveF; Fc]; %#ok<AGROW>
            [feasibleEnvelopeF,~] = nondominated_objective_set([ ...
                feasibleEnvelopeF; Fc]);
        end

        zIdeal = max(zIdeal,Fc);
        zNadir = min(zNadir,Fc);
        scale = max(zIdeal-zNadir,1e-9);

        for j=neigh
            replace=false;

            if Vc<=p.feasibility_tolerance && V(j)>p.feasibility_tolerance
                replace=true;
            elseif Vc>p.feasibility_tolerance && V(j)>p.feasibility_tolerance
                replace=Vc<V(j);
            elseif Vc<=p.feasibility_tolerance && V(j)<=p.feasibility_tolerance
                gj = tcheby(F(j,:),W(j,:),zIdeal,scale);
                gc = tcheby(Fc,W(j,:),zIdeal,scale);
                replace=gc<=gj;
            end

            if replace
                X(j,:)=child;
                F(j,:)=Fc;
                V(j)=Vc;
            end
        end
    end

    history{g}=feasible_front(F,V,p.feasibility_tolerance);
    historyBestViolation(g)=min(V);
    historyFeasibleFraction(g)=mean(V <= p.feasibility_tolerance);
end

[trueFrontF,trueFrontIdx]=feasible_front(F,V,p.feasibility_tolerance);
hasFeasibleFinalFront = ~isempty(trueFrontIdx);
if hasFeasibleFinalFront
    frontF = trueFrontF;
    frontIdx = trueFrontIdx;
else
    [~,best]=min(V);
    frontIdx=best;
    frontF=F(best,:);
end

[bestConstraintViolation,bestIdx] = min(V);
[~,~,bestConstraintMetrics] = evaluate_genome(X(bestIdx,:)',scn,S,p);

sol=struct();
sol.X=X;
sol.F=F;
sol.V=V;
sol.FrontF=frontF;
sol.FrontX=X(frontIdx,:);
sol.TrueFrontF=trueFrontF;
sol.TrueFrontX=X(trueFrontIdx,:);
sol.HasFeasibleFinalFront=hasFeasibleFinalFront;
sol.FeasibleArchiveF=feasibleArchiveF;
sol.FeasibleEnvelopeF=feasibleEnvelopeF;
sol.HistoryFronts=history;
sol.HistoryBestViolation=historyBestViolation;
sol.HistoryFeasibleFraction=historyFeasibleFraction;
sol.FeasibleFraction=mean(V <= p.feasibility_tolerance);
sol.BestConstraintViolation=bestConstraintViolation;
sol.BestSINRViolation=bestConstraintMetrics.SINRViolation;
sol.BestRateViolation=bestConstraintMetrics.RateViolation;
sol.BestLatencyViolation=bestConstraintMetrics.LatencyViolation;
sol.BestNumSINRViolations=bestConstraintMetrics.NumSINRViolations;
sol.BestNumRateViolations=bestConstraintMetrics.NumRateViolations;
sol.BestNumLatencyViolations=bestConstraintMetrics.NumLatencyViolations;

end

function g = tcheby(F,w,z,scale)

w=max(w,1e-6);
g=max(w.*abs(z-F)./scale);

end


%% =========================================================================
%% REFERENCE DIRECTIONS / HYPERVOLUME
%% =========================================================================

function R = generate_reference_directions(M,N)

H=1;
while nchoosek(H+M-1,M-1) < N
    H=H+1;
end

R = integer_compositions(H,M)/H;

if size(R,1)>N
    R = maximin_subset(R,N);
end

R = R./max(sqrt(sum(R.^2,2)),eps);

end

function C = integer_compositions(H,M)

if M==1
    C=H;
    return;
end

C=[];
for k=0:H
    tail=integer_compositions(H-k,M-1);
    C=[C; [k*ones(size(tail,1),1) tail]]; %#ok<AGROW>
end

end

function Rsub = maximin_subset(R,N)

if size(R,1)<=N
    Rsub=R;
    return;
end

[~,first]=max(sum((R-mean(R,1)).^2,2));
sel=first;

while numel(sel)<N
    rem=setdiff(1:size(R,1),sel);
    mind=inf(numel(rem),1);
    for i=1:numel(rem)
        d=sqrt(sum((R(sel,:)-R(rem(i),:)).^2,2));
        mind(i)=min(d);
    end
    [~,ix]=max(mind);
    sel(end+1)=rem(ix); %#ok<AGROW>
end

Rsub=R(sel,:);

end

function Fn = normalize_objectives(F)

lo=min(F,[],1);
hi=max(F,[],1);
Fn=(F-lo)./max(hi-lo,1e-12);
Fn=min(max(Fn,0),1);

end

function [assoc,dist] = associate_reference(Fn,R)

N=size(Fn,1);
assoc=zeros(N,1);
dist=zeros(N,1);

for i=1:N
    x=Fn(i,:);
    best=inf; br=1;
    for r=1:size(R,1)
        v=R(r,:);
        proj=(dot(x,v)/max(dot(v,v),eps))*v;
        d=norm(x-proj);
        if d<best
            best=d; br=r;
        end
    end
    assoc(i)=br;
    dist(i)=best;
end

end

function hv = approximate_hypervolume(F,lo,hi,nSamples,seed,varargin)
% Monte-Carlo approximation of the dominated hypervolume.
%
% Every objective in F is already oriented for maximization.
%
% A key detail is the REFERENCE POINT. Using the component-wise minimum
% observed objective directly as the reference point can yield zero volume
% when every Pareto point lies on at least one minimum boundary. Therefore
% the reference point is placed slightly below the worst observed point.

if isempty(F)
    hv = 0;
    return;
end

if isempty(varargin)
    margin = 0.05;
else
    margin = varargin{1};
end

span = max(hi-lo,1e-12);

reference = lo - margin.*span;
upper = hi;

Fn = (F-reference)./max(upper-reference,1e-12);
Fn = min(max(Fn,0),1);

old = rng;
rng(seed,'twister');

Samp = rand(nSamples,size(F,2));

rng(old);

dominated = false(nSamples,1);

for i = 1:size(Fn,1)
    dominated = dominated | all(Samp <= Fn(i,:),2);
end

hv = mean(dominated);

end

function [idx,compromiseScore] = choose_compromise_solution(F)

if size(F,1)==1
    idx=1; compromiseScore=0; return;
end

Fn=normalize_objectives(F);
dist=sqrt(sum((1-Fn).^2,2));
[compromiseScore,idx]=min(dist);

end


%% =========================================================================
%% RIDGE PRIOR, ACK FEEDBACK, EXPLORATION AND CLOSED LOOP
%% =========================================================================

function ridge = train_ridge_prior(p)
% Ridge regression from the four behavioural features (PFR, SR, IF, RR) to the latent
% pair reliability. It is the PRIOR of the discounted Beta reliability model that ACK
% feedback then updates. (Replaces the Random Forest as TFRS's trust model.)

rng(p.random_seed + 102,'twister');

n = p.prior_train_samples;
behaviours = {'honest','selfish','malicious','low_battery_unreliable'};
cumw = cumsum([0.60 0.15 0.15 0.10]);

X = zeros(n,4);
y = zeros(n,1);
for r = 1:n
    b = find(rand <= cumw,1,'first');
    [feat,~,latent] = sample_behaviour_features(behaviours{b},p.feature_noise_scale);
    X(r,:) = feat;
    y(r) = latent;
end

nTest = round(p.prior_test_fraction*n);
idx = randperm(n);
te = idx(1:nTest);
tr = idx(nTest+1:end);

mx = mean(X(tr,:),1);
my = mean(y(tr));
Xc = X(tr,:) - mx;
w = (Xc'*Xc + p.ridge_alpha*eye(4)) \ (Xc'*(y(tr)-my));   % intercept is not penalised
b0 = my - mx*w;

pred = clamp01(X(te,:)*w + b0);
R2 = 1 - sum((y(te)-pred).^2)/max(sum((y(te)-mean(y(te))).^2),eps);

ridge = struct('w',w,'b',b0,'R2',R2);

end

function p = deployment_params(p,N)
% Optional per-N cell size (default: none, one cell for all N).
if isfield(p,'cell_by_N') && ~isempty(p.cell_by_N)
    row = find(p.cell_by_N(:,1)==N,1,'first');
    if ~isempty(row)
        p.cell_size_m = p.cell_by_N(row,2);
    end
end
end

function c = method_config(name,p)
% Configuration of a method or ablation variant in the closed loop.
%   qsource   : 'beta_pooled' (prior + ACK + relay-level pooling), 'beta' (prior + ACK),
%               'prior' (lagged behavioural prior only), 'ones' (no trust screening)
%   feedback  : receives ACK feedback from the relays it actually uses
%   explore   : optimistic Thompson sampling for admission (tolerant devices only)
%   selective : applies the relay-or-direct rule
%   gainMode  : 'class' (TFRS gain p.selective_gain_tfrs) or 'uniform' (p.selective_gain)
%   coop      : cooperative offloading test for delay-tolerant devices
%   objq      : objectives use effective rate q*R and ARQ delay D/q
%   shareTrust: baselines read the shared estimate through scn.trust
c = struct('structMethod','TFRS','th',p.tfrs_threshold,'qsource','beta_pooled', ...
           'feedback',true,'explore',true,'selective',true,'gainMode','class', ...
           'coop',true,'objq',true,'shareTrust',false,'prior',lower(p.prior_model));

switch upper(name)
    case {'TFRS','TFRS_FULL'}
        % defaults
    case 'TFRS_RIDGE_PRIOR'                       % TFRS with the ridge prior
        c.prior = 'ridge';
    case 'TFRS_RF_PRIOR'                          % TFRS with the Random-Forest prior
        c.prior = 'rf';
    case 'TFRS_NO_FEEDBACK'
        c.qsource = 'prior'; c.feedback = false; c.explore = false;
    case 'TFRS_NO_POOLING'
        c.qsource = 'beta';
    case 'TFRS_NO_EXPLORE'
        c.explore = false;
    case 'TFRS_NO_COOP'
        c.coop = false; c.gainMode = 'uniform';     % self-interested rule only
    case 'TFRS_NO_SELECTIVE'
        c.selective = false; c.coop = false;
    case 'TFRS_NO_TRUST'
        c.structMethod = 'TFRS_NO_TRUST'; c.qsource = 'ones'; c.feedback = false;
        c.explore = false; c.objq = false;
    case 'TFRS_TRUST_WEIGHT'
        % Trust as a weight (revision): the admission gate is removed (threshold 0),
        % so every capable relay in range is admissible. Everything else is TFRS:
        % same communities, MOEA/D, ACK feedback, pooling, trust-weighted objectives
        % (q*R and D/q), and relay-or-direct rule with q. Exploration has no role
        % without a gate.
        c.th = 0; c.explore = false;
    case 'CAO_SOCIAL'
        % Shared lagged behavioural prior, relay-or-direct rule with uniform gain
        c.structMethod = upper(name); c.qsource = 'prior'; c.feedback = false;
        c.explore = false; c.gainMode = 'uniform'; c.coop = false; c.objq = false;
        c.shareTrust = true; c.selective = p.baselines_use_selective_rule;
    case 'MILITANO_COALITION'
        % The source paper updates reputation -> plain Beta ACK updates
        c.structMethod = 'MILITANO_COALITION'; c.qsource = 'beta'; c.feedback = true;
        c.explore = false; c.gainMode = 'uniform'; c.coop = false; c.objq = false;
        c.shareTrust = true; c.selective = p.baselines_use_selective_rule;
    otherwise
        error('Unknown method/variant: %s',name);
end

end

function [q,alpha,beta] = epoch_estimate(c,st,q0,p)
% Posterior reliability of every directed pair (j,i): Beta(alpha,beta) with
%   alpha = kappa*m0 + a_ji,   beta = kappa*(1-m0) + b_ji,   q = alpha/(alpha+beta),
% a_ji, b_ji = discounted ACK successes/failures of the pair.
% Hierarchical pooling ('beta_pooled'): the prior mean m0 of pair (j,i) is shifted
% towards relay i's ACK record with OTHER devices,
%   m0 = (1-w_i)*q0 + w_i*r_i,  r_i = (A_i+1)/(n_i+2),  w_i = lambda*n_i/(n_i+kappa),
% n_i = A_i + B_i, so an untried pair inherits what relay i has shown; w_i <= lambda.
N = size(q0,1);
alpha = []; beta = [];
switch c.qsource
    case {'beta','beta_pooled'}
        m0 = q0;
        if strcmp(c.qsource,'beta_pooled')
            A = repmat(sum(st.a,1),N,1) - st.a;
            B = repmat(sum(st.b,1),N,1) - st.b;
            n = A + B;
            w = p.pool_lambda*n./(n + p.beta_kappa);
            m0 = (1-w).*q0 + w.*(A+1)./(n+2);
        end
        alpha = p.beta_kappa*m0 + st.a;
        beta = p.beta_kappa*(1-m0) + st.b;
        q = alpha./max(alpha+beta,eps);
    case 'prior'
        q = q0;
    case 'ones'
        q = ones(N);
    otherwise
        error('Unknown qsource: %s',c.qsource);
end
q(1:N+1:end) = 0;
end

function [qAdmit,nExplored] = explore_admission(q,alpha,beta,scn,p,seed,recentRate)
% Safe optimistic Thompson sampling for ADMISSION.
% Delay-tolerant devices j may admit relay i if a posterior sample exceeds the
% threshold, provided the posterior mean q(j,i) >= q_safe. Other pairs use the mean.
% If p.explore_suspend_on_failure, relays whose ACK success rate in the previous
% epoch was below the admission threshold are not explored (recentRate: N x 1, NaN =
% relay not used in the previous epoch).
if nargin < 7, recentRate = []; end
N = size(q,1);
qAdmit = q;
nExplored = 0;
if isempty(alpha), return; end
old = rng;
rng(seed,'twister');
x = randg(max(alpha,1e-6));
y = randg(max(beta,1e-6));
rng(old);
samp = x./max(x+y,eps);
tolerant = scn.devices.latency_req_ms(:) >= p.explore_min_latency_ms;
mask = repmat(tolerant,1,N) & (q >= p.q_safe);
mask(1:N+1:end) = false;
if p.explore_suspend_on_failure && ~isempty(recentRate)
    suspended = recentRate(:) < p.tfrs_threshold;      % NaN -> false
    mask(:,suspended) = false;
end
qAdmit(mask) = max(q(mask),samp(mask));        % exploration only widens admission
nExplored = nnz(mask & qAdmit >= p.tfrs_threshold & q < p.tfrs_threshold);
end

function g = class_gain_vector(scn,p,mode)
% Per-device self-interested relay-or-direct gain.
N = scn.N;
if strcmpi(mode,'uniform')
    g = p.selective_gain*ones(N,1);
else
    g = p.selective_gain_tfrs*ones(N,1);
end
end

function [drifted,noise] = drift_plan(scn0,p,mc)
% Which honest devices change behaviour at the change epoch (same for every method).
rng(777 + mc,'twister');
N = scn0.N;
honest = find(strcmp(scn0.devices.behaviour,'honest'));
nd = floor(p.drift_fraction*numel(honest));
pr = honest(randperm(numel(honest)));
drifted = pr(1:nd);
noise = randn(N,nd);
end

function F = features_from_latent(L,ns)
% Behavioural features generated from a given latent reliability (same model as
% sample_behaviour_features, noise scale ns), so a behaviour change reaches the features.
sz = size(L); F = zeros([sz 4]);
F(:,:,1) = clamp01(L + ns*0.08*randn(sz));
F(:,:,2) = clamp01(0.96*L + ns*0.09*randn(sz));
F(:,:,3) = clamp01(0.48 + ns*0.16*randn(sz) + 0.10*(L-0.5));
F(:,:,4) = clamp01(0.93*L + ns*0.10*randn(sz));
end

function auc = fast_auc(y,s)
% Mann-Whitney ROC-AUC; 0.5 when one class is absent.
y = logical(y(:)); s = s(:);
nP = sum(y); nN = sum(~y);
if nP==0 || nN==0, auc = NaN; return; end
r = average_tied_ranks(s);
auc = (sum(r(y)) - nP*(nP+1)/2)/(nP*nN);
end

function res = run_closed_loop(scn0,methods,p,mc,pop,gens,tag)
% Closed loop for one scenario and a list of methods/variants.
% Each epoch: estimate -> (exploration) -> admission -> communities -> MOO
%             -> relay-or-direct -> realised metrics (true behaviour)
%             -> ACK feedback (methods with cfg.feedback).
% Behaviour change: at p.drift_epoch a share of honest (altruistic) devices becomes compromised.
% Their behavioural features move to the new behaviour over p.feature_window epochs,
% so the behavioural prior of EVERY method also adapts, with a lag.
% res{m}{r+1} holds the results of epoch r (0-based) of method m.

N = scn0.N;
nM = numel(methods);
E = p.n_epochs;
res = cell(nM,1);
cfg = cell(nM,1);
st = cell(nM,1);
for m = 1:nM
    res{m} = cell(E,1);
    cfg{m} = method_config(methods{m},p);
    st{m} = struct('a',zeros(N),'b',zeros(N),'recent',nan(N,1));
end

lat = scn0.trueReliabilityProb;
[drifted,noise] = drift_plan(scn0,p,mc);
priorTypes = unique(cellfun(@(z) z.prior,cfg,'UniformOutput',false));
featPre = scn0.features;
featPost = featPre;

offdiag = ~eye(N);
physicalMask = (scn0.D <= p.PC5_range_m) & offdiag & repmat(scn0.capable(:).',N,1);

for r = 0:E-1

    if r == p.drift_epoch && ~isempty(drifted)
        lat(:,drifted) = clamp01(p.drift_mu + 0.10*noise);
        lat(1:N+1:end) = 0;
        old = rng;
        rng(888 + mc,'twister');
        featPost(:,drifted,:) = features_from_latent(lat(:,drifted),p.feature_noise_scale);
        rng(old);
    end
    w = 0;                                                               % Feature lag
    if r >= p.drift_epoch
        w = min(1,(r - p.drift_epoch + 1)/p.feature_window);
    end
    feat = (1-w)*featPre + w*featPost;
    Xf = reshape(feat,[],4);
    priorByModel = struct();
    for kp = 1:numel(priorTypes)
        pq = reshape(prior_predict(scn0.priorModels,Xf,priorTypes{kp}),N,N);
        pq(1:N+1:end) = 0;
        priorByModel.(priorTypes{kp}) = pq;
    end
    priorNow = priorByModel.(lower(p.prior_model));

    cur = scn0;
    cur.trueReliabilityProb = lat;
    cur.trueReliable = lat >= 0.75;
    cur.priorQ = priorNow;

    runs = cell(nM,1);
    for m = 1:nM
        c = cfg{m};
        pm = p;
        pm.adaptive = c.selective;
        pm.obj_use_q = c.objq;
        pm.gain_vec = class_gain_vector(cur,p,c.gainMode);
        pm.coop_rule = c.coop;

        scnM = cur;
        [q,alpha,beta] = epoch_estimate(c,st{m},priorByModel.(cfg{m}.prior),p);
        scnM.qEst = q;
        nExplored = 0;
        scnM.qAdmit = [];
        if c.explore
            [scnM.qAdmit,nExplored] = explore_admission(q,alpha,beta,cur,p, ...
                p.random_seed + 400000 + 1000*mc + 10*r + m + tag,st{m}.recent);
        end
        if c.shareTrust
            scnM.trust = q;                                              % Shared input
        end

        tic;
        S = build_framework_structure(scnM,c.structMethod,pm,c.th);
        buildTime = toc;

        rng(p.random_seed + 100000 + 1000*mc + 10*r + m + tag,'twister');
        tic;
        sol = solve_moo(scnM,S,pm,p.main_solver,pop,gens);
        runtime = toc;

        trustAUC = NaN;
        falseExcl = NaN;
        if nnz(physicalMask) > 0
            trustAUC = fast_auc(cur.trueReliable(physicalMask),q(physicalMask));
            relMask = physicalMask & cur.trueReliable;
            if nnz(relMask) > 0                          % reliable pairs scored below Gamma
                falseExcl = mean(q(relMask) < p.tfrs_threshold);
            end
        end

        runs{m} = struct('S',S,'sol',sol,'scn',scnM,'pm',pm, ...
            'buildTime',buildTime,'runtime',runtime,'nExplored',nExplored, ...
            'trustAUC',trustAUC,'falseExcl',falseExcl);
    end

    % common hypervolume box across methods for this epoch (feasible fronts only).
    % With p.hv_box_methods, only those methods set the box, so adding an extra
    % method does not change the hypervolume of the others.
    boxSet = true(nM,1);
    if isfield(p,'hv_box_methods') && ~isempty(p.hv_box_methods)
        boxSet = ismember(methods(:),p.hv_box_methods);
        if ~any(boxSet), boxSet = true(nM,1); end
    end
    hvPool = [];
    for m = find(boxSet(:))'
        [tmp,~] = feasible_front(runs{m}.sol.F,runs{m}.sol.V,p.feasibility_tolerance);
        hvPool = [hvPool; tmp]; %#ok<AGROW>
    end
    if isempty(hvPool)
        % None of the box methods is feasible in this epoch (their hypervolume is 0
        % anyway), so the box comes from the methods that are feasible.
        for m = find(~boxSet(:))'
            [tmp,~] = feasible_front(runs{m}.sol.F,runs{m}.sol.V,p.feasibility_tolerance);
            hvPool = [hvPool; tmp]; %#ok<AGROW>
        end
    end
    lo = []; hi = [];
    if ~isempty(hvPool)
        lo = min(hvPool,[],1);
        hi = max(hvPool,[],1);
    end

    for m = 1:nM
        R = runs{m};

        [trueFrontF,trueIdx] = feasible_front(R.sol.F,R.sol.V,p.feasibility_tolerance);
        if ~isempty(trueFrontF)
            analysisF = trueFrontF;
            analysisX = R.sol.X(trueIdx,:);
            hv = approximate_hypervolume(trueFrontF,lo,hi,p.hv_samples, ...
                p.random_seed+mc*100+r*10+m,p.hv_reference_margin);
            [uf,~] = unique_objective_points(trueFrontF);
            uniqueSize = size(uf,1);
        else
            analysisF = R.sol.FrontF;
            analysisX = R.sol.FrontX;
            hv = 0;
            uniqueSize = 0;
        end

        [kidx,~] = choose_compromise_solution(analysisF);
        z = analysisX(kidx,:)';
        d = decode_genome(z,R.scn,R.S,R.pm);
        met = evaluate_realised(d,R.scn,R.S,R.pm);
        met = finalize_delivery_metric(met,p,p.random_seed+50000+1000*mc+10*r+m+tag);

        % Relayed devices served over an edge admitted only by exploration
        relayOf = met.RelayOf(:);
        relayed = find(relayOf ~= (1:N)');
        exploredUsed = 0;
        if ~isempty(relayed) && ~isempty(R.scn.qAdmit)
            li = sub2ind([N N],relayed,relayOf(relayed));
            exploredUsed = sum(R.scn.qEst(li) < p.tfrs_threshold & ...
                R.scn.qAdmit(li) >= p.tfrs_threshold);
        end

        info = struct();
        info.met = met;
        info.hv = hv;
        info.trueParetoSize = size(trueFrontF,1);
        info.uniqueParetoSize = uniqueSize;
        info.feasFrac = R.sol.FeasibleFraction;
        info.hasFeas = ~isempty(trueFrontF);
        info.runtime = R.runtime;
        info.buildTime = R.buildTime;
        info.physicalEdges = nnz(physicalMask);
        info.admissibleEdges = nnz(R.S.associationMask);
        info.coverage = R.S.coverage;
        info.numCommunities = R.S.numCommunities;
        info.meanCommunitySize = mean(cellfun(@numel,R.S.communities));
        info.decisionDimension = N + R.S.numCommunities;
        info.numRelayed = numel(relayed);
        info.trustAUC = R.trustAUC;
        info.falseExcl = R.falseExcl;
        info.exploredAdmissions = R.nExplored;
        info.exploredUsed = exploredUsed;
        info.sol = [];
        if r == E-1
            info.sol = R.sol;
        end
        [info.qBlock,info.rBlock] = collect_service_and_relay_statistics( ...
            N,mc,methods{m},met,R.scn,R.S,p);
        res{m}{r+1} = info;

        % ---- ACK feedback from the relays actually used ------------------------
        if cfg{m}.feedback
            a = p.beta_gamma*st{m}.a;
            b = p.beta_gamma*st{m}.b;
            if ~isempty(relayed)
                rng(p.random_seed + 300000 + 1000*mc + 10*r + m + tag,'twister');
                li = sub2ind([N N],relayed,relayOf(relayed));
                pt = lat(li);
                if p.ack_extra_loss > 0
                    % Packets lost although the relay forwarded them: half of the mean
                    % loss is spread evenly, half grows with the relay's load.
                    nServed = accumarray(relayOf(relayed),1,[N 1]);
                    nr = nServed(relayOf(relayed));
                    lossPair = min(p.ack_loss_max, ...
                        p.ack_extra_loss*(0.5 + 0.5*nr/mean(nServed(nServed>0))));
                    pt = pt(:).*(1 - lossPair(:));
                end
                kk = sum(rand(p.ack_packets,numel(relayed)) < pt(:)',1)';
                a(li) = a(li) + kk;
                b(li) = b(li) + (p.ack_packets - kk);
            end
            % Per-relay ACK success rate observed in this epoch
            recent = nan(N,1);
            if ~isempty(relayed)
                hs = relayOf(relayed);
                succ = accumarray(hs,kk,[N 1]);
                tot = accumarray(hs,p.ack_packets,[N 1]);
                used = tot > 0;
                recent(used) = succ(used)./tot(used);
            end
            st{m}.a = a;
            st{m}.b = b;
            st{m}.recent = recent;
        end
    end
end

end

function ev = aggregate_epochs(resM,p)
% Post-change mean INCLUDES the change epoch (r = drift_epoch ... n_epochs-1);
% pre-change means (r < drift_epoch) are reported separately.
E = p.n_epochs;
idx = (p.drift_epoch+1):E;
pre = 1:p.drift_epoch;
f = @(g) mean(cellfun(g,resM(idx)),'omitnan');
fpre = @(g) mean(cellfun(g,resM(pre)),'omitnan');
ev = struct();
ev.DSR = f(@(x) x.met.DSR);
ev.UAR = f(@(x) x.met.UAR);
ev.URF = f(@(x) x.met.UnreliableRelayedFraction);
ev.Offload = f(@(x) x.met.OffloadRatio);
ev.UuLinks = f(@(x) x.met.UuLinks);
ev.UuLoad = f(@(x) x.met.UuLoad);
ev.Outage = f(@(x) x.met.OutageFraction);
ev.TrustAUC = f(@(x) x.trustAUC);
ev.Explored = f(@(x) x.exploredUsed);
ev.AC = f(@(x) x.met.AC);
ev.JQS = f(@(x) x.met.JointQoSSatisfaction);
ev.Rate = f(@(x) x.met.RateSatisfaction);
ev.LatSat = f(@(x) x.met.LatencySatisfaction);
ev.SINR = f(@(x) x.met.SINRSatisfaction);
ev.U = f(@(x) x.met.ServiceUtility);
ev.EE = f(@(x) x.met.EnergyEfficiency_bitJ);
ev.life = f(@(x) x.met.SelectedRelayLifetime_h);
ev.lat = f(@(x) x.met.TailLatency_ms);
ev.runtime = f(@(x) x.runtime);
ev.hv = f(@(x) x.hv);
ev.paretoSize = f(@(x) x.trueParetoSize);
ev.uniqueParetoSize = f(@(x) x.uniqueParetoSize);
ev.feasFrac = f(@(x) x.feasFrac);
ev.feasFinal = f(@(x) double(x.hasFeas));
ev.DSRpre = fpre(@(x) x.met.DSR);
ev.URFpre = fpre(@(x) x.met.UnreliableRelayedFraction);
ev.Offloadpre = fpre(@(x) x.met.OffloadRatio);
% revision metrics
ev.UuLoadRetx = f(@(x) x.met.UuLoadRetx);
ev.EffOutage = f(@(x) x.met.EffOutageFraction);
ev.EffV = f(@(x) x.met.EffConstraintViolation);
ev.V = f(@(x) x.met.ConstraintViolation);
ev.FalseExcl = f(@(x) x.falseExcl);
end

function out = average_blocks(blocks,firstNumCol)
% Element-wise mean over epochs of a list of equally shaped cell rows/blocks.
out = blocks{1};
nB = numel(blocks);
for r = 1:size(out,1)
    for c = firstNumCol:size(out,2)
        v = zeros(nB,1);
        for b = 1:nB
            v(b) = blocks{b}{r,c};
        end
        v = v(isfinite(v));
        if isempty(v)
            out{r,c} = NaN;
        else
            out{r,c} = mean(v);
        end
    end
end
end

function row = sweep_row(ev)
% Common metric columns of the sweep / robustness / ablation tables.
row = {ev.DSR,ev.UAR,ev.URF,ev.Offload,ev.UuLoad,ev.Outage,ev.TrustAUC,ev.AC,ev.JQS, ...
    ev.U,ev.EE,ev.life,ev.lat,ev.runtime,ev.DSRpre,ev.URFpre, ...
    ev.UuLoadRetx,ev.EffOutage,ev.EffV,ev.V,ev.FalseExcl};
end

function names = sweep_metric_names()
names = {'DSR','UAR','URF','OffloadRatio','UuLoad','OutageFraction','TrustAUC','AC', ...
    'JointQoSSatisfaction','ServiceUtility','EnergyEfficiency_bitJ', ...
    'SelectedRelayLifetime_h','TailLatency_ms','Runtime_s', ...
    'DSR_PreChange','URF_PreChange', ...
    'UuLoadRetx','EffOutageFraction','EffConstraintViolation', ...
    'ConstraintViolation','FalseExclusion'};
end


%% =========================================================================
%%  REAL UNSW-IoTraffic PAIR-WINDOW DATASET (load, find or build)
%%  The builder functions (prefix unsw_) turn the raw flow files into daily
%%  pair windows with next-day reliability labels.
%% =========================================================================
function D = load_real_pair_dataset(p)
% Returns a table with WindowStart (datetime), PRR, ISR, IF, RR, FutureReliable,
% or an empty table if no real data can be found or built. Cached per MATLAB session.
persistent cache
if ~isempty(cache), D = cache; return; end
D = table();
need = {'WindowStart','PRR','ISR','IF','RR','FutureReliable'};

src = '';
if isfile(p.unsw_pair_csv)
    src = p.unsw_pair_csv;
elseif p.unsw_search_previous_outputs
    d = dir(fullfile(pwd,'UNSW_IoTraffic_TFRS_RF_Validation_*','real_rf_pair_window_dataset.csv'));
    if ~isempty(d)
        [~,k] = max([d.datenum]);
        src = fullfile(d(k).folder,d(k).name);
    end
end

if ~isempty(src)
    fprintf('      Real UNSW data: loading %s\n',src);
    D = readtable(src);
elseif isfolder(p.unsw_dataset_root)
    fprintf('      Real UNSW data: building pair-window dataset from %s ...\n',p.unsw_dataset_root);
    D = build_real_pair_dataset(p);
    if ~isempty(D)
        writetable(D,p.unsw_pair_csv);
        fprintf('      Real UNSW data: %d samples cached to %s\n',height(D),p.unsw_pair_csv);
    end
else
    fprintf(['      Real UNSW data not found: no %s, no earlier validation output, and no ' ...
        'flows folder %s\n'],p.unsw_pair_csv,p.unsw_dataset_root);
    return;
end

if isempty(D) || ~all(ismember(need,D.Properties.VariableNames))
    warning('Real UNSW dataset lacks the required columns (%s).',strjoin(need,', '));
    D = table();
    return;
end
if ~isdatetime(D.WindowStart)
    D.WindowStart = unsw_parse_datetime(D.WindowStart);
end
if ~isempty(D.WindowStart.TimeZone), D.WindowStart.TimeZone = ''; end
D = D(~isnat(D.WindowStart),:);
D.FutureReliable = logical(D.FutureReliable);
cache = D;
end

function dt = unsw_parse_datetime(x)
sx = strtrim(string(x));
fmts = {'yyyy-MM-dd HH:mm:ss.SSSSSS','yyyy-MM-dd HH:mm:ss.SSS','yyyy-MM-dd HH:mm:ss', ...
    'dd-MMM-yyyy HH:mm:ss','yyyy-MM-dd'};
dt = NaT(size(sx));
for k = 1:numel(fmts)
    bad = isnat(dt);
    if ~any(bad), break; end
    try
        dt(bad) = datetime(sx(bad),'InputFormat',fmts{k});
    catch
    end
end
bad = isnat(dt);
if any(bad)
    try, dt(bad) = datetime(sx(bad)); catch, end
end
end

function D = build_real_pair_dataset(p)
% Steps: discover flow files, index protocol responses, aggregate daily pair windows,
% re-aggregate across files, and label next-day reliability.
cfg = struct();
cfg.dataset_root = p.unsw_dataset_root;
cfg.quick_debug = isfinite(p.unsw_max_rows_per_file);
cfg.debug_max_rows_per_file = p.unsw_max_rows_per_file;
cfg.window_hours = p.unsw_window_hours;
cfg.min_current_flows = p.unsw_min_current_flows;
cfg.min_future_flows = p.unsw_min_future_flows;
cfg.future_success_threshold = p.unsw_future_success_threshold;
cfg.if_scale_quantile = p.unsw_if_scale_quantile;
cfg.use_protocol_response_files = p.unsw_use_protocol_response_files;
cfg.drop_missing_mac = false;
cfg.endpoint_id_mode = p.unsw_endpoint_id_mode;

D = table();
files = unsw_discover_flow_files(cfg);
if isempty(files)
    warning('No *_flows.csv files found under %s.',cfg.dataset_root);
    return;
end
fprintf('      %d flow files found\n',numel(files));
responseIndex = [];
responseMode = 'flow_bidirectionality_proxy';
if cfg.use_protocol_response_files
    responseIndex = unsw_build_protocol_response_index(cfg);
    if ~isempty(responseIndex), responseMode = 'protocol_response_match'; end
end
W = unsw_aggregate_flow_files(files,responseIndex,responseMode,cfg);
if isempty(W), return; end
D = unsw_build_temporal_dataset(W,cfg);
if ~isempty(D)
    fprintf('      real samples: %d (reliable %.1f%%)\n',height(D),100*mean(D.FutureReliable));
end
end

function files = unsw_discover_flow_files(cfg)

% Accept any of these layouts:
%   <root>/*_flows.csv
%   <root>/flows/*_flows.csv
%   <root>/flows/flows/*_flows.csv
%   <root>/**/_flows.csv
%
% This is intentionally tolerant because the Dryad archive may be extracted
% with an additional top-level "flows" directory.

candidates = {};

d0 = dir(fullfile(cfg.dataset_root,'*_flows.csv'));
for i=1:numel(d0)
    candidates{end+1,1} = fullfile(d0(i).folder,d0(i).name); %#ok<AGROW>
end

d1 = dir(fullfile(cfg.dataset_root,'flows','*_flows.csv'));
for i=1:numel(d1)
    candidates{end+1,1} = fullfile(d1(i).folder,d1(i).name); %#ok<AGROW>
end

d2 = dir(fullfile(cfg.dataset_root,'**','*_flows.csv'));
for i=1:numel(d2)
    candidates{end+1,1} = fullfile(d2(i).folder,d2(i).name); %#ok<AGROW>
end

if isempty(candidates)
    files = {};
else
    files = unique(candidates,'stable');
    files = sort(files);
end

end

function idx = unsw_build_protocol_response_index(cfg)
% Robustly discover protocol-response CSVs regardless of archive nesting.
%
% Supported examples:
%   <root>\protocols\parameters\<device>\responses\*.csv
%   <root>\protocols\parameters\<device>\response\*.csv
%   <root>\protocols\protocols\parameters\<device>\response\*.csv
%
% cfg.dataset_root may also point directly at the "flows" folder. We search
% its parent and grandparent recursively.

searchRoots = unique({ ...
    cfg.dataset_root, ...
    fileparts(cfg.dataset_root), ...
    fileparts(fileparts(cfg.dataset_root))}, 'stable');

responseDirs = {};

for rr = 1:numel(searchRoots)
    root = searchRoots{rr};
    if isempty(root) || ~isfolder(root)
        continue;
    end

    % MATLAB recursive directory search.  We inspect directory names rather
    % than assuming "response" versus "responses".
    d = dir(fullfile(root,'**','*'));

    for k = 1:numel(d)
        if ~d(k).isdir
            continue;
        end

        nm = lower(string(d(k).name));
        if nm=="response" || nm=="responses"
            responseDirs{end+1,1} = fullfile(d(k).folder,d(k).name); %#ok<AGROW>
        end
    end
end

if isempty(responseDirs)
    fprintf('       protocol response directories found: 0\n');
    idx = [];
    return;
end

responseDirs = unique(responseDirs,'stable');
fprintf('       protocol response directories found: %d\n',numel(responseDirs));

% Use a map for exact flow-key membership.
idx = containers.Map('KeyType','char','ValueType','logical');

filesRead = 0;
rowsIndexed = 0;
filesSkippedSchema = 0;

needed = ["srcMac","dstMac","ethType","srcIp","dstIp", ...
          "ipProto","srcPort","dstPort","flowSeqNum"];

for d = 1:numel(responseDirs)

    % Do not depend on filename capitalization or exact "Attributes" spelling.
    csvs = dir(fullfile(responseDirs{d},'*.csv'));

    for f = 1:numel(csvs)

        filename = fullfile(csvs(f).folder,csvs(f).name);

        try
            opts = detectImportOptions(filename,'VariableNamingRule','preserve');
            vars = string(opts.VariableNames);

            % The official UNSW schema states that these flow-identification
            % fields are shared between the flow metadata and protocol files.
            if ~all(ismember(needed,vars))
                filesSkippedSchema = filesSkippedSchema + 1;
                continue;
            end

            opts.SelectedVariableNames = cellstr(needed);
            T = readtable(filename,opts);

            if cfg.quick_debug && height(T)>cfg.debug_max_rows_per_file
                T = T(1:cfg.debug_max_rows_per_file,:);
            end

            if isempty(T)
                continue;
            end

            keys = unsw_make_join_keys(T);

            for k = 1:numel(keys)
                if ~isempty(keys{k})
                    idx(keys{k}) = true;
                end
            end

            filesRead = filesRead + 1;
            rowsIndexed = rowsIndexed + height(T);

        catch ME
            warning('Could not index protocol response file %s: %s', ...
                filename,ME.message);
        end
    end
end

fprintf('       protocol response CSVs indexed: %d\n',filesRead);
fprintf('       protocol response rows indexed: %d\n',rowsIndexed);

if filesSkippedSchema>0
    fprintf('       response CSVs skipped for incompatible schema: %d\n', ...
        filesSkippedSchema);
end

if idx.Count==0
    idx = [];
else
    fprintf('       unique protocol response keys: %d\n',idx.Count);
end

end

function keys = unsw_make_join_keys(T)
% Construct the official UNSW-IoTraffic flow identifier:
% (srcMac,dstMac,ethType,srcIp,dstIp,ipProto,srcPort,dstPort,flowSeqNum)
%
% Empty MAC values are allowed. They are part of the released flow records
% for several devices, and the same fields are retained in protocol records.

n = height(T);
keys = cell(n,1);

fields = {'srcMac','dstMac','ethType','srcIp','dstIp', ...
          'ipProto','srcPort','dstPort','flowSeqNum'};

for r=1:n
    parts = cell(1,numel(fields));

    for k=1:numel(fields)
        parts{k} = unsw_scalar_to_key(T.(fields{k})(r,:));
    end

    keys{r} = strjoin(parts,'|');
end

end

function s = unsw_scalar_to_key(v)

if iscell(v)
    v = v{1};
end

if ismissing(v)
    s = '';
    return;
end

if isnumeric(v) || islogical(v)
    if isempty(v) || any(isnan(double(v)))
        s = '';
    else
        % %.15g prevents superficial integer/decimal formatting differences.
        s = sprintf('%.15g',double(v(1)));
    end
elseif isstring(v) || iscategorical(v)
    s = char(string(v));
elseif ischar(v)
    s = v;
else
    s = char(string(v));
end

s = lower(strtrim(s));

if strcmp(s,'<missing>') || strcmp(s,'nan') || strcmp(s,'null')
    s = '';
end

end

function all_windows = unsw_aggregate_flow_files(flow_files,response_index,response_mode,cfg)

chunks = cell(numel(flow_files),1);

for f=1:numel(flow_files)

    fprintf('  [%d/%d] %s\n',f,numel(flow_files),flow_files{f});

    try
        chunks{f} = unsw_aggregate_one_flow_file( ...
            flow_files{f},response_index,response_mode,cfg);
    catch ME
        warning('Skipping %s: %s',flow_files{f},ME.message);
        chunks{f} = table();
    end
end

nonempty = ~cellfun(@isempty,chunks);
chunks = chunks(nonempty);

if isempty(chunks)
    all_windows = table();
    return;
end

all_windows = vertcat(chunks{:});
all_windows = unsw_reaggregate_pair_windows(all_windows,cfg);

raw_if = log1p(all_windows.FlowCount);
scale = quantile_local(raw_if,cfg.if_scale_quantile);
if scale<=0, scale=max(raw_if); end
if scale<=0, scale=1; end

all_windows.IF = min(1,raw_if/scale);

end

function W = unsw_aggregate_one_flow_file(filename,response_index,response_mode,cfg)

opts = detectImportOptions(filename,'VariableNamingRule','preserve');

wanted = {'time','srcMac','dstMac','srcNumPackets','dstNumPackets', ...
    'flowDuration','srcAvgInterarrivalTime','dstAvgInterarrivalTime', ...
    'avgInterarrivalTime','protocol','ethType','srcIp','dstIp','ipProto', ...
    'srcPort','dstPort','flowSeqNum'};

available = intersect(wanted,opts.VariableNames,'stable');
opts.SelectedVariableNames = available;

T = readtable(filename,opts);

if cfg.quick_debug && height(T)>cfg.debug_max_rows_per_file
    T = T(1:cfg.debug_max_rows_per_file,:);
end

T = unsw_standardize_flow_types(T);

% Endpoint diagnostics are useful because the public flow release often
% contains empty MAC columns even though IP addresses are present.
if ismember('srcMac',T.Properties.VariableNames)
    sm = string(T.srcMac);
    dm = string(T.dstMac);
    macUsable = mean(strlength(sm)>0 & strlength(dm)>0 & ...
        lower(sm)~="null" & lower(dm)~="null");
else
    macUsable = 0;
end
if ismember('srcIp',T.Properties.VariableNames)
    si = string(T.srcIp);
    di = string(T.dstIp);
    ipUsable = mean(strlength(si)>0 & strlength(di)>0 & ...
        lower(si)~="null" & lower(di)~="null");
else
    ipUsable = 0;
end
fprintf('       usable endpoint rows: MAC %.1f%%, IP %.1f%%\n', ...
    100*macUsable,100*ipUsable);

% ---------------------------------------------------------------------
% Build endpoint identifiers.
% Several UNSW-IoTraffic flow files contain srcMac/dstMac columns that are
% entirely empty.  In that case, use IP addresses rather than deleting the
% observations.
% ---------------------------------------------------------------------
[T.SrcEndpoint,T.DstEndpoint,idModeUsed] = unsw_choose_endpoint_ids(T,cfg);

good = strlength(T.SrcEndpoint)>0 & strlength(T.DstEndpoint)>0 & ...
       lower(T.SrcEndpoint)~="null" & lower(T.DstEndpoint)~="null" & ...
       lower(T.SrcEndpoint)~="<missing>" & lower(T.DstEndpoint)~="<missing>";

T = T(good,:);

if isempty(T)
    warning('No rows with usable MAC or IP endpoint identifiers in %s.',filename);
    W = table();
    return;
end

fprintf('       endpoint identifiers: %s\n',idModeUsed);

t = unsw_convert_time(T.time);

validTime = ~isnat(t);
fprintf('       usable timestamps: %.1f%%\n',100*mean(validTime));

if ~any(validTime)
    error(['All timestamps in %s are NaT after parsing. ' ...
           'Example raw timestamp: %s'],filename,string(T.time(1)));
end

% Remove only rows whose timestamp genuinely cannot be parsed.
T = T(validTime,:);
t = t(validTime);

% Windowing using elapsed hours from the first observed timestamp.
anchor = dateshift(min(t),'start','day');
winIndex = floor(hours(t-anchor)/cfg.window_hours);
T.WindowStart = anchor + hours(winIndex*cfg.window_hours);

T.PairKey = T.SrcEndpoint + "->" + T.DstEndpoint;

T.Initiated = T.srcNumPackets > 0;
T.BidirectionalSuccess = T.srcNumPackets > 0 & T.dstNumPackets > 0;

T.ProtocolResponse = false(height(T),1);

if strcmp(response_mode,'protocol_response_match') && ~isempty(response_index)

    needed = {'srcMac','dstMac','ethType','srcIp','dstIp', ...
              'ipProto','srcPort','dstPort','flowSeqNum'};

    if all(ismember(needed,T.Properties.VariableNames))
        keys = unsw_make_join_keys(T);
        for r=1:numel(keys)
            T.ProtocolResponse(r) = isKey(response_index,keys{r});
        end

        fprintf('       matched protocol responses: %d / %d flows (%.2f%%)\n', ...
            sum(T.ProtocolResponse),height(T), ...
            100*mean(T.ProtocolResponse));
    else
        fprintf('       protocol matching skipped: flow-key columns missing\n');
    end
end

[G,pair,win] = findgroups(T.PairKey,T.WindowStart);

sumSrc = splitapply(@sum,T.srcNumPackets,G);
sumDst = splitapply(@sum,T.dstNumPackets,G);
flowCount = splitapply(@numel,T.srcNumPackets,G);
successFlows = splitapply(@sum,double(T.BidirectionalSuccess),G);
initiatedFlows = splitapply(@sum,double(T.Initiated),G);
protocolResponses = splitapply(@sum,double(T.ProtocolResponse),G);

PRR = min(1,sumDst./max(sumSrc,1));
ISR = successFlows./max(initiatedFlows,1);

if strcmp(response_mode,'protocol_response_match')
    RR = protocolResponses./max(flowCount,1);
else
    RR = ISR;
end

W = table(pair,win,flowCount,sumSrc,sumDst,successFlows,initiatedFlows, ...
    protocolResponses,PRR,ISR,RR, ...
    'VariableNames',{'PairKey','WindowStart','FlowCount','SrcPackets', ...
    'DstPackets','SuccessfulFlows','InitiatedFlows','ProtocolResponses', ...
    'PRR','ISR','RR'});

fprintf('       pair-window records produced: %d\n',height(W));

end

function T = unsw_standardize_flow_types(T)

for v = {'srcMac','dstMac'}
    if ismember(v{1},T.Properties.VariableNames)
        T.(v{1}) = string(T.(v{1}));
    end
end

% IMPORTANT: 'time' is deliberately NOT converted with str2double.
% UNSW-IoTraffic timestamps are strings such as
% '2016-09-30 19:30:02.820351'. Converting them with str2double produces NaN,
% which previously caused every WindowStart to become NaT and therefore
% produced zero pair-window records.
numFields = {'srcNumPackets','dstNumPackets','flowDuration', ...
    'srcAvgInterarrivalTime','dstAvgInterarrivalTime','avgInterarrivalTime', ...
    'flowSeqNum'};

for k=1:numel(numFields)
    v=numFields{k};
    if ismember(v,T.Properties.VariableNames) && ~isnumeric(T.(v))
        T.(v) = str2double(string(T.(v)));
    end
end

end

function [srcID,dstID,modeUsed] = unsw_choose_endpoint_ids(T,cfg)
% Select endpoint identifiers robustly.
%
% AUTO:
%   Use MAC pair on rows where both MAC addresses exist.
%   Otherwise use the IP pair. This preserves real flow records even when
%   the released CSV contains empty MAC columns.
%
% MAC:
%   Use MAC only; rows without both MACs are subsequently discarded.
%
% IP:
%   Always use srcIp/dstIp.

n = height(T);

if ismember('srcMac',T.Properties.VariableNames)
    srcMac = string(T.srcMac);
else
    srcMac = strings(n,1);
end

if ismember('dstMac',T.Properties.VariableNames)
    dstMac = string(T.dstMac);
else
    dstMac = strings(n,1);
end

if ismember('srcIp',T.Properties.VariableNames)
    srcIp = string(T.srcIp);
else
    srcIp = strings(n,1);
end

if ismember('dstIp',T.Properties.VariableNames)
    dstIp = string(T.dstIp);
else
    dstIp = strings(n,1);
end

validSM = strlength(srcMac)>0 & lower(srcMac)~="null" & lower(srcMac)~="<missing>";
validDM = strlength(dstMac)>0 & lower(dstMac)~="null" & lower(dstMac)~="<missing>";
validSI = strlength(srcIp)>0  & lower(srcIp)~="null"  & lower(srcIp)~="<missing>";
validDI = strlength(dstIp)>0  & lower(dstIp)~="null"  & lower(dstIp)~="<missing>";

switch lower(cfg.endpoint_id_mode)
    case 'mac'
        srcID = srcMac;
        dstID = dstMac;
        modeUsed = 'MAC only';

    case 'ip'
        srcID = srcIp;
        dstID = dstIp;
        modeUsed = 'IP only';

    otherwise
        srcID = srcIp;
        dstID = dstIp;

        useMac = validSM & validDM;
        srcID(useMac) = srcMac(useMac);
        dstID(useMac) = dstMac(useMac);

        nMac = sum(useMac);
        nIp = sum(~useMac & validSI & validDI);

        if nMac==n
            modeUsed = 'MAC';
        elseif nMac==0
            modeUsed = 'IP fallback (MAC fields empty)';
        else
            modeUsed = sprintf('mixed MAC/IP (%d MAC rows, %d IP rows)',nMac,nIp);
        end
end

srcID = strtrim(srcID);
dstID = strtrim(dstID);

end


function dt = unsw_convert_time(x)

if isdatetime(x)
    dt = x;
    if isempty(dt.TimeZone)
        dt.TimeZone = 'UTC';
    end
    return;
end

% Numeric timestamps are interpreted as POSIX seconds only when finite.
if isnumeric(x)
    if all(~isfinite(x))
        error(['Timestamp column became entirely non-finite. This usually means ' ...
               'a date-string column was incorrectly converted with str2double.']);
    end
    dt = datetime(x,'ConvertFrom','posixtime','TimeZone','UTC');
    return;
end

sx = strtrim(string(x));

% First try the exact format used by UNSW-IoTraffic, including fractional
% seconds. MATLAB accepts a variable number of S digits here.
try
    dt = datetime(sx, ...
        'InputFormat','yyyy-MM-dd HH:mm:ss.SSSSSS', ...
        'TimeZone','UTC');
catch
    % Fallback for rows whose fractional-second precision differs.
    try
        dt = datetime(sx, ...
            'InputFormat','yyyy-MM-dd HH:mm:ss', ...
            'TimeZone','UTC');
    catch
        % Last-resort automatic parser.
        dt = datetime(sx,'TimeZone','UTC');
    end
end

% If a mixed column left some rows unresolved, retry those rows with the
% automatic parser rather than silently dropping the entire file.
bad = isnat(dt);
if any(bad)
    try
        dt(bad) = datetime(sx(bad),'TimeZone','UTC');
    catch
    end
end

end

function W = unsw_reaggregate_pair_windows(W,cfg)

[G,pair,win] = findgroups(W.PairKey,W.WindowStart);

flowCount = splitapply(@sum,W.FlowCount,G);
sumSrc = splitapply(@sum,W.SrcPackets,G);
sumDst = splitapply(@sum,W.DstPackets,G);
successFlows = splitapply(@sum,W.SuccessfulFlows,G);
initiatedFlows = splitapply(@sum,W.InitiatedFlows,G);
protocolResponses = splitapply(@sum,W.ProtocolResponses,G);

PRR = min(1,sumDst./max(sumSrc,1));
ISR = successFlows./max(initiatedFlows,1);

if cfg.use_protocol_response_files && any(protocolResponses>0)
    RR = protocolResponses./max(flowCount,1);
else
    RR = ISR;
end

W = table(pair,win,flowCount,sumSrc,sumDst,successFlows,initiatedFlows, ...
    protocolResponses,PRR,ISR,RR, ...
    'VariableNames',{'PairKey','WindowStart','FlowCount','SrcPackets', ...
    'DstPackets','SuccessfulFlows','InitiatedFlows','ProtocolResponses', ...
    'PRR','ISR','RR'});

end

function D = unsw_build_temporal_dataset(W,cfg)

W = sortrows(W,{'PairKey','WindowStart'});

rows = {};
rid = 0;
pairs = unique(W.PairKey,'stable');

for pp=1:numel(pairs)

    P = W(W.PairKey==pairs(pp),:);
    P = sortrows(P,'WindowStart');

    for r=1:height(P)-1

        gapHours = hours(P.WindowStart(r+1)-P.WindowStart(r));

        if abs(gapHours-cfg.window_hours) > 1e-6
            continue;
        end

        if P.FlowCount(r) < cfg.min_current_flows || ...
           P.FlowCount(r+1) < cfg.min_future_flows
            continue;
        end

        futureReliable = P.ISR(r+1) >= cfg.future_success_threshold;

        pairParts = split(P.PairKey(r),"->");
        if numel(pairParts)>=2
            srcEndpoint = pairParts(1);
            candEndpoint = strjoin(pairParts(2:end),"->");
        else
            srcEndpoint = P.PairKey(r);
            candEndpoint = "";
        end

        rid = rid+1;
        rows(rid,:) = { ...
            P.PairKey(r),srcEndpoint,candEndpoint,P.WindowStart(r), ...
            P.FlowCount(r),P.PRR(r),P.ISR(r),NaN,P.RR(r), ...
            P.FlowCount(r+1),P.ISR(r+1),P.RR(r+1), ...
            double(futureReliable)}; %#ok<AGROW>
    end
end

if isempty(rows)
    D = table();
    return;
end

D = cell2table(rows,'VariableNames',{ ...
    'PairKey','SourceEndpoint','CandidateEndpoint','WindowStart', ...
    'CurrentFlowCount','PRR','ISR','IF','RR','FutureFlowCount', ...
    'FutureISR','FutureRR','FutureReliable'});

raw = log1p(D.CurrentFlowCount);
scale = quantile_local(raw,cfg.if_scale_quantile);
if scale<=0, scale=max(raw); end
if scale<=0, scale=1; end
D.IF = min(1,raw/scale);

for v={'PRR','ISR','IF','RR'}
    D.(v{1}) = min(max(D.(v{1}),0),1);
end

D.FutureReliable = logical(D.FutureReliable);

end

%% =========================================================================
%%  PRIOR MODELS (ridge vs Random Forest) AND THEIR COMPARISON
%% =========================================================================
function ok = has_treebagger()
ok = exist('TreeBagger','file') == 2 || exist('TreeBagger','class') == 8;
end

function q = prior_predict(models,X,which)
% Prior reliability for feature rows X (n x 4).
switch lower(which)
    case 'ridge'
        q = clamp01(X*models.ridge_w + models.ridge_b);
    case 'rf'
        if isempty(models.rf_prior)
            error('Random-Forest prior requested but not trained.');
        end
        q = rf_positive_probability(models.rf_prior,X);
    otherwise
        error('Unknown prior model: %s',which);
end
end

function [rfPrior,T] = train_and_compare_priors(p,ridge)
% Train the RF prior on synthetic pairs generated exactly like the ridge training data
% (same generator, same noise scale) and evaluate BOTH priors on the same held-out set.
%   AUC       : ranking of reliable (latent >= 0.75) vs unreliable pairs (threshold-free)
%   Brier     : squared error of the score against the 0/1 label
%   RMSE      : error against the true latent reliability
%   F1        : at the TFRS admission threshold p.tfrs_threshold
%   Train / predict time (predict: per 10^4 pairs)
rng(p.random_seed + 103,'twister');
n = p.prior_train_samples;
behaviours = {'honest','selfish','malicious','low_battery_unreliable'};
cumw = cumsum([0.60 0.15 0.15 0.10]);
X = zeros(n,4); lat = zeros(n,1);
for r = 1:n
    b = find(rand <= cumw,1,'first');
    [feat,~,latent] = sample_behaviour_features(behaviours{b},p.feature_noise_scale);
    X(r,:) = feat; lat(r) = latent;
end
Y = double(lat >= 0.75);
nTest = round(p.prior_test_fraction*n);
idx = randperm(n);
te = idx(1:nTest); tr = idx(nTest+1:end);

Ycell = repmat({'unreliable'},numel(tr),1);
Ycell(Y(tr)==1) = {'reliable'};
tic;
rfPrior = TreeBagger(p.rf_prior_trees,X(tr,:),Ycell,'Method','classification', ...
    'MinLeafSize',p.rf_prior_min_leaf,'NumPredictorsToSample',p.rf_prior_mtry);
tRF = toc;

% ridge refit on the same split for a like-for-like training time
tic;
mx = mean(X(tr,:),1); my = mean(lat(tr));
Xc = X(tr,:) - mx;
w = (Xc'*Xc + p.ridge_alpha*eye(4)) \ (Xc'*(lat(tr)-my));
b0 = my - mx*w;
tRidge = toc;

models = struct('ridge_w',w,'ridge_b',b0,'rf_prior',rfPrior);
names = {'Ridge','RandomForest'}; keys = {'ridge','rf'}; ttrain = [tRidge tRF];
rows = cell(2,9);
for k = 1:2
    tic; s = prior_predict(models,X(te,:),keys{k}); tp = toc;
    M = classification_metrics_from_probability(Y(te),s,p.tfrs_threshold);
    rows(k,:) = {names{k},M.ROCAUC,M.Brier,sqrt(mean((s-lat(te)).^2)),M.F1, ...
        M.UnreliableAdmissionRatio,ttrain(k),1e4*tp/numel(te),numel(te)};
end
T = cell2table(rows,'VariableNames',{'Prior','ROC_AUC','Brier','RMSE_vs_latent', ...
    'F1_at_threshold','UnreliableAdmissionRatio','TrainTime_s','PredictTime_s_per_1e4','TestPairs'});
fprintf('      Prior comparison (synthetic, noise scale %.1f):\n',p.feature_noise_scale);
end

function T = run_real_prior_comparison(p)
% Ridge vs Random Forest on the REAL pair-window dataset, chronological split:
% both trained on the first p.real_prior_train_fraction of time windows,
% tested on the later windows (label FutureReliable).
T = table();
D = load_real_pair_dataset(p);
if isempty(D)
    warning('Real UNSW pair-window data unavailable: real-data prior comparison skipped.');
    return;
end
D = sortrows(D,'WindowStart');
X = [D.PRR D.ISR D.IF D.RR];
Y = double(D.FutureReliable);
times = unique(D.WindowStart);
cut = times(max(1,min(numel(times)-1,round(p.real_prior_train_fraction*numel(times)))));
tr = D.WindowStart <= cut; te = ~tr;
if numel(unique(Y(tr))) < 2 || numel(unique(Y(te))) < 2
    warning('Real data split has a single class: comparison skipped.');
    return;
end
% ridge (linear probability model with ridge penalty)
tic;
mx = mean(X(tr,:),1); my = mean(Y(tr));
Xc = X(tr,:) - mx;
w = (Xc'*Xc + p.ridge_alpha*eye(4)) \ (Xc'*(Y(tr)-my));
b0 = my - mx*w;
tRidge = toc;
% random forest
Ycell = repmat({'unreliable'},sum(tr),1);
Ycell(Y(tr)==1) = {'reliable'};
tic;
rf = TreeBagger(p.rf_prior_trees,X(tr,:),Ycell,'Method','classification', ...
    'MinLeafSize',p.rf_prior_min_leaf,'NumPredictorsToSample',p.rf_prior_mtry);
tRF = toc;
models = struct('ridge_w',w,'ridge_b',b0,'rf_prior',rf);
names = {'Ridge','RandomForest'}; keys = {'ridge','rf'}; ttrain = [tRidge tRF];
rows = cell(2,8);
for k = 1:2
    s = prior_predict(models,X(te,:),keys{k});
    M = classification_metrics_from_probability(Y(te),s,0.5);
    rows(k,:) = {names{k},M.ROCAUC,M.Brier,M.F1,M.Precision,M.Recall, ...
        ttrain(k),sum(te)};
end
T = cell2table(rows,'VariableNames',{'Prior','ROC_AUC','Brier','F1','Precision', ...
    'Recall','TrainTime_s','TestSamples'});
fprintf('      Prior comparison (real UNSW windows, chronological split):\n');
end

function T = run_prior_closed_loop_comparison(p,rf_model)
% TFRS with the ridge prior vs TFRS with the RF prior on the SAME scenarios and the
% SAME behaviour change (closed loop, p.sweep_network_size devices).
rows = {}; rid = 0;
for mc = 1:p.sweep_MC
    scn0 = generate_scenario(p.sweep_network_size,p, ...
        p.default_malicious_fraction,p.default_selfish_fraction,4500+mc,rf_model);
    res = run_closed_loop(scn0,{'TFRS_RIDGE_PRIOR','TFRS_RF_PRIOR'},p,mc, ...
        p.fb_pop,p.fb_gen,4500);
    lab = {'Ridge','RandomForest'};
    for k = 1:2
        ev = aggregate_epochs(res{k},p);
        rid = rid + 1;
        rows(rid,:) = [{lab{k},mc},sweep_row(ev)]; %#ok<AGROW>
    end
    fprintf('    prior comparison scenario %d/%d done\n',mc,p.sweep_MC);
end
T = cell2table(rows,'VariableNames',[{'Prior','MonteCarlo'},sweep_metric_names()]);
end

function [T,pareto_by_N,qosT,relayT,complexityT,epochT] = run_framework_comparison(p,rf_model)
% Closed-loop comparison of the frameworks under increasing device density
% (one cell size, increasing N). For every N and scenario all frameworks see the
% SAME scenario and the SAME behaviour change. One row per (N, scenario, method) =
% mean over the post-change epochs (change epoch included), so the paired statistics
% compare scenarios, not epochs. Per-epoch values are kept in epochT.

rows = {};      rid = 0;
qosRows = {};   qosRid = 0;
relayRows = {}; relayRid = 0;
complexityRows = {}; complexityRid = 0;
epochRows = {}; epochRid = 0;

pareto_by_N = struct('NetworkSize',{},'SolutionPool',{},'SolutionEnvelope',{}, ...
    'FrontPool',{},'FrontEnvelope',{});

E = p.n_epochs;
evalIdx = (p.drift_epoch+1):E;                        % Includes change epoch

for nIdx = 1:numel(p.network_sizes)

    N = p.network_sizes(nIdx);
    nMC = p.fb_MC;
    fprintf('  Density N=%d (%d scenarios, %d epochs)\n',N,nMC,E);
    solutionRows = zeros(0,5);
    solutionEnvRows = zeros(0,5);
    frontRows = zeros(0,5);

    for mc = 1:nMC

        scn0 = generate_scenario(N,p, ...
            p.default_malicious_fraction,p.default_selfish_fraction,mc,rf_model);

        % The extra methods run after the original three, so they do not change them.
        methodsRun = [p.methods, p.extra_methods];
        res = run_closed_loop(scn0,methodsRun,p,mc,p.fb_pop,p.fb_gen,0);

        for m = 1:numel(methodsRun)
            method = methodsRun{m};

            % ---- per-epoch trajectory ------------------------------------------
            for r = 0:E-1
                x = res{m}{r+1};
                epochRid = epochRid + 1;
                epochRows(epochRid,:) = {N,mc,method,r, ...
                    x.met.DSR,x.met.UAR,x.met.UnreliableRelayedFraction, ...
                    x.met.OffloadRatio,x.met.UuLinks,x.met.UuLoad,x.met.OutageFraction, ...
                    x.trustAUC,x.met.AC, ...
                    x.met.JointQoSSatisfaction,x.met.ServiceUtility, ...
                    x.met.EnergyEfficiency_bitJ,x.met.SelectedRelayLifetime_h, ...
                    x.met.TailLatency_ms,x.numRelayed,x.exploredAdmissions, ...
                    x.exploredUsed,x.met.ConstraintViolation,double(x.hasFeas), ...
                    x.runtime, ...
                    x.met.UuLoadRetx,x.met.EffOutageFraction, ...
                    x.met.EffConstraintViolation,x.falseExcl}; %#ok<AGROW>
            end

            % ---- scenario-level row ------------------------------------------------
            ev = aggregate_epochs(res{m},p);
            rid = rid + 1;
            rows(rid,:) = {N,mc,method,ev.DSR,ev.UAR,ev.URF,ev.Offload,ev.UuLinks,ev.UuLoad,ev.Outage, ...
                ev.TrustAUC,ev.Explored,ev.AC,ev.JQS,ev.Rate,ev.LatSat,ev.SINR, ...
                ev.U,ev.EE,ev.life,ev.lat,ev.runtime,ev.hv,ev.paretoSize, ...
                ev.uniqueParetoSize,ev.feasFrac,ev.feasFinal, ...
                ev.DSRpre,ev.URFpre,ev.Offloadpre, ...
                ev.UuLoadRetx,ev.EffOutage,ev.EffV,ev.V,ev.FalseExcl}; %#ok<AGROW>

            % ---- structural / computational diagnostics (post-change mean) -------
            cb = cell(numel(evalIdx),1);
            for k = 1:numel(evalIdx)
                x = res{m}{evalIdx(k)};
                pruning = 0;
                if x.physicalEdges > 0
                    pruning = 1 - x.admissibleEdges/x.physicalEdges;
                end
                cb{k} = {N,mc,method,x.physicalEdges,x.admissibleEdges,pruning, ...
                    x.coverage,x.numCommunities,x.meanCommunitySize, ...
                    x.decisionDimension,x.buildTime,x.runtime,x.feasFrac, ...
                    x.trueParetoSize};
            end
            cAvg = average_blocks(cb,4);
            complexityRid = complexityRid + 1;
            complexityRows(complexityRid,:) = cAvg(1,:); %#ok<AGROW>

            % ---- service-type and relay-resource statistics ----------------------
            qb = cell(numel(evalIdx),1);
            rb = cell(numel(evalIdx),1);
            for k = 1:numel(evalIdx)
                qb{k} = res{m}{evalIdx(k)}.qBlock;
                rb{k} = res{m}{evalIdx(k)}.rBlock;
            end
            if all(cellfun(@(z) size(z,1),qb) == size(qb{1},1))
                qAvg = average_blocks(qb,5);
                for qq = 1:size(qAvg,1)
                    qosRid = qosRid + 1;
                    qosRows(qosRid,:) = qAvg(qq,:); %#ok<AGROW>
                end
            end
            rAvg = average_blocks(rb,4);
            relayRid = relayRid + 1;
            relayRows(relayRid,:) = rAvg(1,:); %#ok<AGROW>

            % ---- TFRS final fronts of the last epoch -------------------------------
            if strcmp(method,'TFRS')
                sol = res{m}{E}.sol;
                Fsol = sol.FeasibleArchiveF;
                if ~isempty(Fsol)
                    solutionRows = [solutionRows; ...
                        [repmat([N mc],size(Fsol,1),1),Fsol(:,1),Fsol(:,2),-Fsol(:,3)]]; %#ok<AGROW>
                end
                Fenv = sol.FeasibleEnvelopeF;
                if ~isempty(Fenv)
                    solutionEnvRows = [solutionEnvRows; ...
                        [repmat([N mc],size(Fenv,1),1),Fenv(:,1),Fenv(:,2),-Fenv(:,3)]]; %#ok<AGROW>
                end
                Ffront = sol.TrueFrontF;
                if ~isempty(Ffront)
                    frontRows = [frontRows; ...
                        [repmat([N mc],size(Ffront,1),1),Ffront(:,1),Ffront(:,2),-Ffront(:,3)]]; %#ok<AGROW>
                end
            end
        end
        fprintf('    scenario %d/%d done\n',mc,nMC);
    end

    varNames = {'NetworkSize','MonteCarlo','ServiceUtility', ...
        'EnergyEfficiency_bitJ','TailLatency_ms'};
    if isempty(solutionRows)
        Tsol = table(); TsolEnv = table();
    else
        Tsol = array2table(solutionRows,'VariableNames',varNames);
        [~,ia] = unique(Tsol{:,varNames(3:5)},'rows','stable');
        Tsol = Tsol(ia,:);
        TsolEnv = table();
        if ~isempty(solutionEnvRows)
            Tc = array2table(solutionEnvRows,'VariableNames',varNames);
            Fobj = [Tc.ServiceUtility,Tc.EnergyEfficiency_bitJ,-Tc.TailLatency_ms];
            [~,envIdx] = nondominated_objective_set(Fobj);
            TsolEnv = unique_pareto_table_rows(Tc(envIdx,:));
        end
    end
    if isempty(frontRows)
        Tfront = table(); TfrontEnv = table();
    else
        Tfront = unique_pareto_table_rows(array2table(frontRows,'VariableNames',varNames));
        Fobj = [Tfront.ServiceUtility,Tfront.EnergyEfficiency_bitJ,-Tfront.TailLatency_ms];
        [~,frontEnvIdx] = nondominated_objective_set(Fobj);
        TfrontEnv = Tfront(frontEnvIdx,:);
    end
    pareto_by_N(nIdx).NetworkSize = N;
    pareto_by_N(nIdx).SolutionPool = Tsol;
    pareto_by_N(nIdx).SolutionEnvelope = TsolEnv;
    pareto_by_N(nIdx).FrontPool = Tfront;
    pareto_by_N(nIdx).FrontEnvelope = TfrontEnv;
end

T = cell2table(rows,'VariableNames',[{'NetworkSize','MonteCarlo','Method'}, ...
    framework_metric_names()]);

qosT = cell2table(qosRows,'VariableNames',{ ...
    'NetworkSize','MonteCarlo','Method','DeviceType','NumDevices','AC', ...
    'RateSatisfaction','LatencySatisfaction','SINRSatisfaction', ...
    'JointQoSSatisfaction','MeanRate_Mbps','MedianRate_Mbps', ...
    'MeanLatency_ms','P95Latency_ms','ExpectedDSR','RelayedShare'});

relayT = cell2table(relayRows,'VariableNames',[{'NetworkSize','MonteCarlo','Method'}, ...
    relay_resource_metric_names()]);

complexityT = cell2table(complexityRows,'VariableNames',[{'NetworkSize','MonteCarlo','Method'}, ...
    framework_complexity_metric_names()]);

epochT = cell2table(epochRows,'VariableNames',[{'NetworkSize','MonteCarlo','Method','Epoch'}, ...
    epoch_metric_names()]);

end

function names = framework_metric_names()
names={'DSR','UAR','URF','OffloadRatio','UuLinks','UuLoad','OutageFraction','TrustAUC','ExploredRelayed','AC', ...
    'JointQoSSatisfaction','RateSatisfaction','LatencySatisfaction','SINRSatisfaction', ...
    'ServiceUtility','EnergyEfficiency_bitJ','SelectedRelayLifetime_h','TailLatency_ms', ...
    'Runtime_s','Hypervolume','ParetoSize','UniqueParetoSize','FeasibleFraction', ...
    'FeasibleFinalFront','DSR_PreChange','URF_PreChange','OffloadRatio_PreChange', ...
    'UuLoadRetx','EffOutageFraction','EffConstraintViolation', ...
    'ConstraintViolation','FalseExclusion'};
end

function names = epoch_metric_names()
names={'DSR','UAR','URF','OffloadRatio','UuLinks','UuLoad','OutageFraction','TrustAUC','AC', ...
    'JointQoSSatisfaction','ServiceUtility','EnergyEfficiency_bitJ', ...
    'SelectedRelayLifetime_h','TailLatency_ms','NumRelayed','ExploredAdmissions', ...
    'ExploredRelayed','ConstraintViolation','FeasibleFinalFront','Runtime_s', ...
    'UuLoadRetx','EffOutageFraction','EffConstraintViolation','FalseExclusion'};
end

function names = service_qos_metric_names()
names={'NumDevices','AC','RateSatisfaction','LatencySatisfaction', ...
    'SINRSatisfaction','JointQoSSatisfaction','MeanRate_Mbps', ...
    'MedianRate_Mbps','MeanLatency_ms','P95Latency_ms','ExpectedDSR','RelayedShare'};
end

function names = relay_resource_metric_names()
names={'NumForwardingRelays','SelectedRelayLifetime_h', ...
    'MedianForwardingRelayLifetime_h','P10ForwardingRelayLifetime_h', ...
    'MeanRelayLoad','MaxRelayLoad','MeanTotalPower_W'};
end

function names = framework_complexity_metric_names()
names={'PhysicalEdges','AdmissibleEdges','PruningFraction','AC', ...
    'NumCommunities','MeanCommunitySize','DecisionDimension', ...
    'BuildTime_s','OptimiseTime_s','FeasibleFraction','ParetoSize'};
end

function [qRows,rRow] = collect_service_and_relay_statistics(N,mc,method,met,scn,S,p)
% Per-service-class QoS of the selected configuration. Every device type of
% p.device_types gets a row (NaN when absent) so that epoch blocks align.

qRows = cell(numel(p.device_types),16);

dev = scn.devices;
assocAvailable = any(S.associationMask,2);
sinr_dB = 10*log10(max(met.MinSINR,eps));
relayed = met.RelayOf(:) ~= (1:N)';

for tt=1:numel(p.device_types)
    typeName = p.device_types{tt};
    idx = strcmp(dev.type,typeName);
    nType = sum(idx);
    if nType==0
        qRows(tt,:) = {N,mc,method,typeName,0,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN};
        continue;
    end

    rateSat = met.Rate_bps(idx) >= dev.min_rate_bps(idx);
    latSat = met.Latency_ms(idx) <= dev.latency_req_ms(idx);
    sinrSat = sinr_dB(idx) >= p.SINR_min_dB;
    jointSat = rateSat & latSat & sinrSat;

    qRows(tt,:)={ ...
        N,mc,method,typeName,nType, ...
        mean(assocAvailable(idx)), ...
        mean(rateSat),mean(latSat),mean(sinrSat),mean(jointSat), ...
        mean(met.Rate_bps(idx))/1e6, ...
        median(met.Rate_bps(idx))/1e6, ...
        mean(met.Latency_ms(idx)), ...
        quantile_local(met.Latency_ms(idx),0.95), ...
        mean(met.SuccessProbability(idx)), ...
        mean(relayed(idx))};
end

fh = met.ForwardingHeads(:);
if isempty(fh)
    medLife = NaN; p10Life = NaN; meanLoad = 0; maxLoad = 0;
else
    lives = met.ForwardingRelayLifetime_h(:);
    medLife = median(lives,'omitnan');
    p10Life = quantile_local(lives,0.10);
    meanLoad = mean(met.Load(fh),'omitnan');
    maxLoad = max(met.Load(fh));
end

rRow={N,mc,method,numel(fh),met.SelectedRelayLifetime_h, ...
    medLife,p10Life,meanLoad,maxLoad,mean(met.TotalPower_W,'omitnan')};

end

%% =========================================================================
%          SENSITIVITY / ROBUSTNESS / COMPONENT ANALYSIS (same closed loop)
% =========================================================================
function T = run_threshold_sensitivity(p,rf_model)
% TFRS admission threshold swept inside the closed loop.
rows = {}; rid = 0;
for th = p.tfrs_threshold_values
    pt = p; pt.tfrs_threshold = th;
    for mc = 1:p.sweep_MC
        scn0 = generate_scenario(p.sweep_network_size,pt, ...
            p.default_malicious_fraction,p.default_selfish_fraction,2000+mc,rf_model);
        res = run_closed_loop(scn0,{'TFRS'},pt,mc,p.fb_pop,p.fb_gen,2000);
        ev = aggregate_epochs(res{1},pt);
        rid = rid+1;
        rows(rid,:) = [{th,mc},sweep_row(ev)]; %#ok<AGROW>
    end
    fprintf('    threshold %.2f done\n',th);
end
T = cell2table(rows,'VariableNames',[{'TrustThreshold','MonteCarlo'},sweep_metric_names()]);
end

function T = run_robustness_experiment(p,rf_model)
% All methods in the closed loop under an increasing malicious fraction.
rows = {}; rid = 0;
for frac = p.unreliable_sweep
    for mc = 1:p.sweep_MC
        scn0 = generate_scenario(p.sweep_network_size,p,frac, ...
            p.robust_selfish_fraction,3000+mc,rf_model);
        res = run_closed_loop(scn0,p.methods,p,mc,p.fb_pop,p.fb_gen,3000);
        for m = 1:numel(p.methods)
            ev = aggregate_epochs(res{m},p);
            rid = rid+1;
            rows(rid,:) = [{frac,mc,p.methods{m}},sweep_row(ev)]; %#ok<AGROW>
        end
    end
    fprintf('    malicious fraction %.2f done\n',frac);
end
T = cell2table(rows,'VariableNames',[{'UnreliableFraction','MonteCarlo','Method'}, ...
    sweep_metric_names()]);
end

function [T,Tepoch] = run_ablation_experiment(p,rf_model)
% Each variant removes ONE element of TFRS (same scenarios, same behaviour change).
% Tepoch keeps the result of every epoch (revision, Reviewer 1, comment 4).
rows = {}; rid = 0;
erows = {}; eid = 0;
for mc = 1:p.ablation_MC
    scn0 = generate_scenario(p.ablation_network_size,p, ...
        p.default_malicious_fraction,p.default_selfish_fraction,4000+mc,rf_model);
    res = run_closed_loop(scn0,p.ablation_variants,p,mc,p.fb_pop,p.fb_gen,4000);
    for a = 1:numel(p.ablation_variants)
        ev = aggregate_epochs(res{a},p);
        rid = rid + 1;
        rows(rid,:) = [{p.ablation_variants{a},mc},sweep_row(ev)]; %#ok<AGROW>
        for r = 0:p.n_epochs-1
            x = res{a}{r+1};
            eid = eid + 1;
            erows(eid,:) = {p.ablation_variants{a},mc,r, ...
                x.met.DSR,x.met.UAR,x.met.UnreliableRelayedFraction,x.met.OffloadRatio, ...
                x.met.UuLoad,x.met.UuLoadRetx,x.met.OutageFraction, ...
                x.met.EffOutageFraction,x.trustAUC,x.falseExcl,x.numRelayed, ...
                x.met.ConstraintViolation}; %#ok<AGROW>
        end
    end
    fprintf('    ablation scenario %d/%d done\n',mc,p.ablation_MC);
end
T = cell2table(rows,'VariableNames',[{'Variant','MonteCarlo'},sweep_metric_names()]);
Tepoch = cell2table(erows,'VariableNames',{'Variant','MonteCarlo','Epoch', ...
    'DSR','UAR','URF','OffloadRatio','UuLoad','UuLoadRetx','OutageFraction', ...
    'EffOutageFraction','TrustAUC','FalseExclusion','NumRelayed','ConstraintViolation'});
end

function T = run_ack_loss_experiment(p,rf_model)
% ACK losses not caused by the relay (revision, Reviewer 1, comment 2). The same
% scenarios and behaviour change are used for every loss level, and only the ACK
% observations change, so the sweep shows how these losses affect the trust
% estimate and, through it, relay selection.
rows = {}; rid = 0;
for lossVal = p.ack_loss_values
    pl = p; pl.ack_extra_loss = lossVal;
    for mc = 1:p.sweep_MC
        scn0 = generate_scenario(p.sweep_network_size,pl, ...
            p.default_malicious_fraction,p.default_selfish_fraction,5000+mc,rf_model);
        res = run_closed_loop(scn0,p.methods,pl,mc,p.fb_pop,p.fb_gen,5000);
        for m = 1:numel(p.methods)
            ev = aggregate_epochs(res{m},pl);
            rid = rid + 1;
            rows(rid,:) = [{lossVal,mc,p.methods{m}},sweep_row(ev)]; %#ok<AGROW>
        end
    end
    fprintf('    ACK loss %.2f done\n',lossVal);
end
T = cell2table(rows,'VariableNames',[{'AckExtraLoss','MonteCarlo','Method'}, ...
    sweep_metric_names()]);
end


%% =========================================================================
%                SOLVER BENCHMARK (TFRS problem, epoch 0)
% =========================================================================
function [T,H] = run_solver_benchmark(p,rf_model)
% NSGA-II, NSGA-III and MOEA/D on the same TFRS problem (prior estimate,
% relay-or-direct rule with class gains, reliability-aware objectives), equal
% population/generation budget. Hypervolume uses FEASIBLE fronts only, in one common
% box per scenario; a solver without a feasible front scores 0.

rows = {}; rid = 0;
nS = numel(p.solvers);
historyStore = cell(p.solver_MC,nS);
hvHistory = zeros(p.solver_MC,nS,p.solver_gen);
bestViolationHistory = zeros(p.solver_MC,nS,p.solver_gen);
feasibleFractionHistory = zeros(p.solver_MC,nS,p.solver_gen);

for mc = 1:p.solver_MC
    [scn,S,ps] = epoch0_problem(p.solver_network_size,p,5000+mc,rf_model);

    run = cell(nS,1);
    for s = 1:nS
        rng(p.random_seed + 510000 + 100*mc + s,'twister');
        tic;
        sol = solve_moo(scn,S,ps,p.solvers{s},p.solver_pop,p.solver_gen);
        run{s} = struct('solver',p.solvers{s},'sol',sol,'runtime',toc);
    end

    allObj = [];
    for s = 1:nS
        allObj = [allObj; run{s}.sol.TrueFrontF]; %#ok<AGROW>
        for g = 1:p.solver_gen
            allObj = [allObj; run{s}.sol.HistoryFronts{g}]; %#ok<AGROW>
        end
    end
    haveBox = ~isempty(allObj);
    if haveBox
        lo = min(allObj,[],1); hi = max(allObj,[],1);
    end

    for s = 1:nS
        R = run{s};
        hv = 0; uSize = 0;
        if haveBox && ~isempty(R.sol.TrueFrontF)
            hv = approximate_hypervolume(R.sol.TrueFrontF,lo,hi,p.hv_samples, ...
                p.random_seed+110000+100*mc+s,p.hv_reference_margin);
            [uf,~] = unique_objective_points(R.sol.TrueFrontF);
            uSize = size(uf,1);
        end
        rid = rid + 1;
        rows(rid,:) = {mc,R.solver,hv,R.runtime,R.sol.FeasibleFraction, ...
            size(R.sol.TrueFrontF,1),uSize,min(R.sol.V)}; %#ok<AGROW>

        historyStore{mc,s} = R.sol.HistoryFronts;
        for g = 1:p.solver_gen
            front = R.sol.HistoryFronts{g};
            if haveBox && ~isempty(front)
                hvHistory(mc,s,g) = approximate_hypervolume(front,lo,hi, ...
                    max(2000,round(p.hv_samples/5)), ...
                    p.random_seed+120000+10000*mc+100*s+g,p.hv_reference_margin);
            end
            bestViolationHistory(mc,s,g) = R.sol.HistoryBestViolation(g);
            feasibleFractionHistory(mc,s,g) = R.sol.HistoryFeasibleFraction(g);
        end
    end
    fprintf('    solver scenario %d/%d done\n',mc,p.solver_MC);
end

T = cell2table(rows,'VariableNames',{'MonteCarlo','Solver','Hypervolume','Runtime_s', ...
    'FeasibleFraction','ParetoSize','UniqueParetoSize','BestConstraintViolation'});
H = struct('Fronts',{historyStore},'HV',hvHistory, ...
    'BestViolation',bestViolationHistory,'FeasibleFraction',feasibleFractionHistory);
end

function [scn,S,ps] = epoch0_problem(N,p,seedId,rf_model)
% The TFRS optimisation problem of epoch 0 (no ACK evidence yet).
scn = generate_scenario(N,p,p.default_malicious_fraction, ...
    p.default_selfish_fraction,seedId,rf_model);
scn.qEst = scn.priorQ;
scn.qAdmit = [];
ps = p;
ps.adaptive = true;
ps.obj_use_q = true;
ps.gain_vec = class_gain_vector(scn,p,'class');
ps.coop_rule = true;
S = build_framework_structure(scn,'TFRS',ps,ps.tfrs_threshold);
end


%% =========================================================================
%                SCALABILITY / COMPLEXITY (TFRS problem, epoch 0)
% =========================================================================
function T = run_scalability_experiment(p,rf_model)
rows = {}; rid = 0;
for ni = 1:numel(p.scalability_sizes)
    N = p.scalability_sizes(ni);
    fprintf('  Scalability N=%d\n',N);
    for mc = 1:p.scalability_MC
        [scn,~,ps] = epoch0_problem(N,p,6000+100*N+mc,rf_model);
        tic;
        S = build_framework_structure(scn,'TFRS',ps,ps.tfrs_threshold);
        buildTime = toc;

        physicalMask = (scn.D <= p.PC5_range_m) & ~eye(N) & repmat(scn.capable(:).',N,1);
        physicalEdges = nnz(physicalMask);
        admissibleEdges = nnz(S.associationMask);
        pruningFraction = 0;
        if physicalEdges > 0
            pruningFraction = 1-admissibleEdges/physicalEdges;
        end
        communitySizes = cellfun(@numel,S.communities);

        rng(p.random_seed + 610000 + 100*N + mc,'twister');
        tic;
        sol = solve_moo(scn,S,ps,p.main_solver,p.scalability_pop,p.scalability_gen);
        optimiseTime = toc;

        rid = rid+1;
        rows(rid,:) = {N,mc,physicalEdges,admissibleEdges,pruningFraction, ...
            S.coverage,S.numCommunities,mean(communitySizes), ...
            N + numel(S.communities),buildTime,optimiseTime, ...
            sol.FeasibleFraction,size(sol.TrueFrontF,1)}; %#ok<AGROW>
    end
end
T = cell2table(rows,'VariableNames',{ ...
    'NetworkSize','MonteCarlo','PhysicalEdges','AdmissibleEdges', ...
    'PruningFraction','AC','NumCommunities','MeanCommunitySize', ...
    'DecisionDimension','BuildTime_s','OptimiseTime_s', ...
    'FeasibleFraction','ParetoSize'});
end


%% =========================================================================
%% STATISTICAL ANALYSIS
%% =========================================================================

function Tout = run_variant_statistics(T,p)
% TFRS against the extra methods of the revision (trust as a weight). These pairs
% form their own Holm families, separate from the baselines of the paper.
Tout = table();
extra = intersect(p.extra_methods,unique(T.Method),'stable');
if isempty(extra), return; end
Tout = run_paired_statistics(T,p,extra,500000);
end

function Tout = run_paired_statistics(T,p,varargin)
% Paired framework comparisons at every evaluated network density.
%
% Wilcoxon signed-rank tests are applied to paired Monte Carlo realisations.
% Holm correction is performed within each (network-size, metric) family
% across the three framework baselines. Rank-biserial correlation quantifies
% paired effect size, while bootstrap confidence intervals quantify the
% paired median difference.

% Optional arguments (revision): a list of compared methods and a seed offset, used
% by run_variant_statistics. The metrics added in the revision come last, so the
% bootstrap seeds and the Holm families of the original metrics are unchanged.
baselines = setdiff(p.methods,{'TFRS'},'stable');
seedOffset = 0;
if numel(varargin) >= 1 && ~isempty(varargin{1}), baselines = varargin{1}; end
if numel(varargin) >= 2, seedOffset = varargin{2}; end
metrics = {'DSR','URF','UAR','OffloadRatio','UuLoad','OutageFraction','AC', ...
    'JointQoSSatisfaction','ServiceUtility','EnergyEfficiency_bitJ', ...
    'SelectedRelayLifetime_h','TailLatency_ms', ...
    'UuLoadRetx','EffOutageFraction','EffConstraintViolation','FalseExclusion'};

% +1 means larger is preferable; -1 means smaller is preferable.
direction = containers.Map( ...
    metrics, ...
    {1,-1,-1,1,-1,-1,1,1,1,1,1,-1,-1,-1,-1,-1});

rows = {};
rid = 0;

for n = 1:numel(p.network_sizes)
    N = p.network_sizes(n);

    for m = 1:numel(metrics)
        metric = metrics{m};

        if ~ismember(metric,T.Properties.VariableNames), continue; end
        A = T(T.NetworkSize==N & strcmp(T.Method,'TFRS'),:);

        familyRows = [];
        familyP = [];

        for b = 1:numel(baselines)
            base = baselines{b};
            B = T(T.NetworkSize==N & strcmp(T.Method,base),:);

            [common,ia,ib] = intersect(A.MonteCarlo,B.MonteCarlo);
            if isempty(common)
                continue;
            end

            x = A.(metric)(ia);
            y = B.(metric)(ib);
            valid = isfinite(x) & isfinite(y);
            x = x(valid);
            y = y(valid);
            common = common(valid);

            if isempty(x)
                continue;
            end

            d = x-y;

            if exist('signrank','file')==2
                pv = signrank(x,y,'method','approximate');
            else
                pv = paired_sign_test(d);
            end

            rbRaw = paired_rank_biserial(d);
            dirSign = direction(metric);
            rbOriented = dirSign*rbRaw;

            rawMedianDiff = median(d,'omitnan');
            orientedMedianDiff = dirSign*rawMedianDiff;

            [ciLo,ciHi] = bootstrap_paired_median_ci( ...
                d,p.stats_bootstrap_samples, ...
                p.random_seed + 200000 + seedOffset + 1000*N + 100*m + b);

            effectMagnitude = effect_size_label(abs(rbRaw));

            rid = rid + 1;
            rows(rid,:) = { ...
                N,base,metric,numel(common), ...
                median(x,'omitnan'),median(y,'omitnan'), ...
                rawMedianDiff,orientedMedianDiff, ...
                ciLo,ciHi,pv,NaN, ...
                rbRaw,rbOriented,effectMagnitude}; %#ok<AGROW>

            familyRows(end+1,1) = rid; %#ok<AGROW>
            familyP(end+1,1) = pv; %#ok<AGROW>
        end

        if ~isempty(familyRows)
            adj = holm_adjust(familyP);
            for q = 1:numel(familyRows)
                rows{familyRows(q),12} = adj(q);
            end
        end
    end
end

Tout = cell2table(rows,'VariableNames',{ ...
    'NetworkSize','Baseline','Metric','Pairs', ...
    'TFRS_Median','Baseline_Median', ...
    'RawMedianDifference','OrientedMedianDifference', ...
    'MedianDifference_CI_Low','MedianDifference_CI_High', ...
    'P_Value','Holm_Adjusted_P', ...
    'RankBiserial','OrientedRankBiserial','EffectMagnitude'});

end

function pval = paired_sign_test(d)

d = d(d~=0 & isfinite(d));
n = numel(d);
if n==0
    pval = 1;
    return;
end

k = min(sum(d>0),sum(d<0));
pval = min(1,2*sum(arrayfun(@(i)nchoosek(n,i),0:k))/(2^n));

end

function rb = paired_rank_biserial(d)
% Matched-pairs rank-biserial correlation based on signed ranks.

d = d(isfinite(d) & d~=0);
if isempty(d)
    rb = 0;
    return;
end

absd = abs(d);
if exist('tiedrank','file')==2
    ranks = tiedrank(absd);
else
    ranks = average_tied_ranks(absd);
end

Rp = sum(ranks(d>0));
Rn = sum(ranks(d<0));
rb = (Rp-Rn)/max(Rp+Rn,eps);

end

function ranks = average_tied_ranks(x)

[sv,ord] = sort(x(:));
ranksSorted = zeros(size(sv));
i = 1;

while i <= numel(sv)
    j = i;
    while j < numel(sv) && sv(j+1)==sv(i)
        j = j+1;
    end
    ranksSorted(i:j) = mean(i:j);
    i = j+1;
end

ranks = zeros(size(sv));
ranks(ord) = ranksSorted;
ranks = reshape(ranks,size(x));

end

function [lo,hi] = bootstrap_paired_median_ci(d,B,seed)

d = d(isfinite(d));
if isempty(d)
    lo = NaN;
    hi = NaN;
    return;
end

old = rng;
rng(seed,'twister');

n = numel(d);
boot = zeros(B,1);
for b = 1:B
    idx = randi(n,n,1);
    boot(b) = median(d(idx));
end

rng(old);

lo = quantile_local(boot,0.025);
hi = quantile_local(boot,0.975);

end

function label = effect_size_label(a)

if a < 0.10
    label = 'negligible';
elseif a < 0.30
    label = 'small';
elseif a < 0.50
    label = 'moderate';
else
    label = 'large';
end

end

function adj = holm_adjust(pv)

[pSort,ord] = sort(pv(:));
m = numel(pSort);
a = zeros(m,1);

for i = 1:m
    a(i) = min(1,(m-i+1)*pSort(i));
end

for i = 2:m
    a(i) = max(a(i),a(i-1));
end

adj = zeros(m,1);
adj(ord) = a;

end


%% =========================================================================
%% CLASSIFICATION METRICS OF THE PRIOR COMPARISON
%% =========================================================================

function M = classification_metrics_from_probability(Y,prob,threshold)
pred=prob>=threshold;
TP=sum(pred==1 & Y==1); FP=sum(pred==1 & Y==0);
TN=sum(pred==0 & Y==0); FN=sum(pred==0 & Y==1);
M.Accuracy=(TP+TN)/max(numel(Y),1);
M.Precision=TP/max(TP+FP,1);
M.Recall=TP/max(TP+FN,1);
M.F1=2*M.Precision*M.Recall/max(M.Precision+M.Recall,eps);
[~,~,~,M.ROCAUC]=manual_roc(Y,prob);
M.Brier=mean((prob-Y).^2);
M.AdmissionRate=mean(pred);
if any(pred)
    M.UnreliableAdmissionRatio=mean(Y(pred)==0);
else
    M.UnreliableAdmissionRatio=0;
end
end


%% =========================================================================
%% SUMMARIES
%% =========================================================================

function S = summarize_results(T,groupVars,metricVars)

[G,groups]=findgroups(T(:,groupVars));
S=groups;

for m=1:numel(metricVars)
    name=metricVars{m};
    v=T.(name);

    S.([name '_Mean'])=splitapply(@(x)mean(x,'omitnan'),v,G);
    S.([name '_Std'])=splitapply(@(x)std(x,'omitnan'),v,G);
    S.([name '_Median'])=splitapply(@(x)median(x,'omitnan'),v,G);
    S.([name '_Q25'])=splitapply(@(x)quantile_local(x,0.25),v,G);
    S.([name '_Q75'])=splitapply(@(x)quantile_local(x,0.75),v,G);
    S.([name '_CI95'])=splitapply(@ci95_halfwidth,v,G);
end

end

function c = ci95_halfwidth(x)

x=x(isfinite(x));
if numel(x)<2
    c=0;
else
    c=1.96*std(x)/sqrt(numel(x));
end

end

function q = quantile_local(x,pv)

x=x(isfinite(x));
if isempty(x)
    q=NaN; return;
end

x=sort(x(:));
pos=1+(numel(x)-1)*pv;
lo=floor(pos); hi=ceil(pos);

if lo==hi
    q=x(lo);
else
    q=x(lo)+(pos-lo)*(x(hi)-x(lo));
end

end


%% =========================================================================
%% PLOTS
%% =========================================================================

function plot_representative_run_pairwise_fronts(Tfront,p,N)
% Three two-objective projections for ONE actual Monte Carlo realisation (not a pooled
% cross-realisation envelope).
if isempty(Tfront), return; end
mcs = unique(Tfront.MonteCarlo);
counts = zeros(numel(mcs),1);
for k = 1:numel(mcs), counts(k) = sum(Tfront.MonteCarlo==mcs(k)); end
[~,ix] = min(abs(counts-median(counts)));
mc = mcs(ix);
T = Tfront(Tfront.MonteCarlo==mc,:);
if height(T) < 2, return; end

fields = {'ServiceUtility','EnergyEfficiency_bitJ','TailLatency_ms'};
labels = {'Service utility','Energy efficiency [bit/J]','90th-percentile latency [ms]'};
maximize = [true true false];
pairs = [1 2;1 3;2 3];

fig = figure('Color','w','Position',[50 40 1250 400]);
tl = tiledlayout(1,3,'TileSpacing','compact','Padding','compact');
title(tl,sprintf('Representative TFRS two-objective trade-offs (N=%d, MC=%d, last epoch)',N,mc));

for pp = 1:size(pairs,1)
    a = pairs(pp,1); b = pairs(pp,2);
    x = T.(fields{a}); y = T.(fields{b});
    idx = projected_nondominated_indices(x,y,maximize(a),maximize(b));
    xf = x(idx); yf = y(idx);
    [xf,ord] = sort(xf); yf = yf(ord);
    nexttile; hold on; grid on; box on;
    scatter(x,y,22,'filled','MarkerFaceAlpha',0.55);
    plot(xf,yf,'-o','LineWidth',1.5,'MarkerSize',4);
    xlabel(labels{a}); ylabel(labels{b});
    legend({'3-D Pareto solutions','2-D non-dominated boundary'},'Location','best');
end
export_figure(fig,p,sprintf('tfrs_pairwise_objective_tradeoffs_N%d',N));
end

function idx = projected_nondominated_indices(x,y,maxX,maxY)
A=[x(:) y(:)];
if ~maxX, A(:,1)=-A(:,1); end
if ~maxY, A(:,2)=-A(:,2); end
n=size(A,1); keep=true(n,1);
for i=1:n
    if ~keep(i), continue; end
    dom = all(A>=A(i,:),2) & any(A>A(i,:),2);
    dom(i)=false;
    if any(dom), keep(i)=false; end
end
idx=find(keep);
end

function export_paper_tables(framework,threshold,solver,ablation, ...
    stats,scalability,qos,relay,p)

tabs = {framework,threshold,solver,ablation,stats,scalability,qos,relay};
names = {'framework_summary','threshold_summary','solver_summary','ablation_summary', ...
    'paired_statistics','scalability_summary','qos_by_service_summary', ...
    'relay_resource_summary'};
for k = 1:numel(tabs)
    if ~isempty(tabs{k})                  % experiments skipped in revision mode
        writetable(tabs{k},fullfile(p.out_dir,['paper_' names{k} '.csv']));
    end
end

end


%% =========================================================================
%% UTILITIES
%% =========================================================================

function D = square_distance(A,B)

aa=sum(A.^2,2);
bb=sum(B.^2,2)';
D2=max(aa+bb-2*(A*B'),0);
D=sqrt(D2);

end

function n = thermal_noise_W(BW,NF_dB)

k=1.380649e-23;
T=290;
n=k*T*BW*10^(NF_dB/10);

end

function y = normalize01(x)

x=double(x);
lo=min(x(:),[],'omitnan');
hi=max(x(:),[],'omitnan');

if ~isfinite(lo) || ~isfinite(hi) || hi-lo<=eps
    y=zeros(size(x));
else
    y=(x-lo)/(hi-lo);
end

end

function y = clamp01(x)

y=min(max(x,0),1);

end

function folder = create_output_dir(prefix)

stamp=datestr(now,'yyyymmdd_HHMMSS');
folder=fullfile(pwd,[prefix '_' stamp]);
if ~exist(folder,'dir')
    mkdir(folder);
end

end

function label = method_label(method,p)

if isKey(p.method_labels,method)
    label=p.method_labels(method);
else
    label=strrep(method,'_','-');
end

end

function c = method_color(method,p)
% Fixed colour of a method in every figure.
if isfield(p,'method_colors') && isKey(p.method_colors,method)
    c = p.method_colors(method);
else
    c = [0.4 0.4 0.4];
end
end

function w = method_lw(method,p)
% TFRS slightly thicker so it stands out.
w = 1.5;
if strcmp(method,'TFRS') && isfield(p,'tfrs_line_width'), w = p.tfrs_line_width; end
end

function export_figure(fig,p,name)

set(fig,'Color','w');
set(findall(fig,'Type','axes'),'FontSize',p.figure_font_size);

if p.save_png
    exportgraphics(fig,fullfile(p.out_dir,[name '.png']),'Resolution',300);
end

if p.save_pdf
    exportgraphics(fig,fullfile(p.out_dir,[name '.pdf']),'ContentType','vector');
end

end
