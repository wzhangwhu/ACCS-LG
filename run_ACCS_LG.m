%% run_ACCS_LG.m
% Core running script for ACCS-LG.
% The ACCS-LG optimization itself is implemented in ACCS_LG.m.

clear; clc;
addpath(genpath(pwd));

% If the datasets are stored in ./data, add the folder automatically.
if exist(fullfile(pwd,'data'),'dir') == 7
    addpath(fullfile(pwd,'data'));
end

%% Datasets used in the paper
% To test a subset, simply remove names from this list.
% datasets = {'data1_sim','data2_sim','data7_sim','BBCSport','BDGP','NGs', ...
%     'Sai','Cora','Inhouse','SNAREY','scRNA_ATAC_seq','10X10kPBMC','prokaryotic'};
datasets = {'BDGP','NGs','prokaryotic'};


nRepeat = 10;
metricNames = {'ACC','NMI','Fscore','Precision','ARI','Purity','Recall','Entropy'};

%% ACCS-LG parameters used in the main experiments
para.lambda             = 1e-1;  % capacity regularization
para.eta_graph          = 1e-2;  % consensus local-graph regularization
para.specific_l1_radius = 0.35;  % rho_s
para.graph_k            = 10;    % k_g
para.max_iter           = 150;
para.tol                = 1e-5;
para.Mc_max             = [];    % []: automatic common candidate capacity
para.Ms_max             = [];    % []: automatic specific candidate capacity
para.verbose            = false;

% The original running protocol performs the one-time q=50 compression
% before ACCS_LG is called. Therefore the core does not recompress the input.
para.compress_input = false;

%% Storage
nData = numel(datasets);
mean_collect = nan(nData,8);
std_collect  = nan(nData,8);
time_collect = nan(nData,1);
time_std_collect = nan(nData,1);
active_collect = nan(nData,1);

%% Main loop
for di = 1:nData
    name = datasets{di};
    fprintf('\n============================================================\n');
    fprintf('[%d/%d] Dataset: %s\n',di,nData,name);
    fprintf('============================================================\n');

    [X,Y] = load_multiview_data(name);
    Y = Y(:);

    % Same one-time truncated-SVD preprocessing as the previous ACCS-LG code.
    [X,~] = compress_multiview_for_accs(X);   % q = 50 by default

    k = numel(unique(Y));
    scores  = nan(nRepeat,8);
    times   = nan(nRepeat,1);
    anchors = nan(nRepeat,1);

    for r = 1:nRepeat
        para.seed = 202600 + r;
        tic;
        [model,label] = ACCS_LG(X,k,para);
        times(r) = toc;

        % Return order:
        % [ACC NMI Fscore Precision ARI Purity Recall Entropy]
        scores(r,:) = Clustering8Measure_1(Y,label);
        anchors(r) = model.active.total;

        fprintf('  run %02d: ACC %.4f | NMI %.4f | ARI %.4f | Time %.2fs\n', ...
            r,scores(r,1),scores(r,2),scores(r,5),times(r));
    end

    mean_collect(di,:) = mean(scores,1,'omitnan');
    std_collect(di,:)  = std(scores,0,1,'omitnan');
    time_collect(di) = mean(times,'omitnan');
    time_std_collect(di) = std(times,0,'omitnan');
    active_collect(di) = mean(anchors,'omitnan');

    fprintf('  mean: ACC %.4f +/- %.4f | NMI %.4f +/- %.4f | ARI %.4f +/- %.4f\n', ...
        mean_collect(di,1),std_collect(di,1), ...
        mean_collect(di,2),std_collect(di,2), ...
        mean_collect(di,5),std_collect(di,5));
end

%% Save results
T = table(datasets','VariableNames',{'Dataset'});
for j = 1:numel(metricNames)
    T.(metricNames{j}) = compose('%.4f +/- %.4f', ...
        mean_collect(:,j),std_collect(:,j));
end
T.Time = compose('%.2f +/- %.2f',time_collect,time_std_collect);
T.ActiveAnchors = active_collect;

writetable(T,'ACCS_LG_results.csv');
save('ACCS_LG_results.mat','datasets','metricNames','nRepeat', ...
    'mean_collect','std_collect','time_collect','time_std_collect','active_collect','para');

disp(T);
