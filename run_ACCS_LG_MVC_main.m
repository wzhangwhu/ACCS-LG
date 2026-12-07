%% ACCS-LG main experiment (open this file and press F5)
clear; clc;

%% Data, repetitions, and main parameters
datasets = {'data1_sim','data2_sim','data7_sim','BBCSport','BDGP','NGs', ...
    'Sai','prokaryotic','Cora','Inhouse','SNARE','scRNA_ATAC_seq','10X10kPBMC'};
seeds = [202601 202602 202603 202604 202605 202606 202607 202608 202609 202610];
nRuns = numel(seeds);

q = 50;                 % preprocessing dimension
lambda = 0.1;            % capacity regularization
eta = 0.01;              % graph regularization
rho_s = 0.35;            % specific-branch assignment budget
k_g = 10;                % graph neighborhood size
compressionSeed = 20260720;

%% Paths
runFile = mfilename('fullpath');
if isempty(runFile), runFile = which('run_ACCS_LG_MVC_fuwuqi'); end
if isempty(runFile), error('Save and run this script from its package folder.'); end
rootDir = fileparts(runFile);
dataDirs = {'J:/multi-view-dataset','J:/scRNA_seq_sc_ATAC_seq', ...
    fullfile(rootDir,'data')};
outputRoot = fullfile(rootDir,'results','main');
addpath(rootDir,'-begin');
clear functions
rehash
addpath(rootDir,'-begin');

%% Load and verify the solver from this package
api = ACCS_LG_MVC();
solverFile = which('ACCS_LG_MVC');
expectedSolver = fullfile(rootDir,'ACCS_LG_MVC.m');
if ~strcmpi(solverFile,expectedSolver)
    error('ACCS:SolverPath','Expected solver at %s, but MATLAB resolved %s.',expectedSolver,solverFile);
end
opts = api.options(struct('latent_dim',q,'compression_seed',compressionSeed, ...
    'lambda',lambda,'eta_graph',eta,'specific_l1_radius',rho_s, ...
    'graph_k',k_g,'max_iter',150,'min_iter',20,'tol',1e-5, ...
    'seed',seeds(1),'verbose',false,'record_iteration_metrics',false));
metrics = {'ACC','NMI','Purity','Fscore','Precision','Recall','ARI','Entropy'};
files = cell(size(datasets));
for d = 1:numel(datasets), files{d} = find_dataset(datasets{d},dataDirs); end

%% Fit each dataset with ten algorithmic seeds
[~,runID] = fileparts(tempname);
outDir = fullfile(outputRoot,[datestr(now,'yyyymmdd_HHMMSS') '_' runID]);
if ~exist(outDir,'dir'), mkdir(outDir); end
writetable(table(datasets(:),files(:),'VariableNames',{'Dataset','MATFile'}), ...
    fullfile(outDir,'data_sources.csv'));
entryFile = which('run_ACCS_LG_MVC_fuwuqi');
runProvenance = table({entryFile},{solverFile},{version},{mat2str(seeds)}, ...
    opts.max_iter,opts.min_iter,opts.tol, ...
    'VariableNames',{'EntryScript','SolverFile','MATLABVersion','AlgorithmSeeds', ...
    'MaxIterations','MinIterations','RelativeObjectiveTolerance'});
writetable(runProvenance,fullfile(outDir,'run_provenance.csv'));
runRows = cell(numel(datasets)*nRuns,12);
metricValues = nan(numel(datasets),nRuns,numel(metrics));
row = 0;

for d = 1:numel(datasets)
    name = datasets{d};
    [X,Y] = load_multiview_dataset(files{d});
    k = numel(unique(Y));
%     if strcmpi(name,'Cora') && numel(X) ~= 3
%         error('Paper Cora must contain three views; check the selected MAT file.');
%     end
    X = api.clean(X,opts);
    compressionMessage = evalc('X = api.compress(X,q,compressionSeed);'); %#ok<NASGU>
    X = api.preprocess(X,opts);
    fitOpts = opts;
    fitOpts.input_prepared = true;
    fitOpts.compress_input = false;

    fprintf('\n[%d/%d] %s\n',d,numel(datasets),name);
    for r = 1:nRuns
        fitOpts.seed = seeds(r);
        [model,label] = ACCS_LG_MVC(X,k,fitOpts);
        if strcmp(model.status,'line_search_failed')
            error('%s, seed %d: line search failed in %s.',name,seeds(r),model.failed_block);
        end
        m = api.metrics(Y,label);
        values = [m.ACC m.NMI m.Purity m.Fscore m.Precision m.Recall m.ARI m.Entropy];
        if any(~isfinite(values)), error('Non-finite metric for %s, seed %d.',name,seeds(r)); end
        metricValues(d,r,:) = values;
        row = row + 1;
        runRows(row,:) = [{name,r,seeds(r)},num2cell(values),{model.status}];
    end
    fprintf('  ACC, NMI, ARI mean +/- sample SD:');
    for j = [1 2 7]
        runValues = reshape(metricValues(d,:,j),1,[]);
        fprintf(' %s %.4f %s %.4f',metrics{j},mean(runValues),char(177),std(runValues,0));
    end
    fprintf('\n');
end

%% Save each run and the ten-run mean +/- sample standard deviation
allRuns = cell2table(runRows,'VariableNames', ...
    [{'Dataset','Run','Seed'},metrics,{'StopReason'}]);
summary = table(datasets(:),repmat(nRuns,numel(datasets),1), ...
    'VariableNames',{'Dataset','Runs'});
summaryNumeric = summary;
for j = 1:numel(metrics)
    values = metricValues(:,:,j);
    mu = mean(values,2);
    sd = std(values,0,2);
    summary.(metrics{j}) = compose('%.4f ± %.4f',mu,sd);
    summaryNumeric.([metrics{j} '_mean']) = mu;
    summaryNumeric.([metrics{j} '_std']) = sd;
end
writetable(allRuns,fullfile(outDir,'all_runs.csv'));
writetable(summary,fullfile(outDir,'summary.csv'));
writetable(summaryNumeric,fullfile(outDir,'summary_numeric.csv'));
book = fullfile(outDir,'results.xlsx');
writetable(summary,book,'Sheet','Summary');
writetable(summaryNumeric,book,'Sheet','Summary_Numeric');
writetable(allRuns,book,'Sheet','AllRuns');
fprintf('\nResults saved to: %s\n',outDir);

%% Local data-file lookup
function file = find_dataset(name,dirs)
    candidates = {[name '.mat']};
    if strcmpi(name,'SNARE'), candidates{end+1} = 'SNAREY.mat'; end
    if strcmpi(name,'10X10kPBMC'), candidates{end+1} = '10X10kPBMCY.mat'; end
    for i = 1:numel(candidates)
        for j = 1:numel(dirs)
            candidate = fullfile(dirs{j},candidates{i});
            if isfile(candidate), file = candidate; return; end
        end
    end
    error('Cannot find %s.mat. Put the MAT file in data/ or edit dataDirs.',name);
end




