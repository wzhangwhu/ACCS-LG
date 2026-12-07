function M=accslg_clustering_metrics(yTrue,yPred)
% Adapt names only. All eight numbers come from the unchanged original evaluator.
assert(isvector(yTrue)&&isvector(yPred)&&numel(yTrue)==numel(yPred)&&~isempty(yTrue),'ACCS:InvalidLabels','Aligned nonempty label vectors required.');
assert(all(isfinite(yTrue(:)))&&all(isfinite(yPred(:))),'ACCS:InvalidLabels','Non-finite labels.');
r=Clustering8Measure_1(yTrue(:),yPred(:));
names={'ACC','NMI','Purity','Fscore','Precision','Recall','ARI','Entropy'};
values=r([1 2 6 3 4 7 5 8]);
for j=1:8, M.(names{j})=values(j); end
M.vector=values; M.names=names;
end
