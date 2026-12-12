function results = runPCA95Comparison(trainMatPath, manifestPath, outputFolder)
%RUNPCA95COMPARISON Compare full-rank PCA and 95% variance PCA, using
% identical five folds and the existing Face-Learning classifiers.
% Run from repository root after runProject.m section 1:
% results = runPCA95Comparison(trainMatPath, foldPaths.manifest, ...
%                             tempname(privateFolder));
% Writes aggregate metrics only. Does not modify project functions.
if nargin < 3 || isempty(outputFolder)
    outputFolder = tempname;
end
assert(~isfolder(outputFolder) && ~isfile(outputFolder), ...
    'Choose a new output folder to avoid overwriting results.');
if isfolder(fullfile(pwd,'matlab'))
    addpath(fullfile(pwd,'matlab'),'-begin');
end
required = {'loadFoldData','fitPCA','transformPCA','fitBayes', ...
    'predictBayes','fitMLP','predictMLP','perfcurve','fitcnb','fitcnet'};
for i = 1:numel(required)
    assert(~isempty(which(required{i})), 'Missing required function: %s', required{i});
end
rngBefore = rng;
restoreRng = onCleanup(@() rng(rngBefore)); %#ok<NASGU>
settings = ["Full rank", "95% variance"];
classifiers = ["Bayes", "MLP"];
rows = cell(20,1);
qRows = cell(5,1);
idx = 0;
for fold = 1:5
    [tr,va] = loadFoldData(trainMatPath,manifestPath,fold);
    ytr = tr.y(:); yva = va.y(:);
    % Fit PCA once per fold, using training data only.
    pcaModel = fitPCA(tr.X,ytr);
    Ztrain = transformPCA(pcaModel,tr.X);
    Zvalid = transformPCA(pcaModel,va.X);
    cumulative = cumsum(pcaModel.explained(:)); % already in percent
    q95 = find(cumulative >= 95,1,'first');
    assert(~isempty(q95),'Fold %d: 95%% threshold not reached.',fold);
    qFull = pcaModel.q;
    dimensions = [qFull,q95];
    qRows{fold} = table(fold,qFull,q95,cumulative(qFull),cumulative(q95), ...
        'VariableNames',{'fold','qFull','q95','fullVariancePercent','retained95Percent'});
    fprintf('\nFold %d: full q=%d, q95=%d (%.3f%% variance)\n', ...
        fold,qFull,q95,cumulative(q95));
    for s = 1:2
        q = dimensions(s);
        T = Ztrain(:,1:q);
        V = Zvalid(:,1:q);
        for method = classifiers
            if method == "Bayes"
                model = fitBayes(T,ytr);
                [labels,scores,classNames] = predictBayes(model,V);
            else
                model = fitMLP(T,ytr);
                [labels,scores,classNames] = predictMLP(model,V);
            end
            pos = find(string(classNames(:)) == "woman");
            assert(isscalar(pos),'Expected exactly one woman score column.');
            [~,~,~,auc] = perfcurve(string(yva)=="woman",scores(:,pos),true);
            acc = mean(string(labels(:))==string(yva));
            shareMan = mean(string(labels(:))=="man");
            idx = idx+1;
            rows{idx} = table(fold,settings(s),method,q,cumulative(q),acc,auc,shareMan, ...
                'VariableNames',{'fold','setting','classifier','q','retainedVariancePercent', ...
                'accuracy','AUC','sharePredictedMan'});
            fprintf('  %-13s %-5s accuracy=%6.2f%% AUC=%.4f\n', ...
                char(settings(s)),char(method),100*acc,auc);
        end
    end
end
results.foldMetrics = vertcat(rows{:});
results.q95 = vertcat(qRows{:});
% Build summary in a stable display order: Bayes full/95, MLP full/95.
summaryRows = cell(4,1);
comparisonRows = cell(2,1);
aucMeans = zeros(2,2); accMeans = zeros(2,2);
aucSD = zeros(2,2); accSD = zeros(2,2);
idx=0;
for m = 1:2
    method = classifiers(m);
    pair = cell(2,1);
    for s = 1:2
        selected = results.foldMetrics.classifier==method & ...
            results.foldMetrics.setting==settings(s);
        f = sortrows(results.foldMetrics(selected,:),'fold');
        pair{s} = f;
        assert(height(f)==5,'Expected five folds per setting.');
        aucMeans(m,s)=mean(f.AUC); aucSD(m,s)=std(f.AUC);
        accMeans(m,s)=mean(f.accuracy); accSD(m,s)=std(f.accuracy);
        idx=idx+1;
        summaryRows{idx}=table(method,settings(s),mean(f.q),min(f.q),max(f.q), ...
            mean(f.retainedVariancePercent),accMeans(m,s),accSD(m,s), ...
            aucMeans(m,s),aucSD(m,s),mean(f.sharePredictedMan), ...
            'VariableNames',{'classifier','setting','qMean','qMin','qMax', ...
            'retainedVariancePercentMean','accuracyMean','accuracySD','AUCMean','AUCSD', ...
            'sharePredictedManMean'});
    end
    full = pair{1}; reduced = pair{2};
    deltaAUC = reduced.AUC-full.AUC;
    deltaAcc = 100*(reduced.accuracy-full.accuracy);
    comparisonRows{m}=table(method,mean(deltaAcc),mean(deltaAUC), ...
        sum(deltaAcc>0),sum(deltaAUC>0), ...
        'VariableNames',{'classifier','accuracyChangePP','AUCChange', ...
        'foldsAccuracyImproved','foldsAUCImproved'});
end
results.summary = vertcat(summaryRows{:});
results.comparison = vertcat(comparisonRows{:});
mkdir(outputFolder);
writetable(results.foldMetrics,fullfile(outputFolder,'pca95_fold_metrics.csv'));
writetable(results.q95,fullfile(outputFolder,'pca95_dimensions.csv'));
writetable(results.summary,fullfile(outputFolder,'pca95_summary.csv'));
writetable(results.comparison,fullfile(outputFolder,'pca95_comparison.csv'));
% Plot five-fold means; error bars are sample standard deviations.
fig = figure('Name','Full-rank PCA vs 95% PCA','Color','w','Position',[100 100 1000 450]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
for metric = 1:2
    nexttile; hold on; grid on;
    if metric == 1
        values = 100*accMeans; errors = 100*accSD;
        yLabel = 'Accuracy (%)'; upper = 100;
    else
        values = aucMeans; errors = aucSD;
        yLabel = 'AUC'; upper = 1;
    end
    b = bar(values,'grouped');
    b(1).FaceColor=[0.64 0.70 0.80];
    b(2).FaceColor=[0.184 0.420 1.0];
    for s = 1:2
        xx = b(s).XEndPoints;
        errorbar(xx,values(:,s)',errors(:,s)','k','LineStyle','none','HandleVisibility','off');
        for m=1:2
            if metric==1, label=sprintf('%.1f',values(m,s));
            else, label=sprintf('%.3f',values(m,s)); end
            text(xx(m),values(m,s)+errors(m,s)+0.015*upper,label, ...
                'HorizontalAlignment','center','FontSize',10);
        end
    end
    set(gca,'XTick',1:2,'XTickLabel',cellstr(classifiers));
    ylabel(yLabel); ylim([0,max(1.10*upper,max(values(:)+errors(:))+0.07*upper)]);
    legend(b,cellstr(settings),'Location','southoutside','Orientation','horizontal');
    title('Five-fold mean \pm SD');
end
exportgraphics(fig,fullfile(outputFolder,'pca95_comparison.png'),'Resolution',200);
disp(results.q95); disp(results.summary); disp(results.comparison);
fprintf('\nResults saved to: %s\n',char(outputFolder));
end
