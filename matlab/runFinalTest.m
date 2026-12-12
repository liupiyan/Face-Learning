function results = runFinalTest(trainMatPath, testMatPath, outputFolder, options)
%RUNFINALTEST Refit the four methods on all 200 training rows, then score the test set.
%   RESULTS = RUNFINALTEST(TRAINMATPATH, TESTMATPATH, OUTPUTFOLDER) fits each
%   reducer and classifier on train_dataset.mat only, applies the fitted
%   models to test_dataset.mat, and writes one result set to OUTPUTFOLDER,
%   a new folder inside the team's approved private location.
%
%   Test rows never enter any fit. Test labels are read only after every
%   prediction is made, and are used only to compute metrics. An unlabeled
%   test package (every y undefined) still gets per-image predictions and
%   scores; accuracy, AUC, confusion counts and ROC files are then omitted.
%
%   Outputs (in OUTPUTFOLDER):
%     final_test_summary.csv  aggregate metrics per method (shareable after review)
%     test_roc_curves.csv     ROC points per method
%     test_roc.png            four ROC curves on one chart
%     final_run_config.json   settings, versions and input hashes (no paths)
%     test_confusion.csv      confusion counts and per-class sensitivity (PRIVATE)
%     test_predictions.csv    per-image predictions (PRIVATE)
%     final_models.mat        fitted reducers and classifiers (PRIVATE)

arguments
    trainMatPath (1,1) string
    testMatPath (1,1) string
    outputFolder (1,1) string
    options.GitCommit (1,1) string = ""
    options.WriteROCPlot (1,1) logical = true
end

[parentFolder, outputFolder] = outputLocation(outputFolder);
if ismissing(options.GitCommit) || (strlength(options.GitCommit) > 0 && ...
        isempty(regexp(options.GitCommit, '^[0-9a-fA-F]{7,40}$', 'once')))
    error('FaceLab:Final:InvalidGitCommit', 'GitCommit must be a Git revision hash.');
end

classOrder = ["man"; "woman"];
methodOrder = ["PCA + Bayes"; "LDA + Bayes"; "PCA + MLP"; "LDA + MLP"];
train = loadPackage(trainMatPath);
validateTrainDataset(train.X, train.y, train.sampleID, train.groupID);
test = loadPackage(testMatPath);
hasLabels = validateTestDataset(test);
if ~isequal(train.preprocessSpec, test.preprocessSpec)
    error('FaceLab:Final:PreprocessMismatch', ...
        'Training and test packages must use the same preprocessSpec.');
end
config = runConfig(trainMatPath, testMatPath, options.GitCommit, methodOrder, classOrder);
config.testLabelsAvailable = hasLabels;

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
yTrain = train.y(:);
reducers = ["PCA", "LDA"];
fitReducers = {@fitPCA, @fitLDA};
transformReducers = {@transformPCA, @transformLDA};
classifiers = ["Bayes", "MLP"];
outcome = cell(numel(methodOrder), 1);
models = struct('method', cell(numel(methodOrder), 1), 'reducer', [], 'classifier', []);

for r = 1:numel(reducers)
    started = tic;
    reducer = fitReducers{r}(train.X, yTrain);
    reducerFitSeconds = toc(started);
    started = tic;
    trainFeatures = transformReducers{r}(reducer, train.X);
    trainTransformSeconds = toc(started);
    started = tic;
    testFeatures = transformReducers{r}(reducer, test.X);
    testTransformSeconds = toc(started);

    for c = 1:numel(classifiers)
        method = reducers(r) + " + " + classifiers(c);
        k = find(methodOrder == method);
        try
            [classifier, labels, scores, fitSeconds, predictSeconds, numParameters] = ...
                classify(classifiers(c), trainFeatures, yTrain, testFeatures, classOrder);
        catch cause
            failure = MException('FaceLab:Final:PipelineFailed', ...
                'Final test failed for %s.', char(method));
            throw(addCause(failure, cause));
        end
        outcome{k} = struct('method', method, 'featureDim', size(trainFeatures, 2), ...
            'numParameters', numParameters, 'labels', labels, 'scores', scores, ...
            'trainSeconds', reducerFitSeconds + trainTransformSeconds + fitSeconds, ...
            'inferenceSeconds', testTransformSeconds + predictSeconds);
        models(k) = struct('method', method, 'reducer', reducer, 'classifier', classifier);
    end
end

% Labels are consulted only here, after every prediction already exists.
[summary, confusion, predictions, rocCurves] = scoreAll(outcome, test, numel(yTrain), hasLabels);

if ~strcmp(config.trainDataSha256, sha256File(trainMatPath)) || ...
        ~strcmp(config.testDataSha256, sha256File(testMatPath))
    error('FaceLab:Final:InputChanged', 'An input file changed during the final test.');
end

results = struct('summary', summary, 'confusion', confusion, 'testPredictions', predictions, ...
    'rocCurves', rocCurves, 'runConfig', config);
writeResults(parentFolder, outputFolder, results, models, ...
    options.WriteROCPlot && hasLabels, hasLabels);
end

function S = loadPackage(matPath)
if ~isfile(matPath)
    error('FaceLab:Final:MissingPackage', 'Data package not found.');
end
S = load(char(matPath));
required = {'X', 'y', 'sampleID', 'groupID', 'preprocessSpec'};
missing = required(~isfield(S, required));
if ~isempty(missing)
    error('FaceLab:Final:MissingVariables', ...
        'MAT file is missing required variables: %s.', strjoin(missing, ', '));
end
end

function hasLabels = validateTestDataset(S)
if ~isa(S.X, 'double') || ~isreal(S.X) || ~isequal(size(S.X), [100, 1024]) || ...
        any(~isfinite(S.X(:))) || any(S.X(:) < 0 | S.X(:) > 1)
    error('FaceLab:Final:InvalidTestX', ...
        'Test X must be a real 100-by-1024 double matrix with values in [0, 1].');
end
y = S.y;
if ~iscategorical(y) || numel(y) ~= 100 || ...
        ~isequal(sort(string(categories(y))), ["man"; "woman"])
    error('FaceLab:Final:InvalidTestY', ...
        'Test y must be 100 categorical values with categories man and woman.');
end
% All undefined means an unlabeled package; partly undefined is an error.
hasLabels = ~all(isundefined(y));
if hasLabels && any(isundefined(y))
    error('FaceLab:Final:InvalidTestY', 'Test labels must be all defined or all undefined.');
end
if hasLabels && (sum(y == "man") ~= 50 || sum(y == "woman") ~= 50)
    error('FaceLab:Final:InvalidTestBalance', 'Expected 50 man and 50 woman test rows.');
end
ids = string(S.sampleID(:));
if numel(ids) ~= 100 || any(ismissing(ids)) || numel(unique(ids)) ~= 100
    error('FaceLab:Final:InvalidTestID', 'Test sampleID must hold 100 unique values.');
end
end

function [model, labels, scores, fitSeconds, predictSeconds, numParameters] = ...
        classify(classifier, trainFeatures, yTrain, testFeatures, classOrder)
if classifier == "Bayes"
    started = tic;
    model = fitBayes(trainFeatures, yTrain);
    fitSeconds = toc(started);
    started = tic;
    [labels, scores, names] = predictBayes(model, testFeatures);
    predictSeconds = toc(started);
    numParameters = sum(cellfun(@numel, model.DistributionParameters), 'all');
else
    started = tic;
    [model, info] = fitMLP(trainFeatures, yTrain);
    fitSeconds = toc(started);
    started = tic;
    [labels, scores, names] = predictMLP(model, testFeatures);
    predictSeconds = toc(started);
    numParameters = info.numParameters;
end
names = string(names(:));
labels = string(labels(:));
nTest = size(testFeatures, 1);
if ~isequal(sort(names), classOrder) || ~isequal(size(scores), [nTest, 2]) || ...
        ~isreal(scores) || any(~isfinite(scores), 'all') || ...
        numel(labels) ~= nTest || any(~ismember(labels, classOrder))
    error('FaceLab:Final:InvalidPredictions', 'Invalid labels, scores, or score-column names.');
end
[~, columns] = ismember(classOrder, names);
scores = scores(:, columns);
end

function [summary, confusion, predictions, rocCurves] = scoreAll(outcome, test, nTrain, hasLabels)
if ~hasLabels
    [summary, confusion, predictions, rocCurves] = predictionsOnly(outcome, test, nTrain);
    return;
end
truth = string(test.y(:));
actualWoman = truth == "woman";
nTest = numel(truth);
rows = cell(numel(outcome), 1);
predictionRows = cell(numel(outcome), 1);
rocRows = cell(numel(outcome), 1);
for k = 1:numel(outcome)
    o = outcome{k};
    predictedWoman = o.labels == "woman";
    tn = sum(~actualWoman & ~predictedWoman);
    fp = sum(~actualWoman & predictedWoman);
    fn = sum(actualWoman & ~predictedWoman);
    tp = sum(actualWoman & predictedWoman);
    sensitivityMan = tn / (tn + fp);
    sensitivityWoman = tp / (tp + fn);
    [fpr, tpr, threshold, auc] = perfcurve(actualWoman, o.scores(:, 2), true);
    rows{k} = struct('method', o.method, 'nTrain', nTrain, 'nTest', nTest, ...
        'tn', tn, 'fp', fp, 'fn', fn, 'tp', tp, 'accuracy', (tn + tp) / nTest, ...
        'balancedAccuracy', (sensitivityMan + sensitivityWoman) / 2, ...
        'sensitivityMan', sensitivityMan, 'sensitivityWoman', sensitivityWoman, ...
        'AUC', auc, 'featureDim', o.featureDim, 'numParameters', o.numParameters, ...
        'trainSeconds', o.trainSeconds, 'inferenceSeconds', o.inferenceSeconds);
    predictionRows{k} = predictionTable(o, test, truth);
    rocRows{k} = table(repmat(o.method, numel(fpr), 1), fpr, tpr, threshold, ...
        'VariableNames', {'method', 'fpr', 'tpr', 'threshold'});
end
full = struct2table(vertcat(rows{:}));
% The shareable summary holds aggregate metrics only; confusion details stay private.
summary = full(:, {'method', 'nTrain', 'nTest', 'accuracy', 'balancedAccuracy', 'AUC', ...
    'featureDim', 'numParameters', 'trainSeconds', 'inferenceSeconds'});
confusion = full(:, {'method', 'tn', 'fp', 'fn', 'tp', 'sensitivityMan', 'sensitivityWoman'});
predictions = vertcat(predictionRows{:});
rocCurves = vertcat(rocRows{:});
end

function [summary, confusion, predictions, rocCurves] = predictionsOnly(outcome, test, nTrain)
nTest = size(test.X, 1);
rows = cell(numel(outcome), 1);
predictionRows = cell(numel(outcome), 1);
for k = 1:numel(outcome)
    o = outcome{k};
    rows{k} = struct('method', o.method, 'nTrain', nTrain, 'nTest', nTest, ...
        'accuracy', NaN, 'balancedAccuracy', NaN, 'AUC', NaN, ...
        'featureDim', o.featureDim, 'numParameters', o.numParameters, ...
        'trainSeconds', o.trainSeconds, 'inferenceSeconds', o.inferenceSeconds);
    predictionRows{k} = predictionTable(o, test, repmat(missing, nTest, 1));
end
summary = struct2table(vertcat(rows{:}));
confusion = table();
predictions = vertcat(predictionRows{:});
rocCurves = table();
end

function T = predictionTable(o, test, truth)
nTest = numel(o.labels);
T = table(repmat(o.method, nTest, 1), string(test.sampleID(:)), ...
    string(truth(:)), o.labels, o.scores(:, 1), o.scores(:, 2), 'VariableNames', ...
    {'method', 'sampleID', 'yTrue', 'yPred', 'score_man', 'score_woman'});
if isfield(test, 'sourceFile')
    % Private: lets the demo show which file each score belongs to.
    T.sourceFile = string(test.sourceFile(:));
end
end

function [parentFolder, outputFolder] = outputLocation(outputFolder)
if ismissing(outputFolder) || strlength(strtrim(outputFolder)) == 0
    error('FaceLab:Final:OutputRequired', 'Specify a new private output folder.');
end
[parentFolder, name, extension] = fileparts(outputFolder);
if strlength(parentFolder) == 0
    parentFolder = string(pwd);
end
outputFolder = fullfile(parentFolder, name + extension);
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Final:OutputExists', 'Choose a new output folder for this run.');
end
if ~isfolder(parentFolder)
    error('FaceLab:Final:OutputParentMissing', 'The output parent folder must exist.');
end
end

function config = runConfig(trainMatPath, testMatPath, gitCommit, methods, classOrder)
config = struct('gitCommit', gitCommit, 'matlabRelease', version('-release'), ...
    'matlabVersion', version, 'platform', computer, 'toolboxes', ver, ...
    'dataContractVersion', '1.1', 'projectSpecificationVersion', '1.1', ...
    'evaluation', 'Fit on all 200 training rows; predict the 100 official test rows once.', ...
    'positiveClass', 'woman', 'scoreColumnOrder', classOrder, 'methods', methods);
config.trainDataSha256 = sha256File(trainMatPath);
config.testDataSha256 = sha256File(testMatPath);
config.pca = struct('dimensionRule', 'rank of centered training matrix');
config.lda = struct('outputDimension', 1, 'solver', 'SVD Moore-Penrose minimum norm');
config.bayes = struct('distribution', 'normal', 'prior', 'empirical');
config.mlp = struct('hiddenUnits', 10, 'activation', 'relu', 'standardize', true, ...
    'lambda', 0, 'iterationLimit', 1000, 'rngSeed', 2026);
config.timing = struct('trainSeconds', 'Reducer fit + training transform + classifier fit (200 rows)', ...
    'inferenceSeconds', 'Test transform + classifier predict for all 100 test rows', ...
    'scope', 'Wall-clock seconds; excludes data loading, metric computation and output');
for name = ["runFinalTest", "validateTrainDataset", "fitPCA", "transformPCA", ...
        "fitLDA", "transformLDA", "fitBayes", "predictBayes", "fitMLP", "predictMLP"]
    source = which(char(name));
    if isempty(source)
        error('FaceLab:Final:MissingModule', 'Missing MATLAB module %s.', char(name));
    end
    config.codeSha256.(char(name)) = sha256File(source);
end
end

function writeResults(parentFolder, outputFolder, results, finalModels, writePlot, hasLabels)
staging = tempname(char(parentFolder));
[ok, message] = mkdir(staging);
if ~ok
    error('FaceLab:Final:OutputFailed', '%s', message);
end
removeStaging = onCleanup(@() cleanupStaging(staging));
writetable(results.summary, fullfile(staging, 'final_test_summary.csv'));
writetable(results.testPredictions, fullfile(staging, 'test_predictions.csv'));
if hasLabels
    writetable(results.confusion, fullfile(staging, 'test_confusion.csv'));
    writetable(results.rocCurves, fullfile(staging, 'test_roc_curves.csv'));
end
writelines(string(jsonencode(results.runConfig, 'PrettyPrint', true)), ...
    fullfile(staging, 'final_run_config.json'));
save(fullfile(staging, 'final_models.mat'), 'finalModels');
if writePlot
    plotROC(results.rocCurves, results.summary, fullfile(staging, 'test_roc.png'));
end
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Final:OutputExists', 'Choose a new output folder for this run.');
end
[ok, message] = movefile(staging, char(outputFolder));
if ~ok
    error('FaceLab:Final:OutputFailed', '%s', message);
end
end

function cleanupStaging(staging)
if isfolder(staging)
    rmdir(staging, 's');
end
end

function plotROC(curves, summary, outputFile)
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 720 620]);
closeFigure = onCleanup(@() close(fig));
ax = axes(fig);
hold(ax, 'on');
plot(ax, [0 1], [0 1], ':', 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');
for k = 1:height(summary)
    data = curves(curves.method == summary.method(k), :);
    plot(ax, data.fpr, data.tpr, 'LineWidth', 1.5, 'DisplayName', ...
        sprintf('%s (AUC %.4f)', char(summary.method(k)), summary.AUC(k)));
end
grid(ax, 'on');
axis(ax, 'square');
xlim(ax, [0 1]);
ylim(ax, [0 1]);
xlabel(ax, 'False positive rate');
ylabel(ax, 'True positive rate');
title(ax, 'Independent test set ROC | positive class: woman', 'Interpreter', 'none');
legend(ax, 'Location', 'southeast', 'Interpreter', 'none');
exportgraphics(ax, outputFile, 'Resolution', 180);
end
