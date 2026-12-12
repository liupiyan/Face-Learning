function tests = testRunFinalTest
%TESTRUNFINALTEST End-to-end checks for the final test run, synthetic data only.
tests = functiontests(localfunctions);
end

function setup(testCase)
root = fileparts(fileparts(mfilename('fullpath')));
originalPath = path;
testCase.addTeardown(@path, originalPath);
addpath(fullfile(root, 'matlab'));
end

function testFourPipelinesOnIndependentTestSet(testCase)
[trainPath, testPath, outputFolder] = syntheticFiles(testCase);
previousRng = rng;
results = runFinalTest(trainPath, testPath, outputFolder);
testCase.verifyEqual(rng, previousRng);

summary = results.summary;
testCase.verifyEqual(summary.method, ...
    ["PCA + Bayes"; "LDA + Bayes"; "PCA + MLP"; "LDA + MLP"]);
testCase.verifyEqual(summary.nTrain, repmat(200, 4, 1));
testCase.verifyEqual(summary.nTest, repmat(100, 4, 1));
confusion = results.confusion;
testCase.verifyEqual(confusion.method, summary.method);
testCase.verifyEqual(confusion.tn + confusion.fp, repmat(50, 4, 1));
testCase.verifyEqual(confusion.fn + confusion.tp, repmat(50, 4, 1));
testCase.verifyEqual(summary.accuracy, (confusion.tn + confusion.tp) / 100, 'AbsTol', 1e-14);
% The shareable summary must not carry confusion details.
testCase.verifyFalse(any(ismember({'tn', 'fp', 'fn', 'tp', 'sensitivityMan', ...
    'sensitivityWoman'}, summary.Properties.VariableNames)));
testCase.verifyTrue(all(isfinite(summary.AUC) & summary.AUC >= 0 & summary.AUC <= 1));
% The synthetic signal is strong, so every pipeline should beat chance clearly.
testCase.verifyGreaterThan(summary.AUC, repmat(0.7, 4, 1));
testCase.verifyTrue(all(summary.trainSeconds >= 0 & summary.inferenceSeconds >= 0));

% Six informative columns give PCA rank 6 on all 200 training rows.
testCase.verifyEqual(summary.featureDim, [6; 1; 6; 1]);
testCase.verifyEqual(summary.numParameters, [24; 4; 92; 42]);

predictions = results.testPredictions;
testCase.verifyEqual(height(predictions), 400);
testCase.verifyEqual(predictions.score_man + predictions.score_woman, ...
    ones(400, 1), 'AbsTol', 1e-8);
testCase.verifyEqual(height(unique(results.rocCurves.method)), 4);

expectedFiles = ["final_test_summary.csv", "test_predictions.csv", ...
    "test_roc_curves.csv", "final_run_config.json", "test_roc.png", "final_models.mat", ...
    "test_confusion.csv"];
testCase.verifyTrue(all(isfile(fullfile(outputFolder, expectedFiles))));
configText = fileread(fullfile(outputFolder, 'final_run_config.json'));
config = jsondecode(configText);
testCase.verifyEqual(config.positiveClass, 'woman');
testCase.verifyEqual(config.trainDataSha256, sha256File(trainPath));
testCase.verifyEqual(config.testDataSha256, sha256File(testPath));
testCase.verifyFalse(contains(configText, 'train_dataset.mat'));
testCase.verifyFalse(contains(configText, 'test_dataset.mat'));
testCase.verifyError(@() runFinalTest(trainPath, testPath, outputFolder), ...
    'FaceLab:Final:OutputExists');
end

function testTestLabelsNeverAffectModels(testCase)
% Shuffling the test labels must leave every predicted score unchanged.
[trainPath, testPath, outputFolder] = syntheticFiles(testCase);
first = runFinalTest(trainPath, testPath, outputFolder, 'WriteROCPlot', false);
S = load(testPath);
S.y = S.y([51:100, 1:50]);
S.y = S.y(:);
save(testPath, '-struct', 'S');
second = runFinalTest(trainPath, testPath, outputFolder + "_shuffled", 'WriteROCPlot', false);
testCase.verifyEqual(second.testPredictions.score_woman, ...
    first.testPredictions.score_woman, 'AbsTol', 1e-12);
testCase.verifyEqual(second.testPredictions.yPred, first.testPredictions.yPred);
end

function testTestFeaturesNeverAffectModels(testCase)
% Changing test X must leave every fitted reducer and classifier unchanged.
[trainPath, testPath, outputFolder] = syntheticFiles(testCase);
runFinalTest(trainPath, testPath, outputFolder, 'WriteROCPlot', false);
S = load(testPath);
S.X(:, 1:6) = 1 - S.X(:, 1:6);
S.X(:, 900) = 0.9;
save(testPath, '-struct', 'S');
changedFolder = outputFolder + "_changedX";
runFinalTest(trainPath, testPath, changedFolder, 'WriteROCPlot', false);
first = load(fullfile(outputFolder, 'final_models.mat'));
second = load(fullfile(changedFolder, 'final_models.mat'));
for k = 1:numel(first.finalModels)
    a = first.finalModels(k);
    b = second.finalModels(k);
    testCase.verifyEqual(withoutTiming(b.reducer), withoutTiming(a.reducer));
    if endsWith(a.method, "Bayes")
        testCase.verifyEqual(b.classifier.DistributionParameters, ...
            a.classifier.DistributionParameters);
    else
        testCase.verifyEqual(b.classifier.LayerWeights, a.classifier.LayerWeights);
        testCase.verifyEqual(b.classifier.LayerBiases, a.classifier.LayerBiases);
        testCase.verifyEqual(b.classifier.Mu, a.classifier.Mu);
        testCase.verifyEqual(b.classifier.Sigma, a.classifier.Sigma);
    end
end
end

function model = withoutTiming(model)
% Wall-clock fields legitimately differ between runs.
names = fieldnames(model);
model = rmfield(model, names(endsWith(names, 'Seconds')));
end

function testRejectsMismatchedPreprocessing(testCase)
[trainPath, testPath, outputFolder] = syntheticFiles(testCase);
S = load(testPath);
S.preprocessSpec.version = 'some-other-preprocess';
save(testPath, '-struct', 'S');
testCase.verifyError(@() runFinalTest(trainPath, testPath, outputFolder), ...
    'FaceLab:Final:PreprocessMismatch');
testCase.verifyFalse(isfolder(outputFolder));
end

function testRejectsWrongTestShape(testCase)
[trainPath, testPath, outputFolder] = syntheticFiles(testCase);
S = load(testPath);
S.X = S.X(:, 1:1000);
save(testPath, '-struct', 'S');
testCase.verifyError(@() runFinalTest(trainPath, testPath, outputFolder), ...
    'FaceLab:Final:InvalidTestX');
testCase.verifyFalse(isfolder(outputFolder));
end

function testUnlabeledTestSetGivesScoresOnly(testCase)
[trainPath, testPath, outputFolder] = syntheticFiles(testCase);
S = load(testPath);
labeled = runFinalTest(trainPath, testPath, outputFolder + "_labeled", 'WriteROCPlot', false);
S.y = categorical(repmat(missing, 100, 1), ["man"; "woman"]);
S.sourceFile = compose("face_%03d.png", (1:100)');
save(testPath, '-struct', 'S');
results = runFinalTest(trainPath, testPath, outputFolder);
testCase.verifyTrue(all(isnan(results.summary.AUC) & isnan(results.summary.accuracy)));
testCase.verifyEqual(results.summary.featureDim, [6; 1; 6; 1]);
predictions = results.testPredictions;
testCase.verifyEqual(height(predictions), 400);
testCase.verifyTrue(all(ismissing(predictions.yTrue)));
testCase.verifyEqual(predictions.sourceFile(1:2), ["face_001.png"; "face_002.png"]);
% Labels never reach any fit, so scores match the labeled run exactly.
testCase.verifyEqual(predictions.score_woman, labeled.testPredictions.score_woman, 'AbsTol', 1e-12);
testCase.verifyTrue(all(isfile(fullfile(outputFolder, ["final_test_summary.csv", ...
    "test_predictions.csv", "final_models.mat", "final_run_config.json"]))));
testCase.verifyFalse(any(isfile(fullfile(outputFolder, ["test_confusion.csv", ...
    "test_roc_curves.csv", "test_roc.png"]))));
partial = S;
partial.y(1:50) = "man";
save(testPath, '-struct', 'partial');
testCase.verifyError(@() runFinalTest(trainPath, testPath, outputFolder + "_partial"), ...
    'FaceLab:Final:InvalidTestY');
end

function [trainPath, testPath, outputFolder] = syntheticFiles(testCase)
folder = tempname;
mkdir(folder);
testCase.addTeardown(@rmdir, folder, 's');
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
rng(951, 'twister');
preprocessSpec = struct('version', 'FaceLab-preprocess-v1.1', 'featureCount', 1024);

labels = [repmat("man", 100, 1); repmat("woman", 100, 1)];
y = categorical(labels, ["man"; "woman"]);
sampleID = compose("S%04d", (1:200)');
groupID = compose("G%04d", repelem((1:100)', 2));
X = syntheticX(labels);
trainPath = fullfile(folder, 'train_dataset.mat');
save(trainPath, 'X', 'y', 'sampleID', 'groupID', 'preprocessSpec');

labels = [repmat("man", 50, 1); repmat("woman", 50, 1)];
y = categorical(labels, ["man"; "woman"]);
sampleID = compose("T%04d", (1:100)');
groupID = compose("TG%04d", (1:100)');
X = syntheticX(labels);
testPath = fullfile(folder, 'test_dataset.mat');
save(testPath, 'X', 'y', 'sampleID', 'groupID', 'preprocessSpec');

outputFolder = string(fullfile(folder, 'final'));
end

function X = syntheticX(labels)
X = zeros(numel(labels), 1024);
X(:, 1:6) = 0.15 + 0.50 * rand(numel(labels), 6);
X(:, 1) = X(:, 1) + 0.25 * (labels == "woman");
end
