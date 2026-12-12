function study = runAugmentationStudy(trainMatPath, manifestPath, augmentPath, outputFolder)
%RUNAUGMENTATIONSTUDY Compare normal, brightness and flip in the shared five folds.
%   STUDY = RUNAUGMENTATIONSTUDY(TRAINMATPATH, MANIFESTPATH, AUGMENTPATH, OUTPUTFOLDER)
%   runs runCV six times on the same folds and writes, in OUTPUTFOLDER:
%     augmentation_study.csv   aggregate means and SDs per condition and method
%     augmentation_study.png   AUC and accuracy chart for the slides
%     <condition>/             the full runCV output of each condition (private)
%
%   Experiment A (does training augmentation help?): validation stays original.
%     A0 normal        160 training rows per fold
%     A1 brightness    160 + x0.8 + x1.2 copies = 480 rows
%     A2 flip          160 + mirrored copies    = 320 rows
%   Experiment B (is the normal model robust?): training stays normal.
%     B1 dark          validation images x0.8
%     B2 bright        validation images x1.2
%     B3 flip          validation images mirrored
%   A0 is also the baseline of experiment B.

arguments
    trainMatPath (1,1) string
    manifestPath (1,1) string
    augmentPath (1,1) string
    outputFolder (1,1) string
end
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Study:OutputExists', 'Choose a new output folder for this study.');
end
mkdir(outputFolder);
spec = load(augmentPath, 'augmentSpec').augmentSpec;
conditions = { ...
    "A0_normal",     "A", "normal",     "none",       "original"; ...
    "A1_brightness", "A", "brightness", "brightness", "original"; ...
    "A2_flip",       "A", "flip",       "flip",       "original"; ...
    "B1_dark",       "B", "dark",       "none",       "dark"; ...
    "B2_bright",     "B", "bright",     "none",       "bright"; ...
    "B3_flip",       "B", "flip",       "none",       "flip"};
rows = cell(size(conditions, 1), 1);
for k = 1:size(conditions, 1)
    [id, experiment, label, trainAug, validVariant] = conditions{k, :};
    fprintf('Condition %s ...\n', id);
    results = runCV(trainMatPath, manifestPath, fullfile(outputFolder, id), ...
        'AugmentPath', augmentPath, 'Augmentation', trainAug, ...
        'ValidationVariant', validVariant, 'WriteROCPlot', false);
    s = results.summaryMetrics;
    f = results.foldMetrics;
    nTrain = arrayfun(@(m) max(f.nTrain(f.method == m)), s.method);
    t = table(repmat(id, height(s), 1), repmat(experiment, height(s), 1), ...
        repmat(label, height(s), 1), repmat(trainAug, height(s), 1), ...
        repmat(validVariant, height(s), 1), s.method, nTrain, ...
        s.accuracyMean, s.accuracySD, s.AUCMean, s.AUCSD, ...
        s.featureDimMax, s.numParametersMax, s.trainSecondsMean, s.inferenceSecondsMean, ...
        'VariableNames', {'condition', 'experiment', 'label', 'trainingAugmentation', ...
        'validationVariant', 'method', 'nTrainPerFold', 'accuracyMean', 'accuracySD', ...
        'AUCMean', 'AUCSD', 'featureDimMax', 'numParametersMax', ...
        'trainSecondsMean', 'inferenceSecondsMean'});
    t.darkGain = repmat(spec.darkGain, height(t), 1);
    t.brightGain = repmat(spec.brightGain, height(t), 1);
    rows{k} = t;
end
study = vertcat(rows{:});
writetable(study, fullfile(outputFolder, 'augmentation_study.csv'));
plotStudy(study, fullfile(outputFolder, 'augmentation_study.png'));
disp(study(:, {'condition', 'method', 'nTrainPerFold', 'accuracyMean', 'AUCMean', ...
    'featureDimMax'}))
end

function plotStudy(study, outputFile)
%PLOTSTUDY Mean AUC per method and condition (A0 is the baseline of both panels).
methods = unique(study.method, 'stable');
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1200 520]);
closeFigure = onCleanup(@() close(fig));
try
    theme(fig, 'light');  % batch sessions may default to dark
catch
end
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
for e = ["A", "B"]
    ax = nexttile(layout);
    rowsE = study(study.experiment == e | study.condition == "A0_normal", :);
    conds = unique(rowsE.condition, 'stable');
    values = zeros(numel(methods), numel(conds));
    for c = 1:numel(conds)
        for m = 1:numel(methods)
            values(m, c) = rowsE.AUCMean(rowsE.condition == conds(c) & rowsE.method == methods(m));
        end
    end
    bar(ax, values);
    labels = arrayfun(@(c) rowsE.label(find(rowsE.condition == c, 1)), conds);
    legend(ax, labels, 'Location', 'southoutside', 'Orientation', 'horizontal');
    set(ax, 'XTickLabel', methods);
    ylim(ax, [0.4 1.02]);
    ylabel(ax, 'Mean five-fold AUC');
    if e == "A"
        title(ax, 'A: training augmentation (validation original)');
    else
        title(ax, 'B: perturbed validation (training normal)');
    end
    grid(ax, 'on');
end
exportgraphics(fig, outputFile, 'Resolution', 180);
end
