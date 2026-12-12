function study = runPreprocessSensitivity(trainRoot, matPath, dataManifestPath, foldManifestPath, outputFolder)
%RUNPREPROCESSSENSITIVITY Rerun the five folds with only the preprocessing changed.
%   STUDY = RUNPREPROCESSSENSITIVITY(TRAINROOT, MATPATH, DATAMANIFESTPATH,
%   FOLDMANIFESTPATH, OUTPUTFOLDER) rebuilds the training features from the
%   private PNGs for 12 preprocessing variants and runs runCV on each with the
%   same fold manifest and the same method settings.
%
%   Block size   16, 20, 32, 40 pixels  (grids 40x40, 32x32, 20x20, 16x16)
%   Colour       rgbMean   mean of the block's R, G and B values (formal rule)
%                rgb2gray  MATLAB rgb2gray weights, then the block mean
%                rgb3      one block mean per channel, concatenated [R G B]
%
%   This is a sensitivity analysis. It is NOT used to choose the formal
%   preprocessing: the formal X stays 20x20 rgbMean (1,024 features), and
%   picking a variant by these five-fold scores would bias them upward.
%
%   OUTPUTFOLDER (new, private) receives:
%     preprocess_sensitivity.csv   aggregate means and SDs per variant and method
%     preprocess_sensitivity.png   AUC and accuracy chart
%     data/<variant>.mat           private features of each variant
%     <variant>/                   full runCV output of each variant (private)

arguments
    trainRoot (1,1) string
    matPath (1,1) string
    dataManifestPath (1,1) string
    foldManifestPath (1,1) string
    outputFolder (1,1) string
end
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Sensitivity:OutputExists', 'Choose a new output folder for this study.');
end
S = load(matPath, 'X', 'y', 'sampleID', 'groupID', 'preprocessSpec');
validateTrainDataset(S.X, S.y, S.sampleID, S.groupID);
options = detectImportOptions(dataManifestPath, 'TextType', 'string');
options = setvartype(options, {'sampleID', 'sourceFile'}, 'string');
manifest = readtable(dataManifestPath, options);
if ~isequal(string(S.sampleID(:)), manifest.sampleID(:))
    error('FaceLab:Sensitivity:Misaligned', 'data_manifest.csv rows do not match MATPATH.');
end

blocks = [16 20 32 40];
colours = ["rgbMean", "rgb2gray", "rgb3"];
n = size(S.X, 1);
features = cell(numel(blocks), numel(colours));
for b = 1:numel(blocks)
    for c = 1:numel(colours)
        grid = 640 / blocks(b);
        features{b, c} = zeros(n, grid^2 * (1 + 2 * (colours(c) == "rgb3")));
    end
end
for k = 1:n
    I = readFaceImage(fullfile(char(trainRoot), char(manifest.sourceFile(k))));
    for b = 1:numel(blocks)
        for c = 1:numel(colours)
            features{b, c}(k, :) = poolVariant(I, blocks(b), colours(c));
        end
    end
end
baseline = features{blocks == 20, colours == "rgbMean"};
if max(abs(baseline - S.X), [], 'all') > 1e-12
    error('FaceLab:Sensitivity:BaselineMismatch', ...
        'The 20x20 rgbMean variant does not reproduce the stored features.');
end

mkdir(outputFolder);
mkdir(fullfile(outputFolder, 'data'));
rows = cell(numel(features), 1);
k = 0;
for b = 1:numel(blocks)
    for c = 1:numel(colours)
        k = k + 1;
        id = sprintf('b%02d_%s', blocks(b), colours(c));
        X = features{b, c};
        y = S.y; sampleID = S.sampleID; groupID = S.groupID;
        preprocessSpec = S.preprocessSpec;
        preprocessSpec.version = "sensitivity-" + id;
        preprocessSpec.blockSize = blocks(b);
        preprocessSpec.grid = 640 / blocks(b);
        preprocessSpec.colour = colours(c);
        preprocessSpec.featureCount = size(X, 2);
        variantPath = fullfile(outputFolder, 'data', [id '.mat']);
        save(variantPath, 'X', 'y', 'sampleID', 'groupID', 'preprocessSpec', '-v7');
        fprintf('Variant %s (%d features) ...\n', id, size(X, 2));
        results = runCV(variantPath, foldManifestPath, fullfile(outputFolder, id), ...
            'FeatureCount', size(X, 2), 'WriteROCPlot', false);
        s = results.summaryMetrics;
        r = results.reductionSummary;
        pcaDim = arrayfun(@(m) max(r.outputDim(r.reducer == "PCA")), s.method);
        t = table(repmat(string(id), height(s), 1), repmat(blocks(b), height(s), 1), ...
            repmat(640 / blocks(b), height(s), 1), repmat(colours(c), height(s), 1), ...
            repmat(size(X, 2), height(s), 1), s.method, ...
            s.accuracyMean, s.accuracySD, s.AUCMean, s.AUCSD, ...
            s.featureDimMax, s.numParametersMax, pcaDim, ...
            'VariableNames', {'variant', 'blockSize', 'grid', 'colour', 'inputDim', ...
            'method', 'accuracyMean', 'accuracySD', 'AUCMean', 'AUCSD', ...
            'featureDimMax', 'numParametersMax', 'pcaDimMax'});
        rows{k} = t;
    end
end
study = vertcat(rows{:});
writetable(study, fullfile(outputFolder, 'preprocess_sensitivity.csv'));
plotStudy(study, blocks, colours, fullfile(outputFolder, 'preprocess_sensitivity.png'));
disp(study(:, {'variant', 'inputDim', 'method', 'accuracyMean', 'AUCMean'}))
end

function row = poolVariant(I, blockSize, colour)
%POOLVARIANT Block-average one 640x640 RGB image; row-major like poolFaceImage.
grid = 640 / blockSize;
switch colour
    case "rgbMean"
        image = double(I) / 255;
        channels = 1;
        pooled = squeeze(mean(mean(mean(reshape(image, ...
            [blockSize, grid, blockSize, grid, 3]), 1), 3), 5));
    case "rgb2gray"
        image = rgb2gray(double(I) / 255);
        channels = 1;
        pooled = squeeze(mean(mean(reshape(image, ...
            [blockSize, grid, blockSize, grid]), 1), 3));
    case "rgb3"
        image = double(I) / 255;
        channels = 3;
        pooled = squeeze(mean(mean(reshape(image, ...
            [blockSize, grid, blockSize, grid, 3]), 1), 3));   % grid x grid x 3
end
parts = cell(1, channels);
for ch = 1:channels
    g = pooled(:, :, ch).';
    parts{ch} = g(:).';
end
row = [parts{:}];
end

function plotStudy(study, blocks, colours, outputFile)
methods = unique(study.method, 'stable');
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100 100 1400 520]);
closeFigure = onCleanup(@() close(fig));
try
    theme(fig, 'light');
catch
end
layout = tiledlayout(fig, 1, numel(methods), 'TileSpacing', 'compact');
for m = 1:numel(methods)
    ax = nexttile(layout);
    hold(ax, 'on');
    for c = 1:numel(colours)
        v = arrayfun(@(b) study.AUCMean(study.method == methods(m) & ...
            study.blockSize == b & study.colour == colours(c)), blocks);
        plot(ax, 1:numel(blocks), v, '-o', 'DisplayName', colours(c), 'LineWidth', 1.4);
    end
    yline(ax, 0.5, ':', 'Color', [0.5 0.5 0.5], 'HandleVisibility', 'off');  % chance
    set(ax, 'XTick', 1:numel(blocks), 'XTickLabel', compose('%d px', blocks));
    ylim(ax, [0 1.02]);  % PCA + Bayes falls below chance on coarse grids
    title(ax, methods(m));
    ylabel(ax, 'Mean five-fold AUC');
    grid(ax, 'on');
    if m == 1
        legend(ax, 'Location', 'southwest');
    end
end
exportgraphics(fig, outputFile, 'Resolution', 180);
end
