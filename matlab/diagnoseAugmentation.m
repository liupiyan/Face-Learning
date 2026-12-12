function report = diagnoseAugmentation(trainMatPath, manifestPath, augmentPath, outputFolder)
%DIAGNOSEAUGMENTATION Explain why brightness and flip augmentation hurt.
%   REPORT = DIAGNOSEAUGMENTATION(TRAINMATPATH, MANIFESTPATH, AUGMENTPATH, OUTPUTFOLDER)
%   reuses the shared five folds and writes aggregate tables only (no
%   per-image values) to OUTPUTFOLDER, which must be a private location.
%
%   Training sets per fold (validation is always the original 40 images):
%     A0         160 originals
%     dark       + rounded x0.8 copies          (from AUGMENTPATH)
%     bright     + rounded x1.2 copies
%     both       + dark + bright  (= study condition A1)
%     bothExact  + 0.8*X + 1.2*X computed on the features, no rounding or saturation
%     flip       + mirrored copies (= study condition A2)
%
%   Per training set it records the spectrum of the centred training
%   matrix, the formal PCA + Bayes and LDA + Bayes results, the same models
%   with tiny directions removed (singular value < 1e-3 of the largest), PCA
%   kept at fixed sizes, and where the Bayes log-likelihood ratio comes from.
%   It also checks the perturbed-validation cases (training normal) for dark
%   and flipped validation images.

arguments
    trainMatPath (1,1) string
    manifestPath (1,1) string
    augmentPath (1,1) string
    outputFolder (1,1) string
end
if isfolder(outputFolder) || isfile(outputFolder)
    error('FaceLab:Diagnose:OutputExists', 'Choose a new output folder.');
end
mkdir(outputFolder);
S = load(trainMatPath, 'X');
A = load(augmentPath, 'Xflip', 'Xdark', 'Xbright', 'augmentSpec');
X = S.X;
g = A.augmentSpec;
relTol = 1e-3;

% Rounding / saturation residual of the brightness copies.
noise = table(["dark"; "bright"], [g.darkGain; g.brightGain], ...
    [rms(A.Xdark - g.darkGain * X, 'all'); rms(A.Xbright - g.brightGain * X, 'all')], ...
    [mean(A.Xdark == 0, 'all'); mean(A.Xbright >= 1 - 1e-12, 'all')], ...
    [rms(X - mean(X, 1), 'all'); rms(X - mean(X, 1), 'all')], ...
    'VariableNames', {'variant', 'gain', 'rmsResidualVsExactGain', 'fractionPooledClipped', 'rmsCentredFeature'});

sets = ["A0", "dark", "bright", "both", "bothExact", "flip"];
kList = [20 50 100 159];
spec = {};
models = {};
llr = {};
mlp = {};
pert = {};
for fold = 1:5
    [tr, va] = loadFoldData(trainMatPath, manifestPath, fold);
    t = tr.rowIndex;
    yTr = tr.y(:);
    yVa = va.y(:);
    Xva = va.X;
    for name = sets
        [Xtr, ytr] = buildSet(name, X, A, g, t, yTr);
        % ---- spectrum of the centred training matrix
        s = svd(Xtr - mean(Xtr, 1), 'econ');
        q = rank(Xtr - mean(Xtr, 1));
        nTiny = sum(s(1:q) < relTol * s(1));
        spec{end+1, 1} = table(name, fold, size(Xtr, 1), q, nTiny, s(min(q, 159)) / s(1), ...
            s(q) / s(1), 'VariableNames', {'trainingSet', 'fold', 'nTrain', 'pcaRank', ...
            'nTinyDirections', 'sigma159OverSigma1', 'sigmaLastOverSigma1'}); %#ok<AGROW>

        % ---- PCA + Bayes: formal, tiny directions removed, fixed sizes
        pca = fitPCA(Xtr, ytr);
        Ztr = transformPCA(pca, Xtr);
        Zva = transformPCA(pca, Xva);
        variants = {"PCA+Bayes formal", pca.q; ...
            "PCA+Bayes drop tiny", q - nTiny};
        for k = kList
            if k <= pca.q
                variants(end+1, :) = {"PCA+Bayes k=" + k, k}; %#ok<AGROW>
            end
        end
        for v = 1:size(variants, 1)
            k = variants{v, 2};
            [acc, auc, shareMan] = bayesScore(Ztr(:, 1:k), ytr, Zva(:, 1:k), yVa);
            models{end+1, 1} = table(name, fold, variants{v, 1}, k, acc, auc, shareMan, NaN, NaN, ...
                'VariableNames', {'trainingSet', 'fold', 'model', 'dim', 'accuracy', 'AUC', ...
                'sharePredictedMan', 'ldaTinyWeightShare', 'trainAUC'}); %#ok<AGROW>
        end

        % where the formal PCA + Bayes log-likelihood ratio comes from
        llr{end+1, 1} = llrBreakdown(name, fold, Ztr, ytr, Zva); %#ok<AGROW>

        % ---- LDA + Bayes: formal and with tiny directions removed
        [wFull, tinyShare] = ldaDirection(Xtr, ytr, 0);
        [wTrim, ~] = ldaDirection(Xtr, ytr, relTol);
        mu = mean(Xtr, 1);
        for v = 1:2
            if v == 1
                w = wFull; label = "LDA+Bayes formal";
            else
                w = wTrim; label = "LDA+Bayes drop tiny";
            end
            ztr = (Xtr - mu) * w;
            zva = (Xva - mu) * w;
            [acc, auc, shareMan] = bayesScore(ztr, ytr, zva, yVa);
            models{end+1, 1} = table(name, fold, label, 1, acc, auc, shareMan, ...
                tinyShare * (v == 1), aucOf(ztr, ytr), ...
                'VariableNames', {'trainingSet', 'fold', 'model', 'dim', 'accuracy', 'AUC', ...
                'sharePredictedMan', 'ldaTinyWeightShare', 'trainAUC'}); %#ok<AGROW>
        end

        % ---- PCA + MLP check on the brightness sets only
        if ismember(name, ["both", "bothExact"])
            for v = 1:2
                if v == 1
                    k = pca.q; label = "PCA+MLP formal";
                else
                    k = q - nTiny; label = "PCA+MLP drop tiny";
                end
                [m, ~] = fitMLP(Ztr(:, 1:k), ytr);
                [lab, sc, cn] = predictMLP(m, Zva(:, 1:k));
                pw = sc(:, string(cn) == "woman");
                mlp{end+1, 1} = table(name, fold, string(label), k, ...
                    mean(string(lab(:)) == string(yVa)), aucOf(pw, yVa), ...
                    'VariableNames', {'trainingSet', 'fold', 'model', 'dim', 'accuracy', 'AUC'}); %#ok<AGROW>
            end
        end
    end

    % ---- perturbed validation, training normal (experiment B)
    pca0 = fitPCA(tr.X, yTr);
    Z0 = transformPCA(pca0, tr.X);
    [w0, ~] = ldaDirection(tr.X, yTr, 0);
    mu0 = mean(tr.X, 1);
    z0 = (tr.X - mu0) * w0;
    sdTrain = std(z0);
    for variant = ["original", "dark", "bright", "flip"]
        switch variant
            case "original", V = Xva;
            case "dark",     V = A.Xdark(va.rowIndex, :);
            case "bright",   V = A.Xbright(va.rowIndex, :);
            case "flip",     V = A.Xflip(va.rowIndex, :);
        end
        zv = (V - mu0) * w0;
        [accL, aucL, manL] = bayesScore(z0, yTr, zv, yVa);
        [accP, aucP, manP] = bayesScore(Z0, yTr, transformPCA(pca0, V), yVa);
        shift = mean(zv - (Xva - mu0) * w0) / sdTrain;
        pert{end+1, 1} = table(variant, fold, accL, aucL, manL, shift, accP, aucP, manP, ...
            'VariableNames', {'validation', 'fold', 'ldaBayesAccuracy', 'ldaBayesAUC', ...
            'ldaBayesShareMan', 'ldaScoreShiftInTrainSD', 'pcaBayesAccuracy', ...
            'pcaBayesAUC', 'pcaBayesShareMan'}); %#ok<AGROW>
    end
end

report = struct();
report.noise = noise;
report.spectrum = vertcat(spec{:});
report.models = vertcat(models{:});
report.llr = vertcat(llr{:});
report.mlp = vertcat(mlp{:});
report.perturbed = vertcat(pert{:});
report.modelsMean = groupsummary(report.models, {'trainingSet', 'model'}, 'mean', ...
    {'dim', 'accuracy', 'AUC', 'sharePredictedMan', 'ldaTinyWeightShare', 'trainAUC'});
report.spectrumMean = groupsummary(report.spectrum, 'trainingSet', 'mean', ...
    {'nTrain', 'pcaRank', 'nTinyDirections', 'sigma159OverSigma1', 'sigmaLastOverSigma1'});
report.llrMean = groupsummary(report.llr, 'trainingSet', 'mean', ...
    {'q', 'varRatioDims1to20', 'varRatioDims21to100', 'varRatioDims101to159', ...
    'varRatioDims160up', 'llrFromDims1to50', 'llrFromDims51up', 'shareTailFavoursMan'});
report.mlpMean = groupsummary(report.mlp, {'trainingSet', 'model'}, 'mean', {'dim', 'accuracy', 'AUC'});
report.perturbedMean = groupsummary(report.perturbed, 'validation', 'mean', ...
    {'ldaBayesAccuracy', 'ldaBayesAUC', 'ldaBayesShareMan', 'ldaScoreShiftInTrainSD', ...
    'pcaBayesAccuracy', 'pcaBayesAUC', 'pcaBayesShareMan'});
for f = ["noise", "modelsMean", "spectrumMean", "llrMean", "mlpMean", "perturbedMean"]
    writetable(report.(f), fullfile(outputFolder, f + ".csv"));
    fprintf('\n==== %s\n', f);
    disp(report.(f));
end
save(fullfile(outputFolder, 'diagnosis.mat'), 'report', '-v7');
end

function [Xtr, ytr] = buildSet(name, X, A, g, t, yTr)
base = X(t, :);
switch name
    case "A0",        extra = {};
    case "dark",      extra = {A.Xdark(t, :)};
    case "bright",    extra = {A.Xbright(t, :)};
    case "both",      extra = {A.Xdark(t, :), A.Xbright(t, :)};
    case "bothExact", extra = {g.darkGain * base, g.brightGain * base};
    case "flip",      extra = {A.Xflip(t, :)};
end
Xtr = [base; vertcat(extra{:})];
ytr = repmat(yTr, 1 + numel(extra), 1);
end

function [acc, auc, shareMan] = bayesScore(Ztr, ytr, Zva, yva)
m = fitBayes(Ztr, ytr);
[lab, sc, cn] = predictBayes(m, Zva);
pw = sc(:, string(cn) == "woman");
acc = mean(string(lab(:)) == string(yva(:)));
auc = aucOf(pw, yva);
shareMan = mean(string(lab(:)) == "man");
end

function auc = aucOf(score, y)
% Mann-Whitney AUC with woman as the positive class (ties count half).
pos = score(string(y(:)) == "woman");
neg = score(string(y(:)) == "man");
[P, N] = meshgrid(pos, neg);
auc = mean(P(:) > N(:)) + 0.5 * mean(P(:) == N(:));
end

function [w, tinyShare] = ldaDirection(Xtr, ytr, relTol)
% Same Moore-Penrose direction as fitLDA; relTol > 0 also drops directions
% whose within-class singular value is below relTol times the largest.
isMan = ytr == 'man';
R = [Xtr(isMan, :) - mean(Xtr(isMan, :), 1); Xtr(~isMan, :) - mean(Xtr(~isMan, :), 1)];
[~, Sg, V] = svd(R, 'econ');
s = diag(Sg);
r = sum(s > max(size(R)) * eps(max(s)));
keep = 1:r;
if relTol > 0
    keep = find(s(1:r) >= relTol * s(1));
end
d = (mean(Xtr(~isMan, :), 1) - mean(Xtr(isMan, :), 1))';
c = (V(:, keep)' * d) ./ s(keep) .^ 2;
w = V(:, keep) * c;
tiny = s(keep) < 1e-3 * s(1);
tinyShare = sum(c(tiny) .^ 2) / sum(c .^ 2);
w = w / norm(w);
if (mean(Xtr(~isMan, :), 1) - mean(Xtr(isMan, :), 1)) * w < 0
    w = -w;
end
end

function row = llrBreakdown(name, fold, Ztr, ytr, Zva)
% Per-dimension Gaussian log-likelihood ratio log p(z|man) - log p(z|woman)
% on the validation rows, split into leading and trailing PCA dimensions,
% plus how much larger the validation spread is than the training spread.
isMan = ytr == 'man';
q = size(Ztr, 2);
muM = mean(Ztr(isMan, :), 1);  sdM = std(Ztr(isMan, :), 0, 1);
muW = mean(Ztr(~isMan, :), 1); sdW = std(Ztr(~isMan, :), 0, 1);
L = (-log(sdM) - 0.5 * ((Zva - muM) ./ sdM) .^ 2) - (-log(sdW) - 0.5 * ((Zva - muW) ./ sdW) .^ 2);
ratio = var(Zva, 0, 1) ./ var(Ztr, 0, 1);
band = @(a, b) median(ratio(a:min(b, q)));
r4 = NaN;
if q >= 160
    r4 = band(160, q);
end
tail = sum(L(:, min(51, q):q), 2);
row = table(name, fold, q, band(1, 20), band(21, 100), band(101, 159), r4, ...
    mean(abs(sum(L(:, 1:min(50, q)), 2))), mean(abs(tail)), mean(tail > 0), ...
    'VariableNames', {'trainingSet', 'fold', 'q', 'varRatioDims1to20', 'varRatioDims21to100', ...
    'varRatioDims101to159', 'varRatioDims160up', 'llrFromDims1to50', 'llrFromDims51up', ...
    'shareTailFavoursMan'});
end
