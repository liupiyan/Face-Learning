function packageFolder = prepareTestData(testRoot, varargin)
%PREPARETESTDATA Build the independent official test package from an image folder.
%   prepareTestData()                              pick folders interactively
%   prepareTestData(testRoot, outputRoot)          labels from filenames, or none
%   prepareTestData(testRoot, labelFile, outputRoot)  labels from a private CSV
%
% Labels come from, in order: a CSV with sourceFile and label columns; filenames
% that all start with man or woman (for example man_01.png); otherwise the package
% is unlabeled and runFinalTest writes per-image scores without accuracy or AUC.
packageFolder = '';
labelFile = "";
if nargin == 0
    testRoot = uigetdir(pwd, 'Select the folder containing the 100 official test images');
    if isequal(testRoot, 0)
        return;
    end
    [name, folder] = uigetfile('*.csv', ...
        'Optional: select a test label CSV (Cancel to read labels from filenames)');
    if ~isequal(name, 0)
        labelFile = string(fullfile(folder, name));
    end
    outputRoot = selectFaceOutputFolder();
    if isequal(outputRoot, 0)
        return;
    end
elseif nargin == 2
    outputRoot = varargin{1};
elseif nargin == 3
    labelFile = string(varargin{1});
    outputRoot = varargin{2};
else
    error('FaceLab:TestArguments', ...
        'Supply the test folder and private output folder, with an optional label CSV between them.');
end
if strlength(labelFile) == 0 && nargin == 3
    error('FaceLab:MissingTestLabels', 'Select a private CSV containing official test labels.');
end
packageFolder = buildFaceDataset(testRoot, outputRoot, labelFile);
S = load(fullfile(packageFolder, 'test_dataset.mat'), 'y');
[~, name] = fileparts(packageFolder);
if all(isundefined(S.y))
    fprintf('Unlabeled test package created in %s. Scores only; no accuracy or AUC.\n', name);
else
    fprintf('Official test package created in %s. X is 100 x 1024.\n', name);
end
end
