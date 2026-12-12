function checkPrivateFolder(folder, repoRoot)
%CHECKPRIVATEFOLDER Stop if FOLDER could let private data enter Git.
%   A folder outside REPOROOT is accepted. A folder inside it is accepted
%   only when Git ignores it (for example train/ in .gitignore). If the
%   copy is not a Git repository or Git is unavailable, nothing can be
%   committed from it, so the folder is accepted with a warning.
folder = char(folder);
repoRoot = char(repoRoot);
inside = startsWith(lower([folder, filesep]), lower([repoRoot, filesep]));
if ~inside
    return;
end
[status, ~] = system(sprintf('git -C "%s" check-ignore -q "%s"', repoRoot, folder));
if status == 0
    return;
elseif status == 1
    error('FaceLab:PrivateFolderTracked', ...
        ['The selected folder is inside the repository but not ignored by Git. ', ...
         'Choose a folder listed in .gitignore (for example train) or one outside the repository.']);
else
    warning('FaceLab:GitUnavailable', ...
        'Git could not check this folder; make sure its contents are never committed.');
end
end
