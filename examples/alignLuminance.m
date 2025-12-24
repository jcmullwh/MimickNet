function [aligned, stats] = alignLuminance(img, refImgs, opts)
%ALIGNLUMINANCE  Standardise and analyse B-mode image luminance.
%
%   [Y, S] = ALIGNLUMINANCE(X, REF) returns the luminance-aligned image Y
%   and stats S. REF is a cell array of reference frames (any size).
%   All inputs may be double, single, or integer types in linear [0 1] or dB.
%
%   [...] = ALIGNLUMINANCE(..., OPTS) supports name-values:
%       clip      – 1x2 double, dB window before matching  (default [-80 0])
%       method    – "gain" | "histmatch" | "combined"  (default "histmatch")
%       nbins     – positive integer, histogram bins    (default 256)
%       useGPU    – logical, run on GPU if available      (default false)
%       verbose   – logical, display summary line         (default true)
%
%   Stats fields:
%       before.mean, before.median, before.std
%       after.mean,  after.median,  after.std
%       ref.mean,    ref.median,    ref.std
%       gainApplied             – gain factor applied
%       histDivergence          – 1-Wasserstein distance ×1e3
%
%   Example:
%       opts = struct("method","combined","verbose",false);
%       [Y, S] = alignLuminance(X, {ref1,ref2}, opts);
%       fprintf('Gain %.3f, Δhist %.2f\n', S.gainApplied, S.histDivergence);

arguments
    img                            {mustBeNumeric, mustBeReal}
    refImgs                        % validated below
    opts.clip      (1,2) double    = [-80 0]
    opts.method    (1,1) string    {mustBeMember(opts.method,["gain","histmatch","combined"])} = "histmatch"
    opts.nbins     (1,1) double    {mustBeInteger, mustBePositive} = 256
    opts.useGPU    (1,1) logical   = false
    opts.verbose   (1,1) logical   = true
end

% Validate refImgs
if ~iscell(refImgs)
    error('REFIMGS must be a cell array of images.');
end

% GPU setup
useGPU = opts.useGPU && gpuDeviceCount>0;
if useGPU
    castf = @(x) gpuArray(cast(x,'double'));
else
    castf = @(x) double(x);
end
img     = castf(img);
refImgs = cellfun(castf, refImgs, 'UniformOutput', false);

% Preprocess to [0,1]
imgLin  = preprocess(img, opts.clip);
preRefs = cellfun(@(x) preprocess(x, opts.clip), refImgs, 'UniformOutput', false);
% Convert each reference image to a column vector before concatenating
refVecs = cellfun(@(x) reshape(x, [], 1), preRefs, 'UniformOutput', false);
vectRef = vertcat(refVecs{:});
vectRef = vertcat(preRefs{:});

% Choose alignment method
gain = 1;
switch opts.method
    case "gain"
        [alignedLin, gain] = gainMatch(imgLin, mean(vectRef));
    case "histmatch"
        alignedLin = histMatch(imgLin, vectRef, opts.nbins);
    case "combined"
        [tmp, gain]  = gainMatch(imgLin, mean(vectRef));
        alignedLin   = histMatch(tmp, vectRef, opts.nbins);
end

% Gather & rescale to original domain
if useGPU, alignedLin = gather(alignedLin); end
aligned = scaleBack(alignedLin, img, opts.clip);

% Compute stats
before = basicStats(imgLin(:));
% Split to avoid invalid function indexing
tmpAfter = preprocess(aligned, opts.clip);
after    = basicStats(tmpAfter(:));
refS     = basicStats(vectRef);
dist     = wasserstein(imgLin(:), vectRef) * 1e3;

stats = struct('before',before, 'after',after, 'ref',refS, ...
               'gainApplied',gain, 'histDivergence',dist);

% Verbose output
if opts.verbose
    fprintf('Gain %.3f | mean %.3f→%.3f | Δhist %.1f×10^-3\n', ...
        gain, before.mean, after.mean, dist);
end
end

%% Helper functions
function out = preprocess(in, clipRange)
    if max(in(:))>1 || min(in(:))<0
        in = 20*log10(abs(in)+eps);
    end
    in  = min(max(in,clipRange(1)), clipRange(2));
    out = (in - clipRange(1)) / diff(clipRange);
end

function [out, g] = gainMatch(img, refMean)
    g   = refMean / (mean(img(:)) + eps);
    out = min(max(img * g, 0), 1);
end

function out = histMatch(img, refVec, nb)
    out = imhistmatch(img, reshape(refVec, [], 1), nb, Method="interpolated");
end

function out = scaleBack(in, tmpl, clipRange)
    if max(tmpl(:))>1 || min(tmpl(:))<0
        out = in * diff(clipRange) + clipRange(1);
    else
        out = in;
    end
    out = cast(out, 'like', tmpl);
end

function s = basicStats(x)
    s.mean   = gather(mean(x));
    s.median = gather(median(x));
    s.std    = gather(std(x));
end

function d = wasserstein(a, b)
    a = sort(gather(a)); b = sort(gather(b));
    n = numel(a); m = numel(b);
    q = linspace(0,1,max(n,m)).';
    aqi = interp1((0:n-1)/(n-1), a, q);
    bqi = interp1((0:m-1)/(m-1), b, q);
    d   = mean(abs(aqi - bqi));
end
