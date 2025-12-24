function cartImg = scanConvert(polImg, ele)
%SCANCONVERT  Polar → Cartesian scan‑conversion (bilinear, like Python order=1)
%
%   cartImg = scanConvert(polImg, ele)
%
%   polImg : rows = radii, cols = angles     (double, single, gpuArray OK)
%   ele    : struct with fields
%              initial_radius  (pixels)
%              final_radius    (pixels, *exclusive*)
%              initial_angle   (rad)
%              final_angle     (rad)
%
%   cartImg : Cartesian image, x → cols, y → rows
%
%   Requires only the Image Processing Toolbox (pol2cart, interp2).

% ---------- input parameters ---------------------------------------------
ir = ele.initial_radius;
fr = ele.final_radius;
ia = ele.initial_angle;
fa = ele.final_angle;

[nR, nA] = size(polImg);

rVec = linspace(ir, fr, nR).';   % column‑vector – one entry per *row*
tVec = linspace(ia, fa, nA)*-1;     % row‑vector    – one entry per *column*

% ---------- choose Cartesian grid ----------------------------------------
% Square pixels using the native radial step:
dr   = mean(diff(rVec));         % native radial spacing  (≈ Cartesian pix size)
xMax =  fr;                      % keep only radii ≤ final_radius
xMin =  0;                       % Python drops radii < ir  — start at ir later
yMax =  fr;
x = xMin : dr : xMax;            % columns
y =-fr   : dr : fr;              % rows (down = +ve so invert sign)

[xGrid, yGrid] = meshgrid(x, y);

% ---------- map (x,y) → (r,θ) -------------------------------------------
rGrid = hypot(xGrid, yGrid);
tGrid = atan2(-yGrid, xGrid);    % invert y so +y points *down* like images

% put θ into 0…2π to match tVec range ----------------------------
%tGrid = mod(tGrid, 2*pi);
%tVec  = mod(tVec , 2*pi);
%if any(diff(tVec) < 0)           % unwrap if the interval crosses 0
%    tVec(tVec < tVec(1)) = tVec(tVec < tVec(1)) + 2*pi;
%end

% ---------- bilinear interpolation --------------------------------------
cartImg = interp2( tVec, rVec, polImg, ...   % source grid
                   tGrid, rGrid, ...         % query points
                   'linear', 0);             % outside = 0

% ---------- mimic Python’s   image[:, int(irad):]  -----------------------
nTrim = floor(ir / dr);          % columns that correspond to r < ir
if nTrim > 0
    cartImg(:, 1:nTrim) = [];
end

cartImg = cartImg.';

nonZero = any(cartImg, 1);                % rows with data
cartImg = cartImg(:,nonZero);

end
