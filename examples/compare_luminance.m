%––– Load your two images (must be same size for SSIM) –––
load('mark_liver.mat');
[I1,~] = prepare_raw(iq);  
load('G:\Shared drives\GaleSunTech\RnD\data\results\rawImageData\compound_freq_rawImageData_windowed_known_shape_pipe_5in_inner leg_11_afe0c828-0a44-4e79-aa31-c5a65076b53b.mat')
[I2,~] = prepare_raw(compound_data);
I2 = double(gather(I2));

% find the minimum (black) value in I2(mask)
minVal = min(I2(:));

% build a mask of everything > minVal
mask = I2 > minVal;


%––– 1. Basic luminance statistics –––
meanLum = [ mean2(I1), mean2(I2(mask)) ];
stdLum  = [ std2(I1),  std2(I2(mask))  ];
minLum  = [ min(I1(:)), min(I2(mask)) ];
maxLum  = [ max(I1(:)), max(I2(mask)) ];

fprintf('Mean luminance:    %.3f vs %.3f\n', meanLum);
fprintf('Std dev luminance: %.3f vs %.3f\n', stdLum);
fprintf('Min/Max:           [%.3f, %.3f] vs [%.3f, %.3f]\n', ...
        minLum(1), maxLum(1), minLum(2), maxLum(2));

%––– 2. Histogram comparison –––
nbins = 256;
h1 = imhist(I1, nbins) / numel(I1);
h2 = imhist(I2(mask), nbins) / numel(I2(mask));

% e.g. Bhattacharyya distance
bhatt = -log( sum( sqrt(h1 .* h2) ) );  

% e.g. correlation
corrHist = corrcoef(h1, h2);
histCorr = corrHist(1,2);

fprintf('Bhattacharyya dist: %.3f\n', bhatt);
fprintf('Histogram corr:     %.3f\n', histCorr);

figure;
subplot(1,2,1), imshow(I1), title('Image 1');
subplot(1,2,2), imshow(I2), title('Image 2');
figure;
bar(linspace(0,1,nbins), h1,'FaceAlpha',.5), hold on
bar(linspace(0,1,nbins), h2,'FaceAlpha',.5)
legend('I1','I2(mask)'), xlabel('Intensity'), ylabel('Normalized freq')
title('Intensity Histograms')

%––– 3. Global structural similarity –––
[ssimVal, ssimMap] = ssim(I1, I2(mask));
fprintf('SSIM index: %.3f\n', ssimVal);

figure; imshow(ssimMap,[]), colorbar
title('Local SSIM map')

%––– 4. Noise‐ and contrast‐metrics (optional) –––
% e.g. SNR = mean / std
snrVals = meanLum ./ stdLum;
fprintf('SNR: %.3f vs %.3f\n', snrVals);

% Michelson contrast = (Imax−Imin)/(Imax+Imin)
michCont = (maxLum - minLum) ./ (maxLum + minLum);
fprintf('Michelson contrast: %.3f vs %.3f\n', michCont);