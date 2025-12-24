%––– Load your two images (must be same size for SSIM) –––
load('mark_liver.mat');
[ref1,~] = prepare_raw(iq);  
load('mark_kidney.mat');
[ref2,~] = prepare_raw(iq);  
load('phantom.mat');
[ref3,~] = prepare_raw(iq); 
load('G:\Shared drives\GaleSunTech\RnD\data\results\rawImageData\compound_freq_rawImageData_windowed_known_shape_pipe_5in_inner leg_11_afe0c828-0a44-4e79-aa31-c5a65076b53b.mat')
[I1,~] = prepare_raw(image_data);
I1 = double(gather(I1));


refImgs = {ref1,ref2,ref3};
opts  = struct("method","combined","verbose",true);

[aligned, stats] = alignLuminance(I1,refImgs,"method","combined","verbose",true);