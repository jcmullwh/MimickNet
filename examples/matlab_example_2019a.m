% Copyright Ouwen Huang 2019 

% Licensed under the Apache License, Version 2.0 (the "License");
% you may not use this file except in compliance with the License.
% You may obtain a copy of the License at

%     http://www.apache.org/licenses/LICENSE-2.0

% Unless required by applicable law or agreed to in writing, software
% distributed under the License is distributed on an "AS IS" BASIS,
% WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
% See the License for the specific language governing permissions and
% limitations under the License.


% Requires Computer Vision ToolBox
% Requires Deep Learning Toolbox
% Requires Parallel Computing Toolbox
% Requires the Deep Learning Toolbox Importer for Keras Models support package. To install this support package, use the Add-On Explorer
% Due to compatibilty issues of keras with matlab, please contact ouwen.huang@duke.edu for the matlab compatible version.


%%

figure;
load('mark_liver.mat');
pre_iq = abs(iq); % Real data only
%%

% Scan conversion

%   cart = scanConvert(polarImage, struct( ...
%           'initial_radius', 0, 'final_radius', 512, ...
%           'initial_angle', -pi/4, 'final_angle',  pi/4));

% phantom:
imagingParams.initial_radius = 310.6903830835358;
imagingParams.final_radius = 1046.6903830835358;
imagingParams.initial_angle = -0.4341506514335895;
imagingParams.final_angle = 0.4341506514335895;

%{
imagingParams.initial_radius = 574.791280148423;
imagingParams.final_radius = 2382.7912801484226;
imagingParams.initial_angle = -0.4341506514335895;
imagingParams.final_angle = 0.4341506514335895;
%}

norm_iq = pre_iq;
conv_iq = pre_iq;

% Clip to -80, normalize to [0,1], and pad to be divisible by 16
norm_iq = 20*log10(norm_iq/max(norm_iq(:))); 
norm_iq(norm_iq <-80) = -80;
norm_iq = (norm_iq - min(norm_iq(:)))/(max(norm_iq(:)) - min(norm_iq(:)));
norm_iq = make_shape(norm_iq, 16);

raw_iq = abs(conv_iq);
raw_iq = 20*log10(raw_iq/max(raw_iq(:))); 
raw_iq(raw_iq <-50) = -50;
raw_iq = (raw_iq - min(raw_iq(:)))/(max(raw_iq(:)) - min(raw_iq(:)));
raw_iq = make_shape(raw_iq, 16);

raw_iq = scanConvert(raw_iq, imagingParams);


% Plot Delay and Sum
subplot(1,2,1);
imagesc(raw_iq);
colormap gray;
set(gca,'XColor', 'none','YColor','none')
title('Delay and Sum');

% Plot MimickNet
subplot(1,2,2);
% 65 fps on Titan V for 300k pixels
% 6.2 fps on 4 core cpu for 300k pixels
% Note, this may take some time (60s) for the very first initialization.

% Dimensions:

Fs = acq_params.fs;
num_channels = acq_params.num_channels;
rx_pos = acq_params.rx_pos;
tx_post = acq_params.tx_pos;
num_samples = acq_params.num_samples;

rx_width = abs(rx_pos(1,1))+abs(rx_pos(128,1));

iq_size = size(iq);

pixel_width = rx_width/iq_size(2);
pixel_height = 1540 / Fs  * 2;

image_height = pixel_height * iq_size(1);
image_width = pixel_width * iq_size(2);

%%
net = importKerasNetwork('mimicknet_matlab.h5', ...
                         'OutputLayerType', 'regression', ...
                         'ImageInputSize', size(norm_iq))

for i = 1:4
    tic
    predicted = predict(net, norm_iq, 'ExecutionEnvironment', 'gpu');
    converted_predicted = scanConvert(predicted, imagingParams);
    imagesc(converted_predicted);
    toc
end
colormap gray;
set(gca,'XColor', 'none','YColor','none')
title('MimickNet');
