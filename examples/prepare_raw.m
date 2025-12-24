function [norm_iq,raw_iq] = prepare_raw(iq)
%PREPARE_RAW Summary of this function goes here
%   Detailed explanation goes here
    norm_iq = abs(iq); % Real data only
    
    % Clip to -80, normalize to [0,1], and pad to be divisible by 16
    norm_iq = 20*log10(norm_iq/max(norm_iq(:))); 
    norm_iq(norm_iq <-80) = -80;
    norm_iq = (norm_iq - min(norm_iq(:)))/(max(norm_iq(:)) - min(norm_iq(:)));
    norm_iq = make_shape(norm_iq, 16);
    
    raw_iq = abs(iq);
    raw_iq = 20*log10(raw_iq/max(raw_iq(:))); 
    raw_iq(raw_iq <-50) = -50;
    raw_iq = (raw_iq - min(raw_iq(:)))/(max(raw_iq(:)) - min(raw_iq(:)));
    raw_iq = make_shape(raw_iq, 16);
end

