function hr = main(imgPath, bufferSize, bufferShift, fps, hrFrequencyRange)
%%%%%%%%%%%%%%%%%%%%%%%%%
% function hr = main(imgPath, bufferSize, bufferShift, fps, hrFrequencyRange)
% ex.: hr = main('../img', 30, 1, 60, [0.8 4])
%
% Task: To compute HR from set of images
% 
% Inputs:
%	-imgPath: path where images are located
%	-bufferSize: size of the image buffer to process in second
%	-bufferShift: temporal shift of the buffer to process in second
%	-fps: number of frames per second (in Hz)
%	-hrFrequencyRange: frenquency range in Hz to look for heart rate signal
%
% Outputs:
%	-hr: heart rate values over time in bpm
%
%  Note: images were extracted with the following command: ffmpeg -i "video.mkv" ../img/gg_%04d.png
%
% Author: Guillaume Gibert, guillaume.gibert@ecam.fr
% Date: 05/02/2024
%%%%%%%%%%%%%%%%%%%%%%%%%

% internal variables
bAreImagesToProcess = 1;
iCurrentImageIndex = 1;
iCurrentBufferIndex = 1;
rgb = []; % buffer of r, g, b values
bIsBufferInConstruction = 1;
hr = [];

% listing all available images
listImg = dir([imgPath  '/*.png']);
totalNumberOfImages = length(listImg);

% Precompute spatial averages (r,g,b) for all images so we can process
% the whole image set at once with sliding buffers.
rgbAll = zeros(totalNumberOfImages, 3);
for ii = 1:totalNumberOfImages
	mRawImg = imread([imgPath '/' listImg(ii).name]);
	[x, y, width, height] = faceDetection(mRawImg);
	[r, g, b] = spatialAverage(mRawImg, x, y, width, height);
	rgbAll(ii, :) = [r g b];
end

% Process the precomputed RGB values using sliding buffers
bufferLen = bufferSize * fps;
shiftLen = bufferShift * fps;
iCurrentBufferIndex = 1;
while true
	startIdx = (iCurrentBufferIndex-1) * shiftLen + 1;
	endIdx = startIdx + bufferLen - 1;
	if endIdx > totalNumberOfImages
		break;
	end

	rgbWindow = rgbAll(startIdx:endIdx, :);

	% determines the temporal average and standard deviation of the buffer signals
	[avgRGB, stdRGB] = determineAvgStd(rgbWindow);

	% normalises the rgb buffer
	rgbNorm = normalizeSignals(rgbWindow, avgRGB, stdRGB);

	% applies ICA
	[signalOut, components] = applyICA(rgbNorm, 2);
	% use ICA output (pulse-like component) for spectral analysis

	% computes power spectrum on ICA-extracted signal
	[f, powerSpectrum] = computePowerSpectrum(signalOut, fps, hrFrequencyRange, 0);

    % computes power spectrum on blue signal
    %[f, powerSpectrum] = computePowerSpectrum(rgbNorm(:,1), fps, hrFrequencyRange, 0);

    % computes power spectrum on green signal
    %[f, powerSpectrum] = computePowerSpectrum(rgbNorm(:,2), fps, hrFrequencyRange, 0);

    % computes power spectrum on red signal
    %[f, powerSpectrum] = computePowerSpectrum(rgbNorm(:,3), fps, hrFrequencyRange, 0);

	% finds the peak in a given frequency range and determines the HR frequency
	hrBPM = findPeak(f, powerSpectrum, hrFrequencyRange);

	% displays HR
	%% TO BE CHOSEN
	fprintf('\nHeart rate = %d bpm\n', hrBPM)

	% stores current HR
	hr = [hr; hrBPM];

	iCurrentBufferIndex = iCurrentBufferIndex + 1;
end

% plots HR evolution over time
figure;
plot(hr);
mean(hr)
xlabel('time (shiftBuffer)');
ylabel('Heart Rate (bpm)');

