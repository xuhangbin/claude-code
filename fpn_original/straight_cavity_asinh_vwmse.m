clear;
clc;
close all;

rng(2026,'twister');

%% =========================================================
% Deep FPN
% 频率 100:1:700 Hz
% asinh 后按六个分量分别标准化
% 标准化空间里的 VW-MSE
% 前 5 个 epoch 线性升温，之后每个 mini-batch 余弦退火
% 全局梯度范数裁剪到 1
% 每次重新生成 TMM 数据
%% =========================================================

%% 1. Settings

cfg.Ns = 40000;
cfg.f = (100:1:700)';
cfg.fMin = 100;
cfg.fMax = 700;

cfg.epochs = 100;
cfg.batchGeometries = 16;

cfg.learnRate = 3e-4;
cfg.minLearnRate = 1e-6;
cfg.warmupEpochs = 5;
cfg.patience = 20;
cfg.gradClip = 1;

cfg.peakScale = 2;
cfg.weightMax = 5;

cfg.dataFile = 'TMM_LHS40000_1Hz.mat';
cfg.modelFile = 'FPN_Asinh_VWMSE_1Hz.mat';

cfg.useGPU = false;

try
    cfg.useGPU = gpuDeviceCount > 0;
catch
end

fprintf('========================================\n');
fprintf('Deep FPN + asinh + per-channel VW-MSE\n');
fprintf('========================================\n');
fprintf('GPU: %d\n',cfg.useGPU);

%% 2. Geometry bounds, mm

bounds = [
    0.2 8
    0.2 8
    0.2 8
    20 80
    20 80
];

%% 3. Physical parameters

phys.rho0 = 1.29;
phys.c0 = 343;
phys.eta = 1.89e-5;
phys.t = [2 2 2]*1e-3;
phys.panelArea = (30e-3)^2;
phys.nHoles = [1 1 1];

%% 4. Regenerate LHS and TMM data

fprintf('\nGenerating %d LHS geometries...\n',cfg.Ns);

U = zeros(cfg.Ns,5);

for j = 1:5
    U(:,j) = (randperm(cfg.Ns)'-rand(cfg.Ns,1))/cfg.Ns;
end

G = bounds(:,1)'+U.*(bounds(:,2)-bounds(:,1))';
clear U;

f = cfg.f(:);
Ns = size(G,1);
nf = numel(f);
Yraw = zeros(Ns,nf,6,'single');

fprintf('Calculating TMM admittance...\n');
tic;

for k = 1:Ns

    [Y11,Y12,Y22] = tmmAdmittance(G(k,:),f,phys);

    Yraw(k,:,1) = single(real(Y11));
    Yraw(k,:,2) = single(real(Y12));
    Yraw(k,:,3) = single(real(Y22));
    Yraw(k,:,4) = single(imag(Y11));
    Yraw(k,:,5) = single(imag(Y12));
    Yraw(k,:,6) = single(imag(Y22));

    if mod(k,1000)==0
        fprintf('TMM: %d/%d\n',k,Ns);
    end

end

fprintf('TMM calculation time: %.2f s\n',toc);

if ~all(isfinite(Yraw(:)))
    error('TMM data contains NaN or Inf.');
end

if any(diff(f)<=0)
    error('Frequency must be strictly increasing.');
end

save(cfg.dataFile,'G','f','Yraw','phys','bounds','-v7.3');

fprintf('TMM data saved: %s\n',cfg.dataFile);
fprintf('Geometries: %d\n',Ns);
fprintf('Frequency: %.1f-%.1f Hz, %d points, step %.1f Hz\n', ...
    f(1),f(end),nf,f(2)-f(1));

%% 5. Dataset split

ids = randperm(Ns);

nTrain = floor(0.70*Ns);
nVal = floor(0.15*Ns);

idTrain = ids(1:nTrain);
idVal = ids(nTrain+1:nTrain+nVal);
idTest = ids(nTrain+nVal+1:end);

fprintf('\nTraining: %d\n',numel(idTrain));
fprintf('Validation: %d\n',numel(idVal));
fprintf('Testing: %d\n',numel(idTest));

%% 6. Input normalization from the training split

Xmin = [min(G(idTrain,:),[],1),min(f)];
Xmax = [max(G(idTrain,:),[],1),max(f)];
Xspan = max(Xmax-Xmin,1e-12);

%% 7. asinh, then per-channel standardization

fprintf('\nApplying asinh and per-channel standardization...\n');

names = {
    'Re(Y11)'
    'Re(Y12)'
    'Re(Y22)'
    'Im(Y11)'
    'Im(Y12)'
    'Im(Y22)'
};

Ymu = zeros(1,6);
Ysigma = ones(1,6);
Z = zeros(size(Yraw),'single');

for c = 1:6

    a = asinh(double(Yraw(:,:,c)));
    trainValues = a(idTrain,:);

    Ymu(c) = mean(trainValues(:));
    Ysigma(c) = std(trainValues(:));

    if Ysigma(c)<1e-8
        Ysigma(c) = 1;
    end

    Z(:,:,c) = single((a-Ymu(c))/Ysigma(c));

    fprintf('%-9s mu=%9.4g  sigma=%9.4g\n', ...
        names{c},Ymu(c),Ysigma(c));

end

if ~all(isfinite(Z(:)))
    error('Standardized targets contain NaN or Inf.');
end

%% 8. Network

layers = [
    featureInputLayer(6, ...
        'Normalization','none','Name','input')

    fullyConnectedLayer(300,'Name','fc1')
    reluLayer('Name','relu1')

    fullyConnectedLayer(500,'Name','fc2')
    reluLayer('Name','relu2')

    fullyConnectedLayer(500,'Name','fc3')
    reluLayer('Name','relu3')

    fullyConnectedLayer(500,'Name','fc4')
    reluLayer('Name','relu4')

    fullyConnectedLayer(500,'Name','fc5')
    reluLayer('Name','relu5')

    fullyConnectedLayer(100,'Name','fc6')
    reluLayer('Name','relu6')

    fullyConnectedLayer(6,'Name','output')
];

net = dlnetwork(layers);

%% 9. Adam and learning-rate schedule

avgGrad = [];
avgSqGrad = [];
iteration = 0;

trainLoss = nan(cfg.epochs,1);
valLoss = nan(cfg.epochs,1);
lrHistory = nan(cfg.epochs,1);

bestVal = inf;
bestEpoch = 0;
bestLearnables = snapshotLearnables(net.Learnables);

cfg.stepsPerEpoch = ceil(numel(idTrain)/cfg.batchGeometries);
cfg.totalIterations = cfg.stepsPerEpoch*cfg.epochs;
lrIteration = nan(cfg.totalIterations,1);

fprintf('\n========================================\n');
fprintf('Starting training...\n');
fprintf('Mini-batches per epoch: %d\n',cfg.stepsPerEpoch);
fprintf('Frequency points per geometry: %d\n',nf);
fprintf('========================================\n');

%% 10. Training

for epoch = 1:cfg.epochs

    epochTimer = tic;

    shuffled = idTrain(randperm(numel(idTrain)));

    lossSum = 0;
    sampleCount = 0;

    for first = 1:cfg.batchGeometries:numel(shuffled)

        group = shuffled(first:min( ...
            first+cfg.batchGeometries-1,numel(shuffled)));

        [X,T] = makeBatch(group,G,f,Z,Xmin,Xspan);

        dlX = dlarray(X,'CB');
        dlT = dlarray(T,'CB');

        if cfg.useGPU
            dlX = gpuArray(dlX);
            dlT = gpuArray(dlT);
        end

        [loss,grad] = dlfeval( ...
            @modelGradients,net,dlX,dlT,cfg);

        lossValue = double(gather(extractdata(loss)));

        if ~isfinite(lossValue)
            error('Training loss is NaN or Inf at epoch %d.',epoch);
        end

        grad = clipGradientTable(grad,cfg.gradClip);

        iteration = iteration+1;
        currentLR = scheduledLearningRate(iteration,cfg);
        lrIteration(iteration) = currentLR;

        [net,avgGrad,avgSqGrad] = adamupdate( ...
            net,grad,avgGrad,avgSqGrad, ...
            iteration,currentLR);

        n = size(X,2);
        lossSum = lossSum+lossValue*n;
        sampleCount = sampleCount+n;

    end

    trainLoss(epoch) = lossSum/sampleCount;
    lrHistory(epoch) = currentLR;

    valLoss(epoch) = evaluateNet( ...
        net,idVal,G,f,Z,Xmin,Xspan,cfg);

    if ~isfinite(valLoss(epoch))
        error('Validation loss is NaN or Inf at epoch %d.',epoch);
    end

    fprintf(['Epoch %3d/%d | Train %.7g | ', ...
        'Val %.7g | LR %.8g | %.1fs\n'], ...
        epoch,cfg.epochs, ...
        trainLoss(epoch),valLoss(epoch), ...
        currentLR,toc(epochTimer));

    if valLoss(epoch)<bestVal
        bestVal = valLoss(epoch);
        bestEpoch = epoch;
        bestLearnables = snapshotLearnables(net.Learnables);
    elseif epoch-bestEpoch>=cfg.patience
        fprintf('Early stopping at epoch %d\n',epoch);
        break;
    end

end

%% 11. Restore the best epoch

net.Learnables = bestLearnables;

trainLoss = trainLoss(1:epoch);
valLoss = valLoss(1:epoch);
lrHistory = lrHistory(1:epoch);
lrIteration = lrIteration(1:iteration);

fprintf('\nBest epoch: %d\n',bestEpoch);
fprintf('Best validation VW-MSE: %.8g\n',bestVal);

%% 12. Independent test

fprintf('\n========================================\n');
fprintf('Independent test\n');
fprintf('========================================\n');

sumAbs = zeros(1,6);
sumSq = zeros(1,6);
sumTrue = zeros(1,6);
sumTrueSq = zeros(1,6);

geomMAE = zeros(numel(idTest),1);
peakAmpError = zeros(numel(idTest),6);
peakFreqError = zeros(numel(idTest),6);

for j = 1:numel(idTest)

    id = idTest(j);

    Zpred = predictOne(net,G(id,:),f,Xmin,Xspan,cfg);
    P = recoverAdmittance(Zpred,Ymu,Ysigma);
    Tm = double(squeeze(Yraw(id,:,:)));

    if ~all(isfinite(P(:)))
        error('Prediction is NaN or Inf at test geometry %d.',id);
    end

    E = P-Tm;

    sumAbs = sumAbs+sum(abs(E),1);
    sumSq = sumSq+sum(E.^2,1);
    sumTrue = sumTrue+sum(Tm,1);
    sumTrueSq = sumTrueSq+sum(Tm.^2,1);

    geomMAE(j) = mean(abs(E(:)));

    for c = 1:6

        [a,k1] = max(abs(Tm(:,c)));
        [b,k2] = max(abs(P(:,c)));

        peakAmpError(j,c) = 100*abs(b-a)/max(a,1e-8);
        peakFreqError(j,c) = abs(f(k2)-f(k1));

    end

end

N = numel(idTest)*nf;
MAE = sumAbs/N;
RMSE = sqrt(sumSq/N);
R2 = 1-sumSq./max(sumTrueSq-sumTrue.^2/N,eps);

fprintf('\nOriginal admittance test metrics:\n');

for c = 1:6

    fprintf(['%-9s | MAE %.6g | RMSE %.6g | ', ...
        'R2 %.6f | PeakAmp %.2f%% | PeakFreq %.2f Hz\n'], ...
        names{c},MAE(c),RMSE(c),R2(c), ...
        median(peakAmpError(:,c)), ...
        median(peakFreqError(:,c)));

end

%% 13. Loss

figure('Color','w','Position',[80 80 750 450]);

plot(trainLoss,'b-','LineWidth',1.6);
hold on;
plot(valLoss,'r-','LineWidth',1.6);

xlabel('Epoch');
ylabel('VW-MSE in standardized asinh space');
legend('Training','Validation','Location','best');
title('FPN training and validation');
grid on;
box on;

%% 14. Learning rate

figure('Color','w','Position',[110 110 1050 420]);

tiledlayout(1,2,'TileSpacing','compact');

nexttile;
plot(1:iteration,lrIteration,'b-','LineWidth',1.6);
xlabel('Iteration');
ylabel('Learning rate');
title('Warmup then cosine annealing');
grid on;
box on;

nexttile;
plot(1:epoch,lrHistory,'r-o','LineWidth',1.5,'MarkerSize',4);
xlabel('Epoch');
ylabel('Learning rate');
title('Learning rate at epoch end');
grid on;
box on;

%% 15. Test error distribution

figure('Color','w','Position',[140 140 750 450]);

histogram(geomMAE,40);
xlabel('Original admittance MAE');
ylabel('Number of test geometries');
title('Independent test error distribution');
grid on;
box on;

%% 16. Minimum, median, and worst geometries

[~,bestIndex] = min(geomMAE);
[~,worstIndex] = max(geomMAE);
[~,medianIndex] = min(abs(geomMAE-median(geomMAE)));

idBest = idTest(bestIndex);
idMedian = idTest(medianIndex);
idWorst = idTest(worstIndex);

fprintf('\nMinimum-error geometry: %d, MAE %.6g\n', ...
    idBest,geomMAE(bestIndex));
fprintf('Median-error geometry:   %d, MAE %.6g\n', ...
    idMedian,geomMAE(medianIndex));
fprintf('Worst-error geometry:    %d, MAE %.6g\n', ...
    idWorst,geomMAE(worstIndex));

plotTestGeometry( ...
    net,G,f,Yraw,idBest, ...
    Xmin,Xspan,Ymu,Ysigma,cfg, ...
    sprintf('Minimum-error test geometry | MAE %.4g', ...
    geomMAE(bestIndex)));

plotTestGeometry( ...
    net,G,f,Yraw,idMedian, ...
    Xmin,Xspan,Ymu,Ysigma,cfg, ...
    sprintf('Median-error test geometry | MAE %.4g', ...
    geomMAE(medianIndex)));

plotTestGeometry( ...
    net,G,f,Yraw,idWorst, ...
    Xmin,Xspan,Ymu,Ysigma,cfg, ...
    sprintf('Worst-error test geometry | MAE %.4g', ...
    geomMAE(worstIndex)));

%% 17. Save

save(cfg.modelFile, ...
    'net','cfg','phys','bounds', ...
    'Xmin','Xspan','Ymu','Ysigma', ...
    'trainLoss','valLoss', ...
    'lrHistory','lrIteration', ...
    'idTrain','idVal','idTest', ...
    'idBest','idMedian','idWorst', ...
    'MAE','RMSE','R2','geomMAE', ...
    'peakAmpError','peakFreqError', ...
    'f','bestEpoch','bestVal','-v7.3');

fprintf('\n========================================\n');
fprintf('All calculations completed.\n');
fprintf('Data: %s\n',cfg.dataFile);
fprintf('Model: %s\n',cfg.modelFile);
fprintf('========================================\n');

%% =========================================================
% Local functions
%% =========================================================

function [Y11,Y12,Y22] = tmmAdmittance(g,f,p)

    d = g(1:3)*1e-3;
    H = g(4:5)*1e-3;
    w = 2*pi*f(:).';
    k0 = w/p.c0;

    z1 = mppZ(d(1),p.t(1),p.nHoles(1),p.panelArea,w,p);
    z2 = mppZ(d(2),p.t(2),p.nHoles(2),p.panelArea,w,p);
    z3 = mppZ(d(3),p.t(3),p.nHoles(3),p.panelArea,w,p);

    A = ones(size(w));
    B = z1;
    C = zeros(size(w));
    D = ones(size(w));

    [A,B,C,D] = multABCD( ...
        A,B,C,D, ...
        cos(k0*H(1)),1i*sin(k0*H(1)), ...
        1i*sin(k0*H(1)),cos(k0*H(1)));

    [A,B,C,D] = multABCD( ...
        A,B,C,D, ...
        ones(size(w)),z2, ...
        zeros(size(w)),ones(size(w)));

    [A,B,C,D] = multABCD( ...
        A,B,C,D, ...
        cos(k0*H(2)),1i*sin(k0*H(2)), ...
        1i*sin(k0*H(2)),cos(k0*H(2)));

    [A,B,C,D] = multABCD( ...
        A,B,C,D, ...
        ones(size(w)),z3, ...
        zeros(size(w)),ones(size(w)));

    Y11 = D./B;
    Y12 = -1./B;
    Y22 = A./B;

end

function z = mppZ(d,t,n,S,w,p)

    sigma = n*pi*d^2/(4*S);

    if sigma<=0 || sigma>=1
        error('Invalid perforation ratio: %g',sigma);
    end

    k = d*sqrt(w*p.rho0/(4*p.eta));

    R = 32*p.eta*t/(sigma*d^2).* ...
        (sqrt(1+k.^2/32)+sqrt(2)*k*d/(32*t));

    X = w*p.rho0*t/sigma.* ...
        (1+1./sqrt(9+k.^2/2)+0.85*d/t);

    z = (R+1i*X)/(p.rho0*p.c0);

end

function [A,B,C,D] = multABCD(a,b,c,d,e,ff,g,h)

    A = a.*e+b.*g;
    B = a.*ff+b.*h;
    C = c.*e+d.*g;
    D = c.*ff+d.*h;

end

function [X,T] = makeBatch(ids,G,f,Z,Xmin,Xspan)

    ng = numel(ids);
    nf = numel(f);

    geometry = repelem(G(ids,:),nf,1);
    frequency = repmat(f(:),ng,1);

    X = single((([geometry,frequency]-Xmin)./Xspan)');

    T = single(reshape( ...
        permute(Z(ids,:,:),[2 1 3]),[],6)');

end

function lr = scheduledLearningRate(iteration,cfg)

    warmupSteps = cfg.warmupEpochs*cfg.stepsPerEpoch;

    if iteration<=warmupSteps

        lr = cfg.learnRate*iteration/warmupSteps;

    else

        progress = (iteration-warmupSteps)/ ...
            max(cfg.totalIterations-warmupSteps,1);

        lr = cfg.minLearnRate+ ...
            0.5*(cfg.learnRate-cfg.minLearnRate)* ...
            (1+cos(pi*progress));

    end

end

function W = valueWeights(T,cfg)

    if isa(T,'dlarray')
        A = abs(stripdims(T));
    else
        A = abs(T);
    end

    W = 1+(cfg.weightMax-1).*min(A./cfg.peakScale,1);
    W = W./mean(W,2);

end

function [loss,grad] = modelGradients(net,X,T,cfg)

    P = forward(net,X);
    W = valueWeights(T,cfg);
    E = stripdims(P)-stripdims(T);

    loss = mean(W.*E.^2,'all');
    grad = dlgradient(loss,net.Learnables);

end

function grads = clipGradientTable(grads,maxNorm)

    total = 0;

    for j = 1:height(grads)

        g = grads.Value{j};

        if ~isempty(g)
            a = gather(extractdata(g));
            total = total+sum(double(a(:)).^2);
        end

    end

    normValue = sqrt(total);

    if ~isfinite(normValue)
        error('Gradient is NaN or Inf.');
    end

    if normValue>maxNorm

        factor = maxNorm/normValue;

        for j = 1:height(grads)
            if ~isempty(grads.Value{j})
                grads.Value{j} = grads.Value{j}*factor;
            end
        end

    end

end

function params = snapshotLearnables(params)

    for j = 1:height(params)

        v = params.Value{j};

        if ~isempty(v)
            params.Value{j} = dlarray(gather(extractdata(v)));
        end

    end

end

function value = evaluateNet( ...
    net,ids,G,f,Z,Xmin,Xspan,cfg)

    total = 0;
    count = 0;

    for first = 1:cfg.batchGeometries:numel(ids)

        group = ids(first:min( ...
            first+cfg.batchGeometries-1,numel(ids)));

        [X,T] = makeBatch(group,G,f,Z,Xmin,Xspan);

        dlX = dlarray(X,'CB');

        if cfg.useGPU
            dlX = gpuArray(dlX);
        end

        P = double(gather(extractdata(predict(net,dlX))));
        T = double(T);

        W = valueWeights(T,cfg);
        E = P-T;

        total = total+sum(W.*E.^2,'all');
        count = count+numel(E);

    end

    value = total/max(count,1);

end

function P = predictOne(net,g,f,Xmin,Xspan,cfg)

    X = [repmat(g,numel(f),1),f(:)];
    X = single(((X-Xmin)./Xspan)');

    dlX = dlarray(X,'CB');

    if cfg.useGPU
        dlX = gpuArray(dlX);
    end

    P = double(gather(extractdata(predict(net,dlX))))';

end

function Y = recoverAdmittance(Zpred,Ymu,Ysigma)

    Y = sinh(Zpred.*Ysigma+Ymu);

end

function plotTestGeometry( ...
    net,G,f,Yraw,id, ...
    Xmin,Xspan,Ymu,Ysigma,cfg,heading)

    Zpred = predictOne(net,G(id,:),f,Xmin,Xspan,cfg);
    P = recoverAdmittance(Zpred,Ymu,Ysigma);
    Tm = double(squeeze(Yraw(id,:,:)));

    curveNames = {
        'Re(Y11)','Re(Y12)','Re(Y22)', ...
        'Im(Y11)','Im(Y12)','Im(Y22)'
    };

    figure('Color','w','Position',[100 80 1300 750]);
    tiledlayout(2,3,'TileSpacing','compact');

    for c = 1:6

        nexttile;
        plot(f,Tm(:,c),'k-','LineWidth',1.6);
        hold on;
        plot(f,P(:,c),'r--','LineWidth',1.6);
        xlabel('Frequency (Hz)');
        ylabel('Normalized admittance');
        title(curveNames{c});
        legend('TMM','FPN','Location','best');
        grid on;
        box on;

    end

    sgtitle(sprintf( ...
        '%s | sample %d | d=[%.3f %.3f %.3f] mm | H=[%.3f %.3f] mm', ...
        heading,id,G(id,:)));

end
