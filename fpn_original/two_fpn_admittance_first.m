clear;
clc;
close all;

rng(2026);

%% =========================================================
% 两个FPN预测双端口无量纲导纳矩阵
%
% FPN-Re: 6-256-512-512-3
% FPN-Im: 6-256-512-512-3
%
% 输入: d1,d2,d3,H1,H2,f
%
% 输出:
% 实部: Re(Y11),Re(Y12),Re(Y22)
% 虚部: Im(Y11),Im(Y12),Im(Y22)
%
% 重要:
% 1. 兼容普通MAT文件和v7.3文件
% 2. 按几何结构划分数据集
% 3. 每个Epoch使用全部训练频率点
% 4. 保留真实共振峰
% 5. 输出变换可逆
% 6. 最终验证导纳和声学响应
%% =========================================================

%% 1. 基本设置

cfg.epochs = 40;

% 每个Mini-batch包含的几何结构数
% 每组结构使用全部频率点
cfg.geometryBatch = 16;

cfg.learnRate = 1e-3;
cfg.minLearnRate = 1e-5;

cfg.huberDelta = 1.0;

cfg.validationInterval = 5;

cfg.nTestPlots = 3;

% 优先使用GPU，若不可用则使用CPU
cfg.useGPU = false;

try
    cfg.useGPU = gpuDeviceCount > 0;
catch
    cfg.useGPU = false;
end

fprintf('\n====================================\n');
fprintf('Two-FPN Admittance Training\n');
fprintf('====================================\n');

fprintf('GPU available: %d\n',cfg.useGPU);

%% 2. 读取MAT数据

files = {
    'Admittance_LHS_20000.mat'
    'Admittance_LHS_1000.mat'
};

dataFile = '';

for k = 1:numel(files)
    if exist(files{k},'file') == 2
        dataFile = files{k};
        break;
    end
end

if isempty(dataFile)
    error('Cannot find the admittance MAT file.');
end

fprintf('\nLoading: %s\n',dataFile);

% 不再使用matfile索引
% 直接读取普通MAT文件
D = load(dataFile,'G','f','Y11','Y12','Y22');

required = {'G','f','Y11','Y12','Y22'};

for j = 1:numel(required)
    if ~isfield(D,required{j})
        error('Missing variable: %s',required{j});
    end
end

G = double(D.G);
f = double(D.f(:));

Ns = size(G,1);
Nf = numel(f);

fprintf('Geometries: %d\n',Ns);
fprintf('Frequency points: %d\n',Nf);
fprintf('Total samples: %d\n',Ns*Nf);

if size(G,2) ~= 5
    error('G must contain five geometry parameters.');
end

% 检查导纳数据维度
if isequal(size(D.Y11),[Nf,Ns])
    D.Y11 = D.Y11.';
    D.Y12 = D.Y12.';
    D.Y22 = D.Y22.';
end

if ~isequal(size(D.Y11),[Ns,Nf])
    error('Y11 dimensions do not match G and f.');
end

if ~isequal(size(D.Y12),[Ns,Nf])
    error('Y12 dimensions do not match G and f.');
end

if ~isequal(size(D.Y22),[Ns,Nf])
    error('Y22 dimensions do not match G and f.');
end

% 检查数值有效性
if any(~isfinite(G(:))) || any(~isfinite(f(:)))
    error('Geometry or frequency contains NaN/Inf.');
end

if any(~isfinite(D.Y11(:))) || ...
   any(~isfinite(D.Y12(:))) || ...
   any(~isfinite(D.Y22(:)))

    error(['Admittance contains NaN/Inf. ', ...
           'Please check the original TMM data.']);
end

fprintf('Data dimension check passed.\n');

%% 3. 划分训练、验证和测试集

idx = randperm(Ns);

nTrain = floor(0.70*Ns);
nVal = floor(0.15*Ns);

idTrain = idx(1:nTrain);

idVal = idx(nTrain+1:nTrain+nVal);

idTest = idx(nTrain+nVal+1:end);

fprintf('\nDataset split:\n');
fprintf('Training geometries: %d\n',numel(idTrain));
fprintf('Validation geometries: %d\n',numel(idVal));
fprintf('Testing geometries: %d\n',numel(idTest));

%% 4. 输入归一化

Xmin = [min(G(idTrain,:),[],1),min(f)];

Xmax = [max(G(idTrain,:),[],1),max(f)];

Xrange = Xmax-Xmin;

Xrange(Xrange<1e-12) = 1;

%% 5. 输出数据变换参数

fprintf('\nComputing output transformation...\n');

% 仅使用训练结构估计输出变换参数
nSample = min(500,numel(idTrain));

sampleIDs = idTrain( ...
    randperm(numel(idTrain),nSample));

[Yr,Yi] = getTargets(D,sampleIDs,Nf);

Ysample = double([Yr,Yi]);

outputScale = zeros(1,6);
outputMu = zeros(1,6);
outputSigma = zeros(1,6);

for j = 1:6

    y = Ysample(:,j);

    % 使用中位绝对值确定尺度
    s = median(abs(y));

    if s < 1e-10
        s = max(median(abs(y-mean(y))),1e-8);
    end

    outputScale(j) = s;

    z = asinh(y/s);

    outputMu(j) = mean(z);

    outputSigma(j) = std(z);

    if outputSigma(j)<1e-8
        outputSigma(j)=1;
    end

end

clear Ysample Yr Yi;

fprintf('Transformation parameters ready.\n');

%% 6. 构建两个网络

layersRe = [
    featureInputLayer(6, ...
        'Normalization','none', ...
        'Name','input')

    fullyConnectedLayer(256,'Name','fc1')
    reluLayer('Name','relu1')

    fullyConnectedLayer(512,'Name','fc2')
    reluLayer('Name','relu2')

    fullyConnectedLayer(512,'Name','fc3')
    reluLayer('Name','relu3')

    fullyConnectedLayer(3,'Name','output')
];

layersIm = [
    featureInputLayer(6, ...
        'Normalization','none', ...
        'Name','input')

    fullyConnectedLayer(256,'Name','fc1')
    reluLayer('Name','relu1')

    fullyConnectedLayer(512,'Name','fc2')
    reluLayer('Name','relu2')

    fullyConnectedLayer(512,'Name','fc3')
    reluLayer('Name','relu3')

    fullyConnectedLayer(3,'Name','output')
];

netRe = dlnetwork(layersRe);
netIm = dlnetwork(layersIm);

%% 7. Adam初始化

avgRe = [];
avgSqRe = [];

avgIm = [];
avgSqIm = [];

iteration = 0;

trainHistory = nan(cfg.epochs,2);
valHistory = nan(cfg.epochs,2);

%% 8. 训练两个FPN

fprintf('\n====================================\n');
fprintf('Starting FPN training\n');
fprintf('====================================\n');

for epoch = 1:cfg.epochs

    tic;

    shuffled = idTrain( ...
        randperm(numel(idTrain)));

    nBatches = ceil( ...
        numel(shuffled)/cfg.geometryBatch);

    lossSumRe = 0;
    lossSumIm = 0;

    totalRows = 0;

    lr = cfg.minLearnRate + ...
        0.5*(cfg.learnRate-cfg.minLearnRate)* ...
        (1+cos(pi*(epoch-1)/cfg.epochs));

    for b = 1:nBatches

        first = (b-1)*cfg.geometryBatch+1;

        last = min( ...
            b*cfg.geometryBatch,numel(shuffled));

        ids = shuffled(first:last);

        % 每组结构使用全部Nf个频率点
        [X,Yre,Yim] = buildBatch( ...
            D,G,f,ids,Nf, ...
            Xmin,Xrange, ...
            outputScale,outputMu,outputSigma);

        nRows = size(X,1);

        dlX = dlarray(single(X'),'CB');

        dlRe = dlarray(single(Yre'),'CB');

        dlIm = dlarray(single(Yim'),'CB');

        if cfg.useGPU
            dlX = gpuArray(dlX);
            dlRe = gpuArray(dlRe);
            dlIm = gpuArray(dlIm);
        end

        [lossRe,gradRe] = dlfeval( ...
            @calculateGradients, ...
            netRe,dlX,dlRe,cfg.huberDelta);

        [lossIm,gradIm] = dlfeval( ...
            @calculateGradients, ...
            netIm,dlX,dlIm,cfg.huberDelta);

        iteration = iteration+1;

        [netRe,avgRe,avgSqRe] = adamupdate( ...
            netRe,gradRe,avgRe,avgSqRe, ...
            iteration,lr);

        [netIm,avgIm,avgSqIm] = adamupdate( ...
            netIm,gradIm,avgIm,avgSqIm, ...
            iteration,lr);

        lossSumRe = lossSumRe + ...
            double(gather(extractdata(lossRe)))*nRows;

        lossSumIm = lossSumIm + ...
            double(gather(extractdata(lossIm)))*nRows;

        totalRows = totalRows+nRows;

    end

    trainHistory(epoch,1) = ...
        lossSumRe/totalRows;

    trainHistory(epoch,2) = ...
        lossSumIm/totalRows;

    %% 验证

    doValidation = ...
        epoch==1 || ...
        mod(epoch,cfg.validationInterval)==0 || ...
        epoch==cfg.epochs;

    if doValidation

        [vRe,vIm] = validateFPN( ...
            netRe,netIm, ...
            D,G,f,idVal,Nf, ...
            Xmin,Xrange, ...
            outputScale,outputMu,outputSigma, ...
            cfg);

        valHistory(epoch,:) = [vRe,vIm];

        fprintf(['Epoch %3d/%d | ', ...
            'Train Re %.5e | Train Im %.5e | ', ...
            'Val Re %.5e | Val Im %.5e | ', ...
            'Time %.1fs\n'], ...
            epoch,cfg.epochs, ...
            trainHistory(epoch,1), ...
            trainHistory(epoch,2), ...
            vRe,vIm,toc);

    else

        fprintf(['Epoch %3d/%d | ', ...
            'Train Re %.5e | Train Im %.5e | ', ...
            'Time %.1fs\n'], ...
            epoch,cfg.epochs, ...
            trainHistory(epoch,1), ...
            trainHistory(epoch,2),toc);

    end

end

%% 9. 保存训练结果

fprintf('\nSaving trained models...\n');

save('TwoFPN_Admittance_Trained.mat', ...
    'netRe','netIm', ...
    'Xmin','Xrange', ...
    'outputScale','outputMu','outputSigma', ...
    'idTrain','idVal','idTest', ...
    'trainHistory','valHistory', ...
    'cfg','f','G','dataFile', ...
    '-v7.3');

%% 10. 训练与验证损失

figure('Color','w', ...
    'Position',[100 100 1200 450]);

subplot(1,2,1);

semilogy(trainHistory(:,1),'b-', ...
    'LineWidth',1.8);
hold on;

semilogy(valHistory(:,1),'ro-', ...
    'LineWidth',1.3);

xlabel('Epoch');
ylabel('Huber loss');
title('FPN-Re');
legend('Training','Validation');
grid on;

subplot(1,2,2);

semilogy(trainHistory(:,2),'b-', ...
    'LineWidth',1.8);
hold on;

semilogy(valHistory(:,2),'ro-', ...
    'LineWidth',1.3);

xlabel('Epoch');
ylabel('Huber loss');
title('FPN-Im');
legend('Training','Validation');
grid on;

%% 11. 独立测试集导纳误差

fprintf('\n====================================\n');
fprintf('Independent test evaluation\n');
fprintf('====================================\n');

sumAbs = zeros(1,6);
sumSq = zeros(1,6);

totalRows = 0;

for b = 1:ceil(numel(idTest)/cfg.geometryBatch)

    first = (b-1)*cfg.geometryBatch+1;

    last = min( ...
        b*cfg.geometryBatch,numel(idTest));

    ids = idTest(first:last);

    [X,~,~] = buildBatch( ...
        D,G,f,ids,Nf, ...
        Xmin,Xrange, ...
        outputScale,outputMu,outputSigma);

    [Yr,Yi] = getTargets(D,ids,Nf);

    Ytrue = double([Yr,Yi]);

    Ypred = predictAdmittance( ...
        netRe,netIm,X, ...
        outputScale,outputMu,outputSigma, ...
        cfg.useGPU);

    E = Ypred-Ytrue;

    sumAbs = sumAbs+sum(abs(E),1);

    sumSq = sumSq+sum(E.^2,1);

    totalRows = totalRows+size(E,1);

end

testMAE = sumAbs/totalRows;

testRMSE = sqrt(sumSq/totalRows);

names = {
    'Re(Y11)','Re(Y12)','Re(Y22)', ...
    'Im(Y11)','Im(Y12)','Im(Y22)'
};

fprintf('\nComponent         MAE           RMSE\n');

for j = 1:6

    fprintf('%-12s  %.5e  %.5e\n', ...
        names{j},testMAE(j),testRMSE(j));

end

%% 12. 随机测试结构绘图

nPlot = min(cfg.nTestPlots,numel(idTest));

selectedIDs = idTest( ...
    randperm(numel(idTest),nPlot));

for k = 1:nPlot

    s = selectedIDs(k);

    [X,~,~] = buildBatch( ...
        D,G,f,s,Nf, ...
        Xmin,Xrange, ...
        outputScale,outputMu,outputSigma);

    [Yr,Yi] = getTargets(D,s,Nf);

    Ytrue = double([Yr,Yi]);

    Ypred = predictAdmittance( ...
        netRe,netIm,X, ...
        outputScale,outputMu,outputSigma, ...
        cfg.useGPU);

    %% 复数导纳重构

    y11T = Ytrue(:,1)+1i*Ytrue(:,4);
    y12T = Ytrue(:,2)+1i*Ytrue(:,5);
    y22T = Ytrue(:,3)+1i*Ytrue(:,6);

    y11P = Ypred(:,1)+1i*Ypred(:,4);
    y12P = Ypred(:,2)+1i*Ypred(:,5);
    y22P = Ypred(:,3)+1i*Ypred(:,6);

    %% 图2：导纳分量

    figure('Color','w', ...
        'Position',[120 100 1400 750]);

    tl = tiledlayout(2,3, ...
        'TileSpacing','compact');

    order = [1,4,2,5,3,6];

    for j = 1:6

        jj = order(j);

        nexttile;

        plot(f,Ytrue(:,jj),'k-', ...
            'LineWidth',1.6);
        hold on;

        plot(f,Ypred(:,jj),'r--', ...
            'LineWidth',1.6);

        xlabel('Frequency (Hz)');
        ylabel('Normalized admittance');

        title(names{jj});

        grid on;
        box on;

        if j==1
            legend('TMM','FPN', ...
                'Location','best');
        end

    end

    title(tl,sprintf( ...
        'Test Geometry %d: Admittance',s));

    %% 声学响应

    [afT,abT,rfT,rbT,tfT,tbT] = ...
        admittanceToResponse(y11T,y12T,y22T);

    [afP,abP,rfP,rbP,tfP,tbP] = ...
        admittanceToResponse(y11P,y12P,y22P);

    %% 图3：吸声、反射、透射

    figure('Color','w', ...
        'Position',[160 120 1400 750]);

    tl = tiledlayout(2,3, ...
        'TileSpacing','compact');

    trueCurves = {
        afT,rfT,tfT, ...
        abT,rbT,tbT
    };

    predCurves = {
        afP,rfP,tfP, ...
        abP,rbP,tbP
    };

    titles = {
        'Forward absorption', ...
        'Forward reflection', ...
        'Forward transmission', ...
        'Backward absorption', ...
        'Backward reflection', ...
        'Backward transmission'
    };

    for j = 1:6

        nexttile;

        plot(f,trueCurves{j},'k-', ...
            'LineWidth',1.7);
        hold on;

        plot(f,predCurves{j},'r--', ...
            'LineWidth',1.7);

        xlabel('Frequency (Hz)');
        ylabel('Coefficient');

        title(titles{j});

        grid on;
        box on;

        if j==1
            legend('TMM','FPN', ...
                'Location','best');
        end

    end

    title(tl,sprintf( ...
        'Test Geometry %d: Acoustic Response',s));

    fprintf('\nTest geometry %d\n',s);

    fprintf('Forward absorption MAE: %.5e\n', ...
        mean(abs(afT-afP)));

    fprintf('Backward absorption MAE: %.5e\n', ...
        mean(abs(abT-abP)));

    fprintf('Minimum predicted absorption: %.5f\n', ...
        min([afP;abP]));

end

fprintf('\n====================================\n');
fprintf('Training completed successfully.\n');
fprintf('====================================\n');

%% =========================================================
% 局部函数1：读取导纳目标
%% =========================================================

function [Yre,Yim] = getTargets(D,ids,Nf)

    ids = ids(:)';

    a = D.Y11(ids,:);
    b = D.Y12(ids,:);
    c = D.Y22(ids,:);

    % 每个几何结构的所有频率点连续排列
    a = reshape(a.',[],1);
    b = reshape(b.',[],1);
    c = reshape(c.',[],1);

    Yre = single([
        real(a),real(b),real(c)
    ]);

    Yim = single([
        imag(a),imag(b),imag(c)
    ]);

    if size(Yre,1) ~= numel(ids)*Nf
        error('Incorrect target dimensions.');
    end

end

%% =========================================================
% 局部函数2：构建训练批次
%% =========================================================

function [X,Yre,Yim] = buildBatch( ...
    D,G,f,ids,Nf, ...
    Xmin,Xrange, ...
    outputScale,outputMu,outputSigma)

    ids = ids(:)';

    nGeom = numel(ids);

    geometry = repelem( ...
        single(G(ids,:)),Nf,1);

    frequency = repmat( ...
        single(f(:)),nGeom,1);

    X = [geometry,frequency];

    X = (X-single(Xmin))./single(Xrange);

    [Yr,Yi] = getTargets(D,ids,Nf);

    Y = [Yr,Yi];

    Y = asinh(Y./single(outputScale));

    Y = (Y-single(outputMu))./ ...
        single(outputSigma);

    Yre = Y(:,1:3);
    Yim = Y(:,4:6);

end



function [loss,gradients] = calculateGradients( ...
    net,dlX,dlY,delta)

    dlPred = forward(net,dlX);

    E = dlPred-dlY;

    absE = abs(E);

    q = min(absE,delta);

    L = 0.5*q.^2+delta*(absE-q);

    loss = mean(L,'all');

    gradients = dlgradient(loss,net.Learnables);

end



function Ypred = predictAdmittance( ...
    netRe,netIm,X, ...
    outputScale,outputMu,outputSigma, ...
    useGPU)

    dlX = dlarray(single(X'),'CB');

    if useGPU
        dlX = gpuArray(dlX);
    end

    pRe = predict(netRe,dlX);
    pIm = predict(netIm,dlX);

    pRe = gather(extractdata(pRe))';
    pIm = gather(extractdata(pIm))';

    Z = double([pRe,pIm]);

    % 逆标准化
    Z = Z.*outputSigma+outputMu;

    % 逆asinh变换
    Ypred = sinh(Z).*outputScale;

end



function [lossRe,lossIm] = validateFPN( ...
    netRe,netIm,D,G,f,ids,Nf, ...
    Xmin,Xrange, ...
    outputScale,outputMu,outputSigma, ...
    cfg)

    totalRe = 0;
    totalIm = 0;
    totalRows = 0;

    nBatches = ceil( ...
        numel(ids)/cfg.geometryBatch);

    for b = 1:nBatches

        first = (b-1)*cfg.geometryBatch+1;

        last = min( ...
            b*cfg.geometryBatch,numel(ids));

        currentIDs = ids(first:last);

        [X,Yre,Yim] = buildBatch( ...
            D,G,f,currentIDs,Nf, ...
            Xmin,Xrange, ...
            outputScale,outputMu,outputSigma);

        dlX = dlarray(single(X'),'CB');

        if cfg.useGPU
            dlX = gpuArray(dlX);
        end

        pRe = predict(netRe,dlX);
        pIm = predict(netIm,dlX);

        pRe = gather(extractdata(pRe))';
        pIm = gather(extractdata(pIm))';

        eRe = abs(double(pRe)-double(Yre));
        eIm = abs(double(pIm)-double(Yim));

        delta = cfg.huberDelta;

        qRe = min(eRe,delta);
        qIm = min(eIm,delta);

        hRe = 0.5*qRe.^2+delta*(eRe-qRe);
        hIm = 0.5*qIm.^2+delta*(eIm-qIm);

        nRows = size(X,1);

        totalRe = totalRe+mean(hRe,'all')*nRows;
        totalIm = totalIm+mean(hIm,'all')*nRows;

        totalRows = totalRows+nRows;

    end

    lossRe = totalRe/totalRows;
    lossIm = totalIm/totalRows;

end



function [af,ab,rf,rb,tf,tb] = ...
    admittanceToResponse(y11,y12,y22)

    den = (1+y11).*(1+y22)-y12.^2;

    S11 = ((1-y11).*(1+y22)+y12.^2)./den;

    S22 = ((1-y22).*(1+y11)+y12.^2)./den;

    S21 = -2*y12./den;
    S12 = S21;

    rf = abs(S11).^2;
    rb = abs(S22).^2;

    tf = abs(S21).^2;
    tb = abs(S12).^2;

    af = 1-rf-tf;
    ab = 1-rb-tb;

end
