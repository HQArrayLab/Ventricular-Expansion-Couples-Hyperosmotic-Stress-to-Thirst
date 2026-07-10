clear;
clc;

% ==================== 1. 路径设置 ====================
% 定义根目录 (截图中的路径)
rootDir = 'T:\thirst\fUS\2M\10Hz';

% 定义要处理的组别名称 (作为文件名的前缀搜索)
% 代码会查找如 "2-iso*_FusPlane.mat" 的文件
groupNames = {'1-iso', '2-iso', '3-iso', '4-iso', '1-hyper', '2-hyper', '3-hyper', '4-hyper'};
% groupNames = {'2-hyper'}; % 调试用

% ====================================================

for i = 1:length(groupNames)
    currentGroup = groupNames{i};
    fprintf('正在处理组别: %s ...\n', currentGroup);

    % 1. 在根目录下直接查找匹配该组别文件名的 .mat 文件
    % 假设文件名格式类似: "1-hyper_163031_FusPlane.mat"
    files = dir(fullfile(rootDir, [currentGroup, '*_FusPlane.mat']));
    
    if isempty(files)
        disp(['  警告: 未找到匹配文件: ', currentGroup]);
        continue;
    end
    
    % 假设每组只处理找到的第一个文件 (如果有多个同组文件，需根据需求修改)
    matFilePath = fullfile(rootDir, files(1).name);
    disp(['  加载文件: ', files(1).name]);
    
    % 加载数据
    load(matFilePath); 
    % 这里的变量名通常取决于文件名或固定的结构体名，您之前的代码是用 fusplane.Data
    % 如果变量名不固定，建议用 dataStruct = load(...); data1 = dataStruct.fusplane.Data;
    % 这里保持您原有的逻辑:
    if exist('fusplane', 'var')
        data1 = fusplane.Data;
    else
        error('文件中未找到变量 "fusplane"，请检查变量名。');
    end

    % 2. ROI 选择 (使用前500帧平均)
    % 注意：如果数据很大，这里可能需要防呆保护
    maxFrame = min(5000, size(data1, 3)); 
    Im_average = mean(data1(:, :, 1:maxFrame), 3);

    % 归一化和对比度增强
    Im_average = mat2gray(Im_average);
    Im_average = imadjust(Im_average);

    hFig = figure;
    imagesc(Im_average);
    title(['Select ROI for ', currentGroup, ' (', files(1).name, ')'], 'Interpreter', 'none');
    colormap hot;
    axis image;
    clim([0 0.5]); % 调整显示范围 (旧版matlab用 caxis)

    disp('  请在窗口中手动框选 ROI...');
    
    % 使用imrect手动选择ROI
    hRect = imrect;
    position = wait(hRect);  % 等待用户调整矩形

    % 获取选定ROI的坐标
    x1 = round(position(1));
    y1 = round(position(2));
    width = round(position(3));
    height = round(position(4));
    
    close(hFig); % 选完关掉窗口

    % 从数据中提取选定的ROI
    Data = data1(y1:y1+height-1, x1:x1+width-1, :);

    % 3. 定义输出目录
    % 为了防止文件混乱，我们在根目录下为每个组建一个输出文件夹
    % 例如: T:\thirst\YJ\2M\1Hz\Output_2-iso
    groupOutputDir = fullfile(rootDir, ['Output_', currentGroup]);
    if ~isfolder(groupOutputDir)
        mkdir(groupOutputDir);
    end
    
    % 图片保存子文件夹
    pixelOutputDir = fullfile(groupOutputDir, 'pixel_final');
    if ~isfolder(pixelOutputDir)
        mkdir(pixelOutputDir);
    end

    % 4. 视频和切片处理参数
    interval = 6000;    
    numFrames = 100;
    startFrame = 5810;
    endFrame = startFrame + numFrames - 1;

    % 创建视频写入器
    videoFileName = fullfile(groupOutputDir, [currentGroup, '_output_video.mp4']);
    videoObj = VideoWriter(videoFileName, 'MPEG-4');
    videoObj.FrameRate = 5;
    open(videoObj);

    fprintf('  开始生成视频帧...\n');

    while endFrame <= size(Data, 3)
        hFig2 = figure(2);
        set(hFig2, 'Visible', 'off'); % 不显示窗口以加快速度
        
        Im_slice_avg = mean(Data(:, :, startFrame:endFrame), 3);
        % 这里保留您的指数处理
        Im_processed = Im_slice_avg .^ 0.25;
        
        imagesc(Im_processed);
        colormap hot;
        title(['Average Frame: ', num2str(startFrame), '-', num2str(endFrame)]);
        ylabel('Depth (mm)');
        xlabel('Width (mm)');
        axis image;
        colorbar;

        % 保存像素数据到.mat文件
        pixelDataFileName = sprintf('%d_%d_pixelData.mat', startFrame, endFrame);
        pixelData = Im_processed;
        save(fullfile(pixelOutputDir, pixelDataFileName), 'pixelData');

        % 保存图像为.fig文件
        figFileName = sprintf('%d_%d.fig', startFrame, endFrame);
        savefig(hFig2, fullfile(pixelOutputDir, figFileName));

        % 写入当前帧到视频
        frame = getframe(hFig2);
        writeVideo(videoObj, frame);
        
        % 清理
        clf(hFig2);

        startFrame = startFrame + interval;
        endFrame = startFrame + numFrames - 1;
    end
    
    close(hFig2); % 关闭绘图窗口
    close(videoObj);
    disp(['  视频生成完成：', videoFileName]);
    
    % 清理内存，防止大文件导致内存溢出
    clear data1 Data fusplane; 
end

disp('所有组别处理完毕。');