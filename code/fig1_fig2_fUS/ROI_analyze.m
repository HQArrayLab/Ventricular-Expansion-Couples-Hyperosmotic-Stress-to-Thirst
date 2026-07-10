clear;
clc;

% ==================== 参数设置 ====================
% 定义像素大小
pixelWidth = 0.1;   % 单位: mm
pixelHeight = 0.075; % 单位: mm

% 定义组别名称 (需与第一段代码生成的文件夹对应)
% 注意：第一段代码生成的文件夹前缀是 Output_，子文件夹是 pixel_final
subfolders = {'1-iso', '2-iso', '3-iso', '4-iso', '1-hyper', '2-hyper', '3-hyper', '4-hyper'};
% 如果你有4-iso等数据，可以在上面列表里加上

% 基础文件夹路径 (第一段代码中的 rootDir)
baseFolderPath = 'T:\thirst\fUS\2M\10Hz';

% ==================== 主处理循环 ====================
% 遍历每个组别
for subfolderIdx = 1:length(subfolders)
    subfolderName = subfolders{subfolderIdx};
    
    % !!! 关键修改：根据第一段代码的输出逻辑构建路径 !!!
    % 路径结构: T:\...\Output_1-iso\pixel_final
    folderPath = fullfile(baseFolderPath, ['Output_', subfolderName], 'pixel_final');
    
    % 检查文件夹是否存在
    if ~isfolder(folderPath)
        fprintf('警告: 文件夹不存在，跳过组别 %s: %s\n', subfolderName, folderPath);
        continue;
    end
    
    fprintf('正在处理文件夹: %s\n', folderPath);

    % 创建存储所有图像数据的单元格数组 (Excel 表头)
    allExcelData = {'File Name', 'Region', 'Pixel Count', 'Area (mm^2)', 'Perimeter (mm)'};
    
    % 获取当前子文件夹下的所有 pixelData.mat 文件
    % 第一段代码生成的文件名如: 581_590_pixelData.mat
    files = dir(fullfile(folderPath, '*pixelData.mat'));
    
    if isempty(files)
        fprintf('  该文件夹下未找到 .mat 文件。\n');
        continue;
    end
    
    % 遍历每个文件进行处理
    for k = 1:length(files)
        currentFileName = files(k).name;
        fprintf('  正在分析文件 (%d/%d): %s\n', k, length(files), currentFileName);
        
        % 加载数据
        filePath = fullfile(folderPath, currentFileName);
        
        % 第一段代码保存的变量名为 'pixelData'，这里直接加载
        dataStruct = load(filePath, 'pixelData');
        if ~isfield(dataStruct, 'pixelData')
             warning('文件 %s 中不包含 pixelData 变量，跳过。', currentFileName);
             continue;
        end
        pixelData = dataStruct.pixelData;
        
        % 获取图像尺寸
        [height, width] = size(pixelData);
        
        % 绘制原始图像
        hFig = figure;
        % 建议最大化窗口方便画图
        set(gcf, 'WindowState', 'maximized'); 
        imagesc(pixelData);
        colormap hot;
        colorbar;
        axis image;
        title({['Group: ', subfolderName], ['File: ', currentFileName], '请手动圈选 ROI (双击结束)'}, 'Interpreter', 'none');
        hold on;
        
        % 手动圈出ROI
        hPoly = drawpolygon;
        wait(hPoly);  % 等待用户完成ROI选择 (双击或右键完成)
        
        % 创建掩码
        mask = createMask(hPoly);
        
        % 找到所有连通区域
        cc = bwconncomp(mask);
        
        % 获取连通区域的属性
        stats = regionprops(cc, 'Area', 'Centroid', 'BoundingBox', 'Perimeter');
        
        % 获取连通区域的数量
        regionCount = cc.NumObjects;
        
        % 绘制连通区域的边界
        boundaries = bwboundaries(mask);
        for i = 1:length(boundaries)
            boundary = boundaries{i};
            plot(boundary(:,2), boundary(:,1), 'w', 'LineWidth', 2);
        end
        
        % 显示每个连通区域的像素点个数、面积和周长，并添加到 Excel 数据
        for i = 1:regionCount
            area = stats(i).Area;          % 像素个数
            perimeter = stats(i).Perimeter; % 像素周长
            centroid = stats(i).Centroid;
            boundingBox = stats(i).BoundingBox;
            
            pixelCount = area;
            realArea = area * pixelWidth * pixelHeight; % 实际面积 mm^2
            % 周长估算: 简单平均边长 (近似值，如果像素非正方形会有误差，但在医学图像常用)
            realPerimeter = perimeter * ((pixelWidth + pixelHeight) / 2); 
            
            % 计算文本显示位置（在连通区域的下方）
            textPosition = [centroid(1), boundingBox(2) + boundingBox(4) + 2]; % +2 为了稍微往下一点
            
            % 在连通区域下方显示信息
            text(textPosition(1), textPosition(2), ...
                sprintf('Reg %d\n%d px\n%.4f mm^2', i, pixelCount, realArea), ...
                'Color', 'cyan', 'FontSize', 10, 'FontWeight', 'bold', ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
            
            % 添加数据到 Excel 数据矩阵
            allExcelData(end+1, :) = {currentFileName, sprintf('Region %d', i), pixelCount, realArea, realPerimeter};
        end
        
        hold off;
        
        % 生成唯一的保存文件名 (.fig)
        [~, filenameNoExt, ~] = fileparts(currentFileName);
        saveFigName = fullfile(folderPath, [filenameNoExt, '_analyzed.fig']);
        
        % 保存当前图形为.fig文件
        savefig(hFig, saveFigName);
        close(hFig); % 处理完关闭窗口
    end
    
    % 将所有图像的 Excel 数据写入到一个 Excel 文件中
    % 保存在对应的 Output 文件夹下的 pixel_final 文件夹内
    excelFilePath = fullfile(folderPath, [subfolderName, '_region_properties_final.xlsx']);
    writecell(allExcelData, excelFilePath);
    fprintf('  组别 %s 统计完成，Excel 保存至: %s\n', subfolderName, excelFilePath);
    fprintf('----------------------------------------\n');
end

disp('所有选定组别分析完毕。');