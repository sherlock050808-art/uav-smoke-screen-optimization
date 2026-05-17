function drawTargetCylinder(baseCenter, radius, height, colorRGB, alphaVal)
% 画真目标圆柱（用于参考）
    x0=baseCenter(1); y0=baseCenter(2); z0=baseCenter(3);
    th = linspace(0,2*pi,48);
    z  = linspace(z0, z0+height, 16);
    [TH,Z] = meshgrid(th, z);
    X = x0 + radius*cos(TH);
    Y = y0 + radius*sin(TH);
    surf(X,Y,Z,'FaceColor',colorRGB,'FaceAlpha',alphaVal,'EdgeColor','none');
end
