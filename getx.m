function [delta] = getx(Hfull, g_all, nfull)
% 此处改用反斜杠求解（MATLAB 内部
% 走 LU 分解回代，不做显式逆矩阵）。
    lam = 0.1;                      
    A = Hfull + lam * eye(nfull);
    b = -g_all;
    delta = A \ b;                  % LU 求解，等价于 inv(A)*b 
end
