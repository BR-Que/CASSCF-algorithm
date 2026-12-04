function E_f = casscf_frozen_energy(h, V, n_inact)
% 非活性空间冻结能量（非活性电子固定双占）
%   E_f = sum_i 2 h_ii + 2 sum_{i~=j} V(i,i,j,j) - sum_{i~=j} V(i,j,j,i) + sum_i V(i,i,i,i)
% 输入：h（能量排序正交基单体矩阵）、V（双电子积分，化学家记号）、n_inact（非活性轨道数）
% 输出：E_f（冻结能量标量）

E_f = 0;
% 单体对角项：sum_i 2*h(i,i)
for i = 1:n_inact
    E_f = E_f + 2*h(i,i);
end
% 直接配对（库仑）项：2*sum_{i~=j} V(i,i,j,j)
for i = 1:n_inact
    for j = 1:n_inact
        if i ~= j
            E_f = E_f + 2*V(i,i,j,j);
        end
    end
end
% 交换配对项：-sum_{i~=j} V(i,j,j,i)
for i = 1:n_inact
    for j = 1:n_inact
        if i ~= j
            E_f = E_f - V(i,j,j,i);
        end
    end
end
% 自作用项：sum_i V(i,i,i,i)
for i = 1:n_inact
    E_f = E_f + V(i,i,i,i);
end
end
