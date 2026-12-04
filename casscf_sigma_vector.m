function [sigma, E_act] = casscf_sigma_vector(c, h, V, act, n_inact, n_act, V_spin, fock, n_states, spa)
% 输入：
%   c        CI 系数列向量 (n_states x 1)
%   h        能量排序分子轨道基单体矩阵
%   V        能量排序分子轨道基两体积分（化学家记号）
%   act      活性空间轨道指标
%   n_inact  非活性轨道数
%   n_act    活性空间轨道数
%   V_spin   自旋轨道两体积分 (spa x spa x spa x spa)
%   fock     Fock 态矩阵 (n_states x spa)，每行是一个 0/1 占据向量
%   n_states Fock 态总数
%   spa      活性自旋轨道数
% 输出：
%   sigma = H_eff * c
%   E_act = c' (H_eff c)  活性空间能量平均值

sigma = zeros(n_states, 1);

% ---- 位掩码索引表：把每个 Fock 态编码成 spa 位二进制整数，O(1) 反查编号 ----
% 每个 Fock 态是一行 0/1 占据向量，视作整数 bits = sum_j fock(j,:)*2^(j-1)，
% 用长度为 2^spa 的数组按下标直接定位。
bitvec      = (2 .^ (0:spa-1))';          
bits        = fock * bitvec;              
idx_by_bits = zeros(2^spa, 1);            
idx_by_bits(bits + 1) = (1:n_states)';

for j = 1:n_states
    cj = c(j);
    if cj == 0
        continue
    end
    fj = fock(j, :);
    occ = find(fj == 1);   occ = occ(:); 
    virt = find(fj == 0);  virt = virt(:);

    % ---- 对角项 ----
    Hjj = 0;
    for t = occ'
        if t <= n_act
            mt = t;
        else
            mt = t - n_act;
        end
        Hjj = Hjj + h(act(mt), act(mt));
        for i = 1:n_inact
            Hjj = Hjj + 2*V(act(mt), act(mt), i, i) - V(act(mt), i, i, act(mt));
        end
    end
    for t = occ'
        for u = occ'
            if t ~= u
                Hjj = Hjj + 0.5*(V_spin(t, t, u, u) - V_spin(t, u, u, t));
            end
        end
    end
    sigma(j) = sigma(j) + cj*Hjj;

    % ---- 单激发 ----
    for q = occ'
        if q <= n_act
            mq = q;
        else
            mq = q - n_act;
        end
        sq = (-1)^sum(fj(1:q-1));
        fq = fj; fq(q) = 0;
        for p = virt'
            if (p <= n_act) ~= (q <= n_act)
                continue
            end
            if p <= n_act
                mp = p;
            else
                mp = p - n_act;
            end
            Hij = h(act(mp), act(mq));
            for i = 1:n_inact
                Hij = Hij + 2*V(act(mp), act(mq), i, i) - V(act(mp), i, i, act(mq));
            end
            for t = occ'
                Hij = Hij + V_spin(p, q, t, t) - V_spin(p, t, t, q);
            end
            if Hij == 0
                continue
            end
            sp = (-1)^sum(fq(1:p-1));
            fp = fq; fp(p) = 1;
            i = idx_by_bits(fp * bitvec + 1);
            if i == 0
                continue
            end
            sigma(i) = sigma(i) + cj*Hij*(sq*sp);
        end
    end

    % ---- 双激发（湮灭轨道有序 q<s、创造轨道有序 p<r，避免重复计数）----
    for q = occ'
        sq = (-1)^sum(fj(1:q-1));
        fq = fj; fq(q) = 0;
        for s = occ'
            if s <= q
                continue
            end
            ss = (-1)^sum(fq(1:s-1));
            fqs = fq; fqs(s) = 0;
            for r = virt'
                sr = (-1)^sum(fqs(1:r-1));
                fqsr = fqs; fqsr(r) = 1;
                for p = virt'
                    if p <= r
                        continue
                    end
                    Hij = V_spin(p, q, r, s) - V_spin(p, s, r, q);
                    if Hij == 0
                        continue
                    end
                    sp = (-1)^sum(fqsr(1:p-1));
                    fqsrp = fqsr; fqsrp(p) = 1;
                    i = idx_by_bits(fqsrp * bitvec + 1);
                    if i == 0
                        continue
                    end
                    sigma(i) = sigma(i) + cj*Hij*(sq*ss*sr*sp);
                end
            end
        end
    end
end

% 活性空间能量平均值：E_act = c' * sigma
E_act = c' * sigma;
end
