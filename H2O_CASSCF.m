%% 1. 读入空间基矩阵并确定规模
clear; clc; format long;
data = load('casci_integrals.mat');
h = data.h_pq;        % 9x9 正交基单体矩阵
V = data.V_pqrs;      % 9x9x9x9 正交基双电子积分（化学家记号）
vnn = data.vnn;       % 核间排斥常数（标量）
M = 9;                % 空间轨道数 nao = 9

%% 2. 对角化单体 h 得到能量排序分子轨道，并铺自旋轨道两体积分
% 取单体哈密顿量的本征轨道（本征值升序，最低能量轨道为第一条非活性轨道）
[C, E] = eig(h);
[~, order] = sort(diag(E));
C = C(:, order);

% 变换 h 到能量排序轨道基（单体指标变换：h = C^T h C）
h = C' * h * C;

% 变换 V 到能量排序轨道基
Vn = zeros(M, M, M, M);
for p = 1:M
    for q = 1:M
        for r = 1:M
            for s = 1:M
                acc = 0;
                for i = 1:M
                    for j = 1:M
                        for k = 1:M
                            for l = 1:M
                                acc = acc + C(i,p)*C(j,q)*C(k,r)*C(l,s)*V(i,j,k,l);
                            end
                        end
                    end
                end
                Vn(p,q,r,s) = acc;
            end
        end
    end
end
V = Vn;

% 活性空间划分的核心参数（铺自旋轨道两体积分需要）
n_inact = 1;                 % 非活性轨道数
n_act = 7;                   % 活性轨道数
act     = (n_inact+1):(n_inact+n_act);   % 活性轨道指标 2..8
spa     = 2 * n_act;         % 活性自旋轨道数 = 14

% 自旋轨道两体积分 V_spin (pq|rs)
% (pq|rs) 仅在 p、q 同自旋且 r、s 同自旋时非零，其余为零
V_spin = zeros(spa, spa, spa, spa);
for p = 1:spa
    if p <= n_act
        mp = p; spin_p = 0;      % alpha
    else
        mp = p - n_act; spin_p = 1;   % beta
    end
    for q = 1:spa
        if q <= n_act
            mq = q; spin_q = 0;
        else
            mq = q - n_act; spin_q = 1;
        end
        if spin_p ~= spin_q
            continue
        end
        for r = 1:spa
            if r <= n_act
                mr = r; spin_r = 0;
            else
                mr = r - n_act; spin_r = 1;
            end
            for s = 1:spa
                if s <= n_act
                    ms = s; spin_s = 0;
                else
                    ms = s - n_act; spin_s = 1;
                end
                if spin_r ~= spin_s
                    continue
                end
                V_spin(p, q, r, s) = V(act(mp), act(mq), act(mr), act(ms));
            end
        end
    end
end

%% 3. 划分剩余参数并枚举活性 Fock 态
n_ext   = 1;                 % 空轨道数（虚拟轨道）
virt    = n_inact + n_act + 1;           % 空轨道指标 9
n_up    = 4;                 % 自旋向上的活性电子数
n_dn    = 4;                 % 自旋向下的活性电子数
nv      = n_act*n_inact + n_inact*n_ext + n_act*n_ext;

%% 4. 枚举活性 Fock 态
comb = nchoosek(1:n_act, n_up);
m    = size(comb, 1);
vec_up = zeros(m, n_act);
vec_dn = zeros(m, n_act);
for a = 1:m
    vec_up(a, comb(a,:)) = 1;
    vec_dn(a, comb(a,:)) = 1;
end
n_states = m * m;
fock = zeros(n_states, spa);
idx = 0;
for a = 1:m
    for b = 1:m
        idx = idx + 1;
        fock(idx,:) = [vec_up(a,:), vec_dn(b,:)];
    end
end


%% 5. 主程序：生成初始 CI 系数，拼接 [c;k] 
% 定义初始 K 初始不旋转，取 K = 0，即 U = exp(0) = I
K = zeros(M, M);

% 初始 CI 系数 c0：对角化活性空间有效哈密顿，取基态（CASCI 基态）
n  = n_states;
H_eff0 = zeros(n_states, n_states);
for J = 1:n_states
    e = zeros(n_states, 1);  e(J) = 1;
    H_eff0(:, J) = casscf_sigma_vector(e, h, V, act, n_inact, n_act, V_spin, fock, n_states, spa);
end
[V0, D0] = eig(H_eff0);
[~, imin] = min(diag(D0));
c0 = V0(:, imin);

% 拼接初始联合列向量 x = [c0; k0]
k0 = zeros(nv, 1);
x  = [c0; k0];
c = c0;
k = k0;

for index = 1:10
    index
    
    [E, Ecc, Eco, Eoc, Eoo, Gc, Go] = casscf_iterate(x, h, V, act, n_inact, n_act, fock, n_states, spa, nv, vnn);
    % ---- 10. 联合海森方阵并解 (H + lam I) delta = -g ----
    nfull = n_states + nv;
    Hfull = [Ecc, Eco; Eoc, Eoo];
    % 非齐次线性方程 A*delta = b：A = Hfull + lam*I，b = -g_all
    g_all = [Gc; Go];
    delta = getx(Hfull,g_all,nfull);
    dc = delta(1:n_states);
    dk = delta(n_states+1:end);

    % ---- 11. 更新并归一化 CI 系数，返回 [c1; k1] ----
    c = c + dc;
    c = c / norm(c);
    k = k + dk;
    x = [c; k];
    
    E
end







