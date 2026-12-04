function [E, Ecc, Eco, Eoc, Eoo, Gc, Go] = casscf_iterate(x, h, V, act, n_inact, n_act, fock, n_states, spa, nv, vnn)

M     = size(h, 1);          % 空间轨道数 9
nocc  = n_inact + n_act;     % 占据轨道数 8
virt  = n_inact + n_act + 1; % 空轨道指标 9

% ---- 1. 拆出 CI 系数 c 与轨道旋转参数 k ----
c = x(1:n_states);
k = x(n_states+1:end);

% ---- 2. 由 k 填入反厄米 K 矩阵并做轨道旋转 U = exp(K) ，即做一次幺正变换----
K = zeros(M, M);
idx = 0;
idx = idx + 1;
K(virt, 1) = k(idx);          % K_ai
for t = act
    idx = idx + 1;
    K(t, 1) = k(idx);        % K_ti
end
for t = act
    idx = idx + 1;
    K(virt, t) = k(idx);     % K_at
end
K = K - K';

U = expm(K);
h = U' * h * U;
Vn = zeros(M, M, M, M);
    for p = 1:M
        for q = 1:M
            for r = 1:M
                for s = 1:M
                    acc = 0;
                    for i = 1:M
                        for j = 1:M
                            for kk = 1:M
                                for l = 1:M
                                    acc = acc + U(i,p)*U(j,q)*U(kk,r)*U(l,s)*V(i,j,kk,l);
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


% ---- 3. 自旋轨道两体积分 V_spin (pq|rs)----
V_spin = zeros(spa, spa, spa, spa);
for p = 1:spa
    if p <= n_act
        mp = p;
        spin_p = 0;
    else
        mp = p - n_act;
        spin_p = 1;
    end
    for q = 1:spa
        if q <= n_act
            mq = q;
            spin_q = 0;
        else
            mq = q - n_act;
            spin_q = 1;
        end
        if spin_p ~= spin_q
            continue
        end
        for r = 1:spa
            if r <= n_act
                mr = r;
                spin_r = 0;
            else
                mr = r - n_act;
                spin_r = 1;
            end
            for s = 1:spa
                if s <= n_act
                    ms = s;
                    spin_s = 0;
                else
                    ms = s - n_act;
                    spin_s = 1;
                end
                if spin_r ~= spin_s
                    continue
                end
                V_spin(p, q, r, s) = V(act(mp), act(mq), act(mr), act(ms));
            end
        end
    end
end

% ---- 4.计算G_c----
% E_act = casscf_active_energy(c, h, V, act, n_inact, V_spin, fock, n_states, spa, n_act);
[D_act, D2] = casscf_active_rdm(c, fock, n_states, spa, n_act);
[sigma_c, E_act]= casscf_sigma_vector(c, h, V, act, n_inact, n_act, V_spin, fock, n_states, spa);
Gc = 2 * (sigma_c - E_act * c);
% 旋转后轨道的总能量（h、V 已在本函数第 2 步由累计 k 旋转）
E_f_rot = casscf_frozen_energy(h, V, n_inact);
E = E_f_rot + E_act + vnn;

% ---- 5. 轨道梯度 G^o：直接按式(87)(88)计算 ----
% 式(87) G_{pq} = <Phi|[E_pq,H]|Phi>
%        = sum_s h_{qs} D_{ps} - sum_r h_{rp} D_{rq}
%          + 1/2 sum_{a,b,c,d}(ab|cd)[ delta_{qa} d_{pb,cd} - delta_{pb} d_{aq,cd}
%                                     + delta_{qc} d_{ab,pd} - delta_{pd} d_{ab,cq} ]
% 式(88) 反称激发 X_{pq} = E_{pq} - E_{qp}，轨道梯度
%        G^o_{pq} = -<Phi|[X_{pq},H]|Phi> = -2 G_{pq}（实波函数下 G 反对称）

% 全空间 1-RDM D_{pq}：非活性双占据填 2，活性块填 D_act，虚轨道为 0。
Dfull = zeros(M, M);
for i = 1:n_inact
    Dfull(i, i) = 2;
end
for u = 1:n_act
    for v = 1:n_act
        Dfull(act(u), act(v)) = D_act(u, v);
    end
end

% 全空间 2-RDM d_{pqrs}：先铺平均场部分 d = D*D - 1/2 D_{ps} D_{rq}，
% 再把活性四指标块替换成 CI 的 D2，此时累积量 lambda 的贡献自动并入。
d = zeros(M, M, M, M);
for p = 1:M
    for q = 1:M
        for r = 1:M
            for s = 1:M
                d(p, q, r, s) = Dfull(p, q) * Dfull(r, s) - 0.5 * Dfull(p, s) * Dfull(r, q);
            end
        end
    end
end
for p = 1:n_act
    for q = 1:n_act
        for r = 1:n_act
            for s = 1:n_act
                d(act(p), act(q), act(r), act(s)) = D2(p, q, r, s);
            end
        end
    end
end

% 式(87)：广义 Fock 的反对称部分 G_{pq}
G = zeros(M, M);
for p = 1:M
    for q = 1:M
        % 一体项 sum_s h_{qs} D_{ps} - sum_r h_{rp} D_{rq}
        g1 = 0;
        for s = 1:M
            g1 = g1 + h(q, s) * Dfull(p, s);
        end
        for r = 1:M
            g1 = g1 - h(r, p) * Dfull(r, q);
        end
        % 二体项：delta 消掉一个指标后四项三重求和
        t1 = 0;
        for b = 1:M
            for cc = 1:M
                for dd = 1:M
                    t1 = t1 + V(q, b, cc, dd) * d(p, b, cc, dd);    % delta_{qa}
                end
            end
        end
        t2 = 0;
        for a = 1:M
            for cc = 1:M
                for dd = 1:M
                    t2 = t2 + V(a, p, cc, dd) * d(a, q, cc, dd);    % delta_{pb}
                end
            end
        end
        t3 = 0;
        for a = 1:M
            for b = 1:M
                for dd = 1:M
                    t3 = t3 + V(a, b, q, dd) * d(a, b, p, dd);      % delta_{qc}
                end
            end
        end
        t4 = 0;
        for a = 1:M
            for b = 1:M
                for cc = 1:M
                    t4 = t4 + V(a, b, cc, p) * d(a, b, cc, q);      % delta_{pd}
                end
            end
        end
        G(p, q) = g1 + 0.5 * (t1 - t2 + t3 - t4);
    end
end

% 式(88)：G^o_{pq} = -2 G_{pq}，按 (虚,非活)(活,非活)(虚,活) 顺序打包
Go = zeros(nv, 1);
idx = 0;
idx = idx + 1;  
Go(idx) = -2 * G(virt, 1);
for t = act
    idx = idx + 1;
    Go(idx) = -2 * G(t, 1);
end
for t = act
    idx = idx + 1;
    Go(idx) = -2 * G(virt, t);
end

% ---- 6. 联合梯度 g_all = [Gc; Go] ----
% g_all = [Gc; Go];

% ---- 7. CI-CI 海森 E^cc = 2(H - E_act I)（式 96），显式构造 H_eff ----
H_eff = zeros(n_states, n_states);
for J = 1:n_states
    e = zeros(n_states, 1);  e(J) = 1;
    H_eff(:, J) = casscf_sigma_vector(e, h, V, act, n_inact, n_act, V_spin, fock, n_states, spa);
end
Ecc = 2 * (H_eff - E_act * eye(n_states));

% ---- 7.5 广义 Fock 预构造（E^oo/E^co 海森用）----
% 非活性库仑交换：vhf_c(p,q) = sum_i [2(pq|ii) - (pi|iq)]
vhf_c = zeros(M, M);
for p = 1:M
    for q = 1:M
        s = 0;
        for i = 1:n_inact
            s = s + 2*V(p,q,i,i) - V(p,i,i,q);
        end
        vhf_c(p, q) = s;
    end
end

% 活性库仑交换：vhf_a(p,q) = sum_{u,v} D_act(u,v)[(pq|uv) - 1/2 (pu|qv)]
vhf_a = zeros(M, M);
for p = 1:M
    for q = 1:M
        s = 0;
        for u = 1:n_act
            for v = 1:n_act
                s = s + D_act(u,v) * (V(p,q,act(u),act(v)) - 0.5*V(p,act(u),q,act(v)));
            end
        end
        vhf_a(p, q) = s;
    end
end
vhf_ca = vhf_c + vhf_a;

% 2RDM 贡献：g_dm2(p,q) = sum_{r,s,t} V(p,act(r),act(s),act(t)) * D2(s,t,r,q)
g_dm2 = zeros(M, n_act);
for p = 1:M
    for q = 1:n_act
        s = 0;
        for r = 1:n_act
            for ss = 1:n_act
                for t = 1:n_act
                    s = s + V(p, act(r), act(ss), act(t)) * D2(ss, t, r, q);
                end
            end
        end
        g_dm2(p, q) = s;
    end
end

% 广义 Fock：
%   非活性列 g(:,i) = 2(h + vhf_c + vhf_a)(:,i)
%   活性列   g(:,t) = sum_u (h + vhf_c)(:,act(u)) D_act(u,t) + g_dm2(:,t)
gpq = zeros(M, M);
for p = 1:M
    for i = 1:n_inact
        gpq(p, i) = 2 * (h(p, i) + vhf_ca(p, i));
    end
    for t = 1:n_act
        col = 0;
        for u = 1:n_act
            col = col + (h(p, act(u)) + vhf_c(p, act(u))) * D_act(u, t);
        end
        gpq(p, act(t)) = col + g_dm2(p, t);
    end
end

% ---- 8. 预构造 hdm2(p,u,r,v)（E^oo 两体 2RDM 收缩用）----
% hdm2(p,u,r,v) = sum_{a,b} V(p,r,act(a),act(b)) D2(a,b,u,v)
%               + sum_{a,b} V(p,act(a),r,act(b)) [D2(u,a,b,v) + D2(a,u,b,v)]
hdm2 = zeros(M, n_act, M, n_act);
for p = 1:M
    for u = 1:n_act
        for r = 1:M
            for v = 1:n_act
                s = 0;
                for a = 1:n_act
                    for b = 1:n_act
                        s = s + V(p, r, act(a), act(b)) * D2(a, b, u, v);
                        s = s + V(p, act(a), r, act(b)) * (D2(u, a, b, v) + D2(a, u, b, v));
                    end
                end
                hdm2(p, u, r, v) = s;
            end
        end
    end
end

% ---- 9. 联合海森方阵 [E^cc  E^co;  E^oc  E^oo] ----
% 逐列构造：对第 ib 个非冗余旋转分量，取其反厄米方向 x1（对应 X_rs = E_rs - E_sr），
% 算该方向上的交叉海森 E^co 与轨道-轨道海森 E^oo。E^oo 按式 (98) 的双重对易子
%     E^oo_{pq,rs} = <Phi|[X_rs,[X_pq,H]]|Phi>
Eoo = zeros(nv, nv);
Eco = zeros(n_states, nv);
for ib = 1:nv
    eb = zeros(nv, 1);  eb(ib) = 1;
    Gb = zeros(M, M);
    idx = 0;
    idx = idx + 1;  Gb(virt, 1) = eb(idx);
    for t = act
        idx = idx + 1;  Gb(t, 1) = eb(idx);
    end
    for t = act
        idx = idx + 1;  Gb(virt, t) = eb(idx);
    end
    x1 = Gb - Gb';

    % ---- 9.1 E^oo：双重对易子 <Phi|[X_rs,[X_pq,H]]|Phi> 的一体、两体展开 ----
    % 总 1RDM：dm1 = 非活性 2 对角 + 活性 D_act
    dm1 = zeros(M, M);
    for i = 1:n_inact
        dm1(i, i) = 2;
    end
    for u = 1:n_act
        for v = 1:n_act
            dm1(act(u), act(v)) = D_act(u, v);
        end
    end

    x2 = zeros(M, M);
    tmp = zeros(M, M);
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                s = s + h(p, r) * x1(r, q);
            end
            tmp(p, q) = s;
        end
    end
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                s = s + tmp(p, r) * dm1(r, q);
            end
            x2(p, q) = x2(p, q) + s;
        end
    end
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                s = s + (gpq(p, r) + gpq(r, p)) * x1(r, q);
            end
            x2(p, q) = x2(p, q) - 0.5 * s;
        end
    end
    for p = 1:n_inact
        for q = 1:M
            s = 0;
            for r = n_inact+1:M
                s = s + x1(p, r) * vhf_ca(r, q);
            end
            x2(p, q) = x2(p, q) + 2 * s;
        end
    end
    for p = 1:n_act
        for q = 1:M
            s = 0;
            for r = 1:M
                rowsum = 0;
                for u = 1:n_act
                    rowsum = rowsum + D_act(p, u) * x1(act(u), r);
                end
                s = s + rowsum * vhf_c(r, q);
            end
            x2(act(p), q) = x2(act(p), q) + s;
        end
    end
    for p = 1:M
        for u = 1:n_act
            s = 0;
            for r = 1:M
                for v = 1:n_act
                    s = s + hdm2(p, u, r, v) * x1(r, act(v));
                end
            end
            x2(p, act(u)) = x2(p, act(u)) + s;
        end
    end
    P3 = zeros(M, M);
    for p = 1:n_inact
        for q = n_inact+1:M
            P3(p, q) = x1(p, q);
        end
    end
    P3 = P3 + P3';
    P4 = zeros(M, M);
    for p = 1:n_act
        for q = 1:M
            s = 0;
            for u = 1:n_act
                s = s + D_act(p, u) * x1(act(u), q);
            end
            P4(act(p), q) = s;
        end
    end
    P4 = P4 + P4';
    J3 = zeros(M, M);
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                for ss = 1:M
                    s = s + V(p,q,r,ss) * P3(r,ss);
                end
            end
            J3(p, q) = s;
        end
    end
    K3 = zeros(M, M);
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                for ss = 1:M
                    s = s + V(p,r,q,ss) * P3(r,ss);
                end
            end
            K3(p, q) = s;
        end
    end
    F0 = 2*J3 - K3;
    P34 = 2*P3 + P4;
    J34 = zeros(M, M);
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                for ss = 1:M
                    s = s + V(p,q,r,ss) * P34(r,ss);
                end
            end
            J34(p, q) = s;
        end
    end
    K34 = zeros(M, M);
    for p = 1:M
        for q = 1:M
            s = 0;
            for r = 1:M
                for ss = 1:M
                    s = s + V(p,r,q,ss) * P34(r,ss);
                end
            end
            K34(p, q) = s;
        end
    end
    F1 = 2*J34 - K34;
    for p = 1:n_act
        for q = 1:M
            s = 0;
            for u = 1:n_act
                s = s + D_act(p, u) * F0(act(u), q);
            end
            x2(act(p), q) = x2(act(p), q) + s;
        end
    end
    for p = 1:n_inact
        for q = n_inact+1:M
            x2(p, q) = x2(p, q) + F1(p, q);
        end
    end

    x2 = x2 - x2';
    idx = 0;
    idx = idx + 1;  Eoo(idx, ib) = 2 * x2(virt, 1);
    for t = act
        idx = idx + 1;  Eoo(idx, ib) = 2 * x2(t, 1);
    end
    for t = act
        idx = idx + 1;  Eoo(idx, ib) = 2 * x2(virt, t);
    end

    % ---- 9.2 E^co：交叉海森 E^co_{u,rs} = d^2E/(dc_u dK_rs) ----
    % 由 G^c_u = 2(sum_J H_uJ c_J - E c_u) 对 K_rs 求偏导，旋转方向 x1 作用在
    % H 与 E 上，得
    %   E^co_{u,rs} = 2 [ <Psi_u|[X_rs,H]|Phi> - <Phi|[X_rs,H]|Phi> c_u ] .
    % <Psi_u|[X_rs,H]|Phi> 即用“旋转后”的一体 h1aa、两体 aaaa 作用在 c0 上的 sigma；
    % <Phi|[X_rs,H]|Phi> 即 c0 与该 sigma 的内积。故
    %   kci0 = sigma(h1aa, aaaa, c0) - (c0'*sigma) c0 ，  E^co(:,ib) = 2*kci0 。
    rc = x1(:, 1:n_inact);
    ra = x1(:, n_inact+1:nocc);
    ddm_c = zeros(M, M);
    for p = 1:M
        for i = 1:n_inact
            ddm_c(p, i) = 2 * rc(p, i);
            ddm_c(i, p) = ddm_c(i, p) + 2 * rc(p, i);
        end
    end

    % jk(u,v) = sum_{i,q} [V(i,q,act(u),act(v)) - 1/2 V(i,act(u),q,act(v))] ddm_c(i,q)
    jk = zeros(n_act, n_act);
    for u = 1:n_act
        for v = 1:n_act
            s = 0;
            for i = 1:M
                for q = 1:M
                    s = s + (V(i, q, act(u), act(v)) - 0.5*V(i, act(u), q, act(v))) * ddm_c(i, q);
                end
            end
            jk(u, v) = s;
        end
    end

    % aaaa(p,q,r,s) = sum_i x1(i,act(p)) V(i,act(q),act(r),act(s))，再按
    % (p<->q)、(pq<->rs) 完全对称化，共四项：
    %   A(p,q,r,s) + A(q,p,r,s) + A(r,s,p,q) + A(s,r,p,q)
    aaaa = zeros(n_act, n_act, n_act, n_act);
    for p = 1:n_act
        for q = 1:n_act
            for r = 1:n_act
                for s = 1:n_act
                    acc = 0;
                    for i = 1:M
                        acc = acc + x1(i, act(p)) * V(i, act(q), act(r), act(s));
                    end
                    aaaa(p, q, r, s) = acc;
                end
            end
        end
    end
    aaaa2 = zeros(n_act, n_act, n_act, n_act);
    for p = 1:n_act
        for q = 1:n_act
            for r = 1:n_act
                for s = 1:n_act
                    aaaa2(p,q,r,s) = aaaa(p,q,r,s) + aaaa(q,p,r,s) + aaaa(r,s,p,q) + aaaa(s,r,p,q);
                end
            end
        end
    end
    aaaa = aaaa2;

    % h1aa(p,q) = sum_i (h+vhf_c)(act(p),i) x1(i,act(q)) + 转置 + jk
    h1aa = zeros(n_act, n_act);
    for p = 1:n_act
        for q = 1:n_act
            s = 0;
            for i = 1:M
                s = s + (h(act(p), i) + vhf_c(act(p), i)) * x1(i, act(q));
            end
            t = 0;
            for i = 1:M
                t = t + (h(act(q), i) + vhf_c(act(q), i)) * x1(i, act(p));
            end
            h1aa(p, q) = s + t + jk(p, q);
        end
    end

    % 用已有 sigma（n_inact=0，只给活性块）算 <Psi_u|[X_rs,H]|Phi>，
    % 再减去其与 c0 的投影项，得到 kci0。
    h_tmp = zeros(M, M);  h_tmp(act, act) = h1aa;
    V_tmp = zeros(M, M, M, M);  V_tmp(act, act, act, act) = aaaa;
    V_spin_rot = zeros(spa, spa, spa, spa);
    for p = 1:spa
        if p <= n_act
            mp = p; sp_ = 0;
        else
            mp = p - n_act; sp_ = 1;
        end
        for q = 1:spa
            if q <= n_act
                mq = q; sq_ = 0;
            else
                mq = q - n_act; sq_ = 1;
            end
            if sp_ ~= sq_
                continue
            end
            for r = 1:spa
                if r <= n_act
                    mr = r; sr_ = 0;
                else
                    mr = r - n_act; sr_ = 1;
                end
                for s = 1:spa
                    if s <= n_act
                        ms = s; ss_ = 0;
                    else
                        ms = s - n_act; ss_ = 1;
                    end
                    if sr_ ~= ss_
                        continue
                    end
                    V_spin_rot(p, q, r, s) = aaaa(mp, mq, mr, ms);
                end
            end
        end
    end
    kci0 = casscf_sigma_vector(c, h_tmp, V_tmp, act, 0, n_act, V_spin_rot, fock, n_states, spa);
    kci0 = kci0 - (kci0' * c) * c;

    Eco(:, ib) = 2 * kci0;
end
Eoc = Eco';
end
