function [D_act, D2] = casscf_active_rdm(c, fock, n_states, spa, n_act)
% 活性空间约化密度矩阵：由 CI 系数 c 计算空间轨道 1RDM 与 2RDM
% 输入：
%   c        活性空间 CI 系数列向量 (n_states x 1)
%   fock     Fock 态矩阵 (n_states x spa)，每行是 0/1 占据向量
%   n_states Fock 态总数
%   spa      活性自旋轨道数
%   n_act    活性空间轨道数
% 输出：
%   D_act  空间轨道 1RDM (n_act x n_act)
%   D2     空间轨道 2RDM (n_act x n_act x n_act x n_act)

% ---- 预计算：Fock 态整数编码、排序索引、占位/空自旋轨道列表 ----
% 权重 w(s) = 2^(s-1)，把 0/1 行编码成唯一整数；排序后用二分查找定位行号，
w = zeros(1, spa);
w(1) = 1;
for s = 2:spa
    w(s) = 2 * w(s - 1);
end

code = zeros(n_states, 1);
occ_list = cell(n_states, 1);
virt_list = cell(n_states, 1);
for j = 1:n_states
    fj = fock(j, :);
    codej = 0;
    o = zeros(1, spa);  no = 0;
    v = zeros(1, spa);  nv = 0;
    for s = 1:spa
        if fj(s) == 1
            codej = codej + w(s);
            no = no + 1;  o(no) = s;
        else
            nv = nv + 1;  v(nv) = s;
        end
    end
    code(j) = codej;
    occ_list{j} = o(1:no);
    virt_list{j} = v(1:nv);
end
[code_sorted, perm] = sort(code);

% ---- 1RDM（自旋轨道）----
D_spin = zeros(spa, spa);
for j = 1:n_states
    cj = c(j);
    if cj == 0
        continue
    end
    o = occ_list{j};
    for k = 1:numel(o)
        D_spin(o(k), o(k)) = D_spin(o(k), o(k)) + cj*cj;
    end
    fj = fock(j, :);
    v = virt_list{j};
    for kt = 1:numel(o)
        t = o(kt);
        st = (-1)^sum(fj(1:t-1));
        ft = fj; ft(t) = 0;
        for ks = 1:numel(v)
            s = v(ks);
            if (s <= n_act) ~= (t <= n_act)
                continue
            end
            ss = (-1)^sum(ft(1:s-1));
            fs = ft; fs(s) = 1;
            cf = 0;
            for u = 1:spa
                cf = cf + fs(u) * w(u);
            end
            kb = bsearch(code_sorted, cf);
            if kb == 0
                continue
            end
            i = perm(kb);
            D_spin(s, t) = D_spin(s, t) + c(i)*cj*(st*ss);
        end
    end
end

% 空间轨道 1RDM：D(p,q) = D_spin(p,q) + D_spin(p+n_act, q+n_act)
D_act = zeros(n_act, n_act);
for p = 1:n_act
    for q = 1:n_act
        D_act(p, q) = D_spin(p, q) + D_spin(p + n_act, q + n_act);
    end
end

% ---- 2RDM（自旋轨道）Gam(p,q,r,s) = <a_p^dag a_r^dag a_s a_q> ----
% 用通用算符应用（含 p=q、p=s 等退化情形），泡利规则自动筛掉非法项
Gam = zeros(spa, spa, spa, spa);
for j = 1:n_states
    cj = c(j);
    if cj == 0
        continue
    end
    fj = fock(j, :);
    o = occ_list{j};
    for kq = 1:numel(o)
        q = o(kq);
        s1 = (-1)^sum(fj(1:q-1));
        f1 = fj; f1(q) = 0;
        for ks = 1:numel(o)
            s = o(ks);
            if s == q
                continue
            end
            s2 = (-1)^sum(f1(1:s-1));
            f2 = f1; f2(s) = 0;
            for r = 1:spa
                if f2(r) == 1
                    continue
                end
                s3 = (-1)^sum(f2(1:r-1));
                f3 = f2; f3(r) = 1;
                for p = 1:spa
                    if p == r
                        continue
                    end
                    if f3(p) == 1
                        continue
                    end
                    s4 = (-1)^sum(f3(1:p-1));
                    f4 = f3; f4(p) = 1;
                    cf = 0;
                    for u = 1:spa
                        cf = cf + f4(u) * w(u);
                    end
                    kb = bsearch(code_sorted, cf);
                    if kb == 0
                        continue
                    end
                    i = perm(kb);
                    Gam(p, q, r, s) = Gam(p, q, r, s) + c(i)*cj*(s1*s2*s3*s4);
                end
            end
        end
    end
end

% 空间轨道 2RDM：d(p,q,r,s) = sum_sigma sum_tau Gam(p_sigma, q_sigma, r_tau, s_tau)
D2 = zeros(n_act, n_act, n_act, n_act);
for p = 1:n_act
    for q = 1:n_act
        for r = 1:n_act
            for s = 1:n_act
                D2(p, q, r, s) = Gam(p, q, r, s) ...
                               + Gam(p, q, r + n_act, s + n_act) ...
                               + Gam(p + n_act, q + n_act, r, s) ...
                               + Gam(p + n_act, q + n_act, r + n_act, s + n_act);
            end
        end
    end
end
end
