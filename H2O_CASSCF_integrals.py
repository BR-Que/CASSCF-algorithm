import numpy as np
from scipy.linalg import eigh
from scipy.io import savemat
from pyscf import gto

# 自定义收缩高斯基组：氧 3 条 s 型轨道、每个氢 3 条 s 型轨道，共 9 个空间轨道
custom_basis = {
    'O': [[0, (5484.6717, 0.0018311), (825.23495, 0.0139501),
              (188.04696, 0.0684451), (52.9645, 0.2327143),
              (16.89757, 0.4701930), (5.7996353, 0.3585209)],
          [0, (15.539616, -0.1107775), (3.5999336, -0.1480263),
              (1.0137618, 1.1307670)],
          [0, (0.2700058, 1.0)]],
    'H': [[0, (13.01, 0.019685), (1.962, 0.137977), (0.4446, 0.478148),
              (0.122, 0.50124)],
          [0, (0.122, 1.0)],
          [0, (0.036, 1.0)]],
}

# 构建水分子（核坐标单位 bohr）
mol = gto.M(
    atom=[
        ['O', (0.0, 0.0, 0.0)],               # 氧在原点
        ['H', (1.42994, 0.0, 1.10718)],       # 氢 1
        ['H', (-1.42994, 0.0, 1.10718)],      # 氢 2
    ],
    basis=custom_basis,
    unit='Bohr',
    charge=0,
    spin=0,
)

# 原子轨道积分
S    = mol.intor('int1e_ovlp')   # 重叠积分
T    = mol.intor('int1e_kin')    # 动能积分
Vnuc = mol.intor('int1e_nuc')    # 核吸引积分
vint = mol.intor('int2e')        # 双电子积分（化学家记号 (ij|kl)）
vnn  = mol.energy_nuc()          # 核间排斥能

orbit_space = S.shape[0]         # = 9

# Löwdin 对称正交化：X = S^{-1/2}，满足 X^T S X = I
Svalue, Umatrix = eigh(S)                    # S = U diag(Svalue) U^T
Umatrix = Umatrix @ np.diag(1.0 / np.sqrt(Svalue))

# 单体算符的正交基变换
h_pq = Umatrix.T @ (T + Vnuc) @ Umatrix       # 9x9 正交基单体矩阵

# 两体积分的显式变换：V_pqrs = sum (il|jk) X_ip X_lq X_jr X_ks
V_pqrs = np.einsum('ip,lq,jr,ks,iljk->pqrs',
                   Umatrix, Umatrix, Umatrix, Umatrix, vint)

# 保存空间基（CASSCF 在空间轨道基上做活性空间 CI 与轨道旋转，
# 自旋块由 MATLAB 在活性空间内部自行构造）
savemat('casscf_integrals.mat', {'h_pq': h_pq, 'V_pqrs': V_pqrs, 'vnn': vnn})

# ================== PySCF CASSCF 基态能量（用于对比） ==================
# 轨道取 h 对角化轨道（单体哈密顿量的本征轨道），与 MATLAB 完全一致
from pyscf import scf
from pyscf import mcscf

hval, C_ortho = eigh(h_pq)          # 正交基单体 h 的能量排序本征轨道
C_ao = Umatrix @ C_ortho            # 变换回原子轨道基

mf = scf.RHF(mol)
mf.verbose = 0

mc = mcscf.CASSCF(mf, 7, 8)         # CAS(8,7)：7 条活性空间轨道、8 个活性电子
mc.verbose = 0
mc.mo_coeff = C_ao
mc.conv_tol = 1e-12
mc.max_cycle_macro = 100
e_casscf = mc.kernel()[0]
print('PySCF CASSCF(8,7) 基态能量 = %.10f a.u.' % e_casscf)
