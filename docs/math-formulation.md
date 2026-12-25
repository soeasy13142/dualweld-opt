# DualWeld-Opt 数学原理与算法推导附录

> 本文档为 `DualWeld-Opt` 系统的硕士学位论文级数学建模与算法推导附录，所有符号、坐标系约定、参数边界与目标函数均与 `src/dualweld_opt/` 核心实现及 [configs/cell_default.yaml](../configs/cell_default.yaml) 严格一致。

---

## 第 1 节：双件 3D 网格求交、熔池基准法向与等弧长 Bishop 标架

### 1.1 BVH 加速与非共面三角形 Möller 精确求交

给定装配体中两个经过去退化面与法向一致性修复的封闭三角网格 $\mathcal{M}_A = (\mathcal{V}_A, \mathcal{F}_A)$ 与 $\mathcal{M}_B = (\mathcal{V}_B, \mathcal{F}_B)$（单位：$\text{mm}$）。前端首先分别对两网格的三角面片构建轴对齐包围盒层次树（AABB BVH），在粗筛阶段过滤出所有包围盒重叠的候选面片对 $(f_a, f_b) \in \mathcal{F}_A \times \mathcal{F}_B$。

设面片 $f_a$ 的三个顶点为 $\{\mathbf{v}_{a,0}, \mathbf{v}_{a,1}, \mathbf{v}_{a,2}\}$，单位外法向为 $\mathbf{n}_A$；面片 $f_b$ 的三个顶点为 $\{\mathbf{v}_{b,0}, \mathbf{v}_{b,1}, \mathbf{v}_{b,2}\}$，单位外法向为 $\mathbf{n}_B$。计算两三角面片各自顶点到对方支撑平面的有向距离：

$$
d_{A,i} = (\mathbf{v}_{a,i} - \mathbf{v}_{b,0}) \cdot \mathbf{n}_B, \qquad
d_{B,i} = (\mathbf{v}_{b,i} - \mathbf{v}_{a,0}) \cdot \mathbf{n}_A, \qquad i \in \{0, 1, 2\}
$$

若 $\{d_{A,i}\}$ 或 $\{d_{B,i}\}$ 全严格同号（阈值 $\epsilon_{\text{plane}} = 10^{-9}\text{ mm}$），则两三角形不相交。对于跨越平面的非共面候选对，计算交线方向向量：

$$
\mathbf{d} = \mathbf{n}_A \times \mathbf{n}_B, \qquad \hat{\mathbf{d}} = \frac{\mathbf{d}}{\|\mathbf{d}\|_2} \quad (\|\mathbf{d}\|_2 \ge 10^{-7})
$$

在每个三角形内部，求取零点顶点（$|d| \le \epsilon_{\text{plane}}$）及异号边插值交点 $\mathbf{v}_i + \frac{d_i}{d_i - d_j}(\mathbf{v}_j - \mathbf{v}_i)$，将其投影至交线轴 $\hat{\mathbf{d}}$ 得到区间 $[t_{A,\text{lo}}, t_{A,\text{hi}}]$ 与 $[t_{B,\text{lo}}, t_{B,\text{hi}}]$。若重叠区间满足：

$$
t_{\text{lo}} = \max(t_{A,\text{lo}}, t_{B,\text{lo}}), \qquad
t_{\text{hi}} = \min(t_{A,\text{hi}}, t_{B,\text{hi}}), \qquad
t_{\text{hi}} - t_{\text{lo}} > 10^{-5}\text{ mm}
$$

则输出精确 3D 交线段 $(\mathbf{p}_0, \mathbf{p}_1)$，并携带两侧面片外法向 $(\mathbf{n}_A, \mathbf{n}_B)$。随后通过 KD-Tree 邻域查询与并查集（Union-Find）将微小容差内重合的端点焊接为无向图顶点，裁剪浮标毛刺短边并按连通分支追踪为有序开放或闭合折线。

### 1.2 双侧角平分熔池基准法向与局部二面角

在每个焊缝交点处，根据相邻面片按线段长度加权平滑得到单位外法向 $\mathbf{u}_A = \hat{\mathbf{n}}_A$ 与 $\mathbf{u}_B = \hat{\mathbf{n}}_B$。定义激光焊缝两侧母材的**开口二面角** $\phi_{\text{dihedral}} \in [0, \pi]$（用于锐角侧干涉约束）与**双侧角平分熔池基准法向** $\mathbf{n}_{\text{pool}}$ 为：

$$
\phi_{\text{dihedral}} = \arccos\big(\operatorname{clip}(-\mathbf{u}_A \cdot \mathbf{u}_B,\, -1,\, 1)\big)
$$

$$
\mathbf{n}_{\text{pool}} =
\begin{cases}
\dfrac{\mathbf{u}_A + \mathbf{u}_B}{\|\mathbf{u}_A + \mathbf{u}_B\|_2}, & \|\mathbf{u}_A + \mathbf{u}_B\|_2 \ge 10^{-3} \\[8pt]
\dfrac{\mathbf{t} \times \mathbf{u}_A}{\|\mathbf{t} \times \mathbf{u}_A\|_2}, & \text{近 } 180^\circ \text{ 共面退化回退}
\end{cases}
$$

### 1.3 等弧长 $C^2$ 三次 B-Spline 光顺与 Bishop 平行传输标架

对原始有序焊缝点列作微步长去重后，先以累加弦长参数化拟合三次插值样条 $\mathbf{p}(u)$（闭合缝采用周期边界 `periodic`，开放缝采用非扭结边界 `not-a-knot`），执行**两遍精细数值弧长积分**重参数化：

$$
s(u) = \int_0^u \|\mathbf{p}'(\xi)\|_2\,\mathrm{d}\xi, \qquad L_{\text{seam}} = s(u_{\max}), \qquad s_{\text{norm}} = \frac{s}{L_{\text{seam}}} \in [0, 1]
$$

经轻度高斯抑制网格面片锯齿噪声后再次拟合等弧长三次 $C^2$ 样条 $\mathbf{p}(s)$，获得各采样点处的单位切矢 $\mathbf{t}_i = \mathbf{p}'(s_i)/\|\mathbf{p}'(s_i)\|_2$ 与几何曲率 $\kappa_i = \|\mathbf{p}'(s_i) \times \mathbf{p}''(s_i)\|_2 / \|\mathbf{p}'(s_i)\|_2^3$。

为避免 Frenet 标架在拐点或零曲率直线段发生 $180^\circ$ 突然翻转，采用 **Wang 等人（2008）双反射法（Double Reflection）** 递推构造无扭转的 Bishop 平行传输标架 $\{\mathbf{n}_i^{\text{B}}, \mathbf{b}_i^{\text{B}}\}$：

$$
\mathbf{v}_1 = \mathbf{p}_{i+1} - \mathbf{p}_i, \qquad c_1 = \|\mathbf{v}_1\|_2^2
$$

$$
\mathbf{n}_L = \mathbf{n}_i^{\text{B}} - \frac{2(\mathbf{v}_1 \cdot \mathbf{n}_i^{\text{B}})}{c_1}\mathbf{v}_1, \qquad
\mathbf{t}_L = \mathbf{t}_i - \frac{2(\mathbf{v}_1 \cdot \mathbf{t}_i)}{c_1}\mathbf{v}_1
$$

$$
\mathbf{v}_2 = \mathbf{t}_{i+1} - \mathbf{t}_L, \qquad c_2 = \|\mathbf{v}_2\|_2^2, \qquad
\mathbf{n}_{i+1}^{\text{B}} = \mathbf{n}_L - \frac{2(\mathbf{v}_2 \cdot \mathbf{n}_L)}{c_2}\mathbf{v}_2
$$

对闭合焊缝，将终点传输回起点产生的和乐度（Holonomy）角偏差 $\Theta_{\text{hol}} = \operatorname{atan2}(\mathbf{n}_{\text{wrap}} \cdot \mathbf{b}_0^{\text{B}},\, \mathbf{n}_{\text{wrap}} \cdot \mathbf{n}_0^{\text{B}})$ 按线性角度修正 $-\Theta_{\text{hol}}\, s_{\text{norm}}$ 均匀消解至整圈；最终通过平滑绕切向滚转角 $\theta_{\text{roll}}(s)$ 将 Bishop 法向柔和对齐至正交投影熔池法向，构造严格右手正交的焊缝局部标架矩阵：

$$
R_{\text{part}}^{\text{seam}}(s) = \big[\mathbf{t}(s),\; \mathbf{b}(s),\; \mathbf{n}_{\text{pool}}(s)\big] \in SO(3), \qquad \mathbf{b}(s) = \mathbf{n}_{\text{pool}}(s) \times \mathbf{t}(s)
$$

---

## 第 2 节：异构双臂 Pieper 8 分支解析逆解、ABB `confdata` 与闭链相对雅可比

### 2.1 ABB 零位连杆链与统一参数化几何模型

本系统将 `ROB_1`（`IRB 2600-20/1.65`）与 `ROB_2`（`IRB 1600-10/1.45`）统一建模为含任意腕部偏置 $a_3$ 的球形腕 6 轴机械臂，控制器角 $\mathbf{q}_{\text{ctrl}} \in \mathbb{R}^6$ 与运动学模型角 $\mathbf{q} \in \mathbb{R}^6$ 的校准关系为 $\mathbf{q} = \mathbf{s} \odot \mathbf{q}_{\text{ctrl}} + \mathbf{q}_{\text{off}}$。在零位 $\mathbf{q} = \mathbf{0}$ 下，从基座 $T_{\text{world}}^{\text{base}} = \text{Trans}(x_b, y_b, z_b)\,R_z(\theta_{bz})$ 到法兰 `tool0` 的正向运动学链为：

$$
\begin{aligned}
T_0^1(q_1) &= R_z(q_1), &
T_1^2(q_2) &= \text{Trans}(a_1, 0, d_1)\,R_y(q_2), \\
T_2^3(q_3) &= \text{Trans}(0, 0, a_2)\,R_y(q_3), &
T_3^4(q_4) &= \text{Trans}(0, 0, a_3)\,R_x(q_4), \\
T_4^5(q_5) &= \text{Trans}(d_4, 0, 0)\,R_y(q_5), &
T_5^6(q_6) &= \text{Trans}(d_6, 0, 0)\,R_x(q_6)\,R_y(+90^\circ)
\end{aligned}
$$

两臂官方名义参数（单位：$\text{mm}$）取自 `configs/cell_default.yaml`：
- `ROB_1`（`IRB 2600-20/1.65`）：$d_1=445,\; a_1=150,\; a_2=700,\; a_3=115,\; d_4=795,\; d_6=85$；
- `ROB_2`（`IRB 1600-10/1.45`）：$d_1=486.5,\; a_1=150,\; a_2=700,\; a_3=0,\; d_4=600,\; d_6=65$，且 $J_6$ 施加光纤线缆防缠绕软限位 $[-165^\circ, +165^\circ]$。

### 2.2 统一 Pieper 8 分支解析 IK（含 $a_3$ 偏置与 $q_5=0$ 奇异退化）

给定世界系目标位姿 $T_{\text{world}}^{\text{tcp}}$ 与工具变换 $T_{\text{flange}}^{\text{tcp}}$，先转换至机械臂基座下的法兰目标位姿 $T_0^f = (T_{\text{world}}^{\text{base}})^{-1} T_{\text{world}}^{\text{tcp}} (T_{\text{flange}}^{\text{tcp}})^{-1} = \begin{bmatrix} R_f & \mathbf{p}_f \\ \mathbf{0}^T & 1 \end{bmatrix}$。由于法兰 $+Z$ 与第 5 轴系 $+X$ 对齐，剥离法兰延伸段 $d_6$ 得到腕心位置 $\mathbf{p}_w$ 与去除末尾 $R_y(+90^\circ)$ 后的腕姿态 $R_0^{6'}$：

$$
\mathbf{p}_w = \mathbf{p}_f - d_6 \mathbf{r}_{f,3} = [w_x, w_y, w_z]^T, \qquad R_0^{6'} = R_f R_y(-90^\circ)
$$

记位编码分支索引 $\text{branch\_id} = 4 b_s + 2 b_e + b_w \in \{0,\dots,7\}$：

1. **肩部分支 $b_s \in \{0, 1\}$（求解 $q_1$）**：
   $$
   q_1^{(0)} = \operatorname{atan2}(w_y, w_x), \qquad q_1^{(1)} = \operatorname{wrap}_{(-\pi,\pi]}\big(q_1^{(0)} + \pi\big)
   $$
2. **肘部分支 $b_e \in \{0, 1\}$（含 $a_3$ 偏置求解 $q_2, q_3$）**：
   令 $r_w = w_x \cos q_1 + w_y \sin q_1,\; x_{\text{eff}} = r_w - a_1,\; z_{\text{eff}} = w_z - d_1,\; d^2 = x_{\text{eff}}^2 + z_{\text{eff}}^2$。引入等效前臂长与结构偏置角：
   $$
   L_{34} = \sqrt{d_4^2 + a_3^2}, \qquad \phi_{34} = \operatorname{atan2}(a_3, d_4)
   $$
   由余弦定理几何关系可得 $\sin\theta_3 = \dfrac{a_2^2 + L_{34}^2 - d^2}{2 a_2 L_{34}}$。当 $|\sin\theta_3| \le 1$ 时，两肘构型对应 $\cos\theta_3 = \pm\sqrt{1 - \sin^2\theta_3}$：
   $$
   q_3 = \operatorname{wrap}_{(-\pi,\pi]}\big(\operatorname{atan2}(\sin\theta_3,\, \cos\theta_3) + \phi_{34}\big)
   $$
   记 $u = L_{34}\cos\theta_3,\; v = a_2 - L_{34}\sin\theta_3$，由 $R_y(q_2)$ 平面旋转方程解得：
   $$
   q_2 = \operatorname{atan2}(v x_{\text{eff}} - u z_{\text{eff}},\; u x_{\text{eff}} + v z_{\text{eff}})
   $$
3. **腕部分支 $b_w \in \{0, 1\}$（含 $q_5 = 0$ 奇异退化求解 $q_4, q_5, q_6$）**：
   计算腕部相对旋转矩阵 $M = (R_z(q_1) R_y(q_2 + q_3))^T R_0^{6'}$。令 $c_5 = M_{0,0}$，并取对称平均幅值 $s_5 = \frac{1}{2}\big(\sqrt{M_{1,0}^2 + M_{2,0}^2} + \sqrt{M_{0,1}^2 + M_{0,2}^2}\big)$：
   - **非奇异分支**（$s_5 \ge 10^{-7}$）：
     $$
     (q_4, q_5, q_6) = \begin{cases}
     \big(\operatorname{atan2}(M_{1,0}, -M_{2,0}),\; \operatorname{atan2}(s_5, c_5),\; \operatorname{atan2}(M_{0,1}, M_{0,2})\big), & b_w = 0 \\[4pt]
     \big(\operatorname{atan2}(-M_{1,0}, M_{2,0}),\; \operatorname{atan2}(-s_5, c_5),\; \operatorname{atan2}(-M_{0,1}, -M_{0,2})\big), & b_w = 1
     \end{cases}
     $$
   - **腕部奇异退化**（$s_5 < 10^{-7}$，即 $q_5 \approx 0$ 或 $\pm\pi$）：此时 $J_4$ 与 $J_6$ 共线，仅和角/差角可唯一确定。系统将 $q_4$ 锁定为参考角 $q_{4,\text{ref}}$（分支 $b_w=1$ 取 $q_{4,\text{ref}}+\pi$），从而保证关节角连续无跳变：
     $$
     q_5 = 0, \quad q_6 = \operatorname{wrap}\big(\operatorname{atan2}(M_{2,1}, M_{1,1}) - q_4\big) \quad (c_5 \ge 0)
     $$

### 2.3 ABB `confdata` 映射、归一化雅可比与 $6\times 12$ 闭链相对雅可比

针对控制器角 $\mathbf{q}_{\text{ctrl}}$，ABB RAPID 的构型记录 `confdata = [cf1, cf4, cf6, cfx]` 按 $90^\circ$ 象限映射定义为：

$$
\text{cf1} = \left\lfloor \frac{q_{1,\text{deg}} + 10^{-10}}{90} \right\rfloor, \quad
\text{cf4} = \left\lfloor \frac{q_{4,\text{deg}} + 10^{-10}}{90} \right\rfloor, \quad
\text{cf6} = \left\lfloor \frac{q_{6,\text{deg}} + 10^{-10}}{90} \right\rfloor, \quad
\text{cfx} = \text{branch\_id} \land 7
$$

取特征长度 $L_c = 1.0\text{ m}$，单臂世界坐标系归一化 $6\times 6$ 几何雅可比 $J_i(\mathbf{q}_i)$ 第 $j$ 列（$j=1,\dots,6$）为：

$$
J_{i,:,j} = \begin{bmatrix} \mathbf{a}_{i,j} \times \mathbf{l}_{i,j} \\ L_c\, \mathbf{a}_{i,j} \end{bmatrix}, \qquad
\mathbf{l}_{i,j} = 10^{-3}\big(\mathbf{p}_{\text{tcp},i} - \mathbf{p}_{\text{joint},i,j}\big) \quad (\text{单位：m/rad})
$$

其最小奇异值 $\sigma_{\min}(J_i) = \sigma_6(J_i)$ 与 Yoshikawa 可操作度 $w_i = \prod_{k=1}^6 \sigma_k(J_i)$ 直接刻画奇异裕度。记两臂末端在世界系中的位置差矢量为 $\mathbf{r}_m = 10^{-3}\big(\mathbf{p}_{\text{tcp2}} - \mathbf{p}_{\text{flange1}}\big)$，将 `ROB_1` 法兰速度旋量平移至重合焊点 $\mathbf{p}_{\text{tcp2}}$，即可构造 **$6 \times 12$ 闭链相对雅可比**：

$$
J_{\text{rel}}(\mathbf{q}_1, \mathbf{q}_2) = \begin{bmatrix} -J_{1,\text{at tcp2}} & J_2 \end{bmatrix} \in \mathbb{R}^{6 \times 12}, \qquad
J_{1,\text{at tcp2}} = \begin{bmatrix} J_{1,v} - [\mathbf{r}_m]_\times J_{1,\omega} \\ J_{1,\omega} \end{bmatrix}
$$

满足激光头相对工件焊点的瞬时相对旋量 $\boldsymbol{\xi}_{\text{rel}} = J_{\text{rel}}[\dot{\mathbf{q}}_1^T,\; \dot{\mathbf{q}}_2^T]^T$。

---

## 第 3 节：PA 重力嵌入降维、准周期 $SE(3)$ 拓扑闭合与 Stage I/II 优化

### 3.1 PA 平焊重力约束嵌入与闭链流形降维

设工件相对 `ROB_1` 法兰的刚性装夹变换为 $G = T_{\text{flange1}}^{\text{part}}$，沿焊缝 $s \in [0, 1]$ 定义 9 维任务冗余参数向量：

$$
\mathbf{r}(s) = \big[x_w,\; y_w,\; z_w,\; \phi_{\text{yaw}},\; \psi_{\text{torch}},\; \alpha_{\text{work}},\; \beta_{\text{travel}},\; \gamma_x,\; \gamma_y\big]^T \in \mathbb{R}^9
$$

其中 $(x_w, y_w, z_w)$ 为焊点在世界坐标系共享工作区的位置；$(\gamma_x, \gamma_y)$ 为相对世界 $+Z$ 重力反方向的微偏摆角（允许 $\theta_{\text{grav}} = \arccos(\cos\gamma_x \cos\gamma_y) \le 10^\circ$，优先趋近 $0^\circ$ 严格 PA 平焊）；$\phi_{\text{yaw}}$ 为绕世界 $+Z$ 偏航角；$(\alpha_{\text{work}}, \beta_{\text{travel}}, \psi_{\text{torch}})$ 分别为激光焊头的工作角、行走角及绕光轴对称自转角。

通过显式几何映射，由 $\mathbf{r}(s)$ 唯一生成两臂世界系目标位姿：

$$
R_{\text{world}}^{\text{seam}}(s) = R_z(\phi_{\text{yaw}})\,R_x(\gamma_x)\,R_y(\gamma_y), \qquad
R_{\text{world}}^{\text{part}}(s) = R_{\text{world}}^{\text{seam}}(s)\,\big(R_{\text{part}}^{\text{seam}}(s)\big)^T
$$

$$
\mathbf{p}_{\text{world}}^{\text{part}}(s) = \begin{bmatrix} x_w \\ y_w \\ z_w \end{bmatrix} - R_{\text{world}}^{\text{part}}(s)\,\mathbf{p}_{\text{part}}^{\text{seam}}(s), \qquad
T_{\text{world}}^{\text{flange1}}(s) = T_{\text{world}}^{\text{part}}(s)\,G^{-1}
$$

$$
R_{\text{world}}^{\text{tcp2}}(s) = R_{\text{world}}^{\text{seam}}(s)\,R_x(\alpha_{\text{work}})\,R_y(\beta_{\text{travel}})\,R_x(\pi)\,R_z(\psi_{\text{torch}}), \qquad
\mathbf{p}_{\text{world}}^{\text{tcp2}}(s) = \begin{bmatrix} x_w \\ y_w \\ z_w \end{bmatrix}
$$

由第 2 节解析 IK 将 $(T_{\text{world}}^{\text{flange1}}, T_{\text{world}}^{\text{tcp2}})$ 直接映射为 $(\mathbf{q}_1(s), \mathbf{q}_2(s))$，从而在代数结构上把 6 维闭链相对定位方程精确嵌入流形，闭链几何残差恒趋于机器精度（$< 0.05\text{ mm}$ 与 $< 0.05^\circ$）。

### 3.2 360° 闭合马鞍缝的准周期 $SE(3)$ 拓扑闭合

对于 `Case-1` / `Case-2` 等 360° 闭合空间马鞍焊缝，受 `ROB_2` $J_6 \in [-165^\circ, +165^\circ]$ 光纤防缠绕约束与锐角管壁遮挡限制，两臂不能在同一周期内各自任意反拧。本系统提出**准周期 $SE(3)$ 连续闭合参数化**：
- 起止点在任务空间满足 $SE(3)$ 严格闭合 $T_{\text{world}}^{\text{part}}(1) = T_{\text{world}}^{\text{part}}(0),\; T_{\text{world}}^{\text{tcp2}}(1) = T_{\text{world}}^{\text{tcp2}}(0)$；
- 在关节空间允许 `ROB_1` 借助 $J_4, J_6 \in [-400^\circ, +400^\circ]$ 与旋转气动夹具吸收整数圈净回转量，同时严格要求 `ROB_2` 零绕数闭合：
  $$
  \mathbf{q}(1) = \mathbf{q}(0) + 2\pi \mathbf{k}_q, \qquad k_{q,j} \in \mathbb{Z}\; (j\in\{4,6\}\text{ of ROB\_1}), \qquad \mathbf{q}_2(1) = \mathbf{q}_2(0)
  $$
- 在连续 B-spline 表示中，将需要跨越整圈绕数 $k_\phi, k_\psi \in \mathbb{Z}$ 的冗余通道 $\phi_{\text{yaw}}, \psi_{\text{torch}}$ 分解为「**周期 $C^2$ 三次 B-spline + 线性绕数项**」：
  $$
  \mathbf{r}(s) = B_{\text{per}}(s)\,\mathbf{C} + \mathbf{l}_{\text{wind}}\,s, \qquad
  \mathbf{l}_{\text{wind}} = [0,0,0,\, 2\pi k_\phi,\, 2\pi k_\psi,\, 0,0,0,0]^T
  $$
  其中 $\mathbf{C} \in \mathbb{R}^{K \times 9}$ 为控制点矩阵，周期基函数 $B_{\text{per}}(s)$ 将首尾 3 个控制点首尾相接，确保 $s=0$ 与 $s=1$ 处 $\mathbf{r}', \mathbf{r}''$ 以及 $\dot{\mathbf{q}}, \ddot{\mathbf{q}}$ 完全 $C^2$ 连续。

### 3.3 Stage I 全局分层图搜索 DP 与 Stage II 连续非线性精修

- **Stage I（全局分层 DAG Viterbi DP）**：在工作区锚点发现与闭合焊缝起焊点寻优后，针对候选双臂构型分支对 $(b_1, b_2)$ 沿焊缝 $N$ 个截面构造分层状态节点，最小化路径总代价：
  $$
  \mathcal{J}_{\text{DP}} = \sum_{k=0}^{N-1} C_{\text{node}}(\mathbf{r}_k, \mathbf{q}_k) + \sum_{k=0}^{N-2} C_{\text{edge}}(\mathbf{r}_k, \mathbf{q}_k;\, \mathbf{r}_{k+1}, \mathbf{q}_{k+1})
  $$
  节点代价 $C_{\text{node}}$ 综合软限位余量惩罚、激光倾斜角、工作区偏置、4 类 3D 多体碰撞净空势垒与 $\sigma_{\min}$ 奇异惩罚；边代价 $C_{\text{edge}}$ 惩罚加权关节平方增量 $\|\Delta\mathbf{q}\|_2^2$ 与归一化冗余增量 $\|\Delta\mathbf{r}\|_S^2$，并对超步长（$|\Delta q_j| > \Delta q_{\text{step}}$）或 $q_5$ 符号翻转赋无穷大禁止转移（闭合缝回边额外校验模 $2\pi$ 闭环可达性）。

- **Stage II（连续 12-DOF $C^2$ 非线性精修）**：锁定 Stage I 全局最优双臂构型分支 $(b_1, b_2)$ 与整数绕数 $\mathbf{k}_q$，在离散采样点 $\{s_m\}_{m=1}^{M_{\text{opt}}}$ 上构建 L-BFGS-B 连续优化问题（其中闭合环路采用循环准周期有限差分矩阵 $\mathbf{v} = D_1\mathbf{q} + \mathbf{w}_1,\; \mathbf{a} = D_2\mathbf{q} + \mathbf{w}_2,\; \mathbf{j} = D_3\mathbf{q} + \mathbf{w}_3$ 精确消去首尾绕数跳变）：
  $$
  \min_{\mathbf{C}} \; J(\mathbf{C}) = J_{\text{smooth}} + J_{\text{lim}} + J_{q_5} + J_{\sigma} + J_{\text{grav}} + J_{\text{reg}} + J_{\text{col}}
  $$
  各项构成如下：
  1. **运动学平滑项**：$J_{\text{smooth}} = \frac{1}{M_{\text{opt}}}\big(w_v \|\mathbf{v}\|_F^2 + w_a \|\mathbf{a}\|_F^2 + w_j \|\mathbf{j}\|_F^2\big)$；
  2. **软限位与腕部奇异势垒**：对进入距软限位 $12^\circ$ 余量、$|q_5| < 14^\circ$ 余量或 $\sigma_{\min}(J_i) < 0.09$ 的状态施加归一化二次铰链势垒 $\sum \max(0, \delta)^2 / \delta_{\text{margin}}^2$；
  3. **重力偏差角势垒**：基于 $\gamma = \arccos(\cos\gamma_x \cos\gamma_y)$ 惩罚超越软阈值的平焊倾角；
  4. **主动集 4 类 3D 碰撞净空势垒**：在碰撞检测子集（含上轮密集扫描识别的紧净空热点）上，对 $d_{\min} < 22\text{ mm}$ 施加二次势垒，并在 $d_{\min} < 6\text{ mm}$ 叠加高陡度内墙，以 $10\text{ mm}$ 作为 Stage II 碰撞升级重优化目标（严格无碰撞可行性门槛为 $d_{\min} > 0\text{ mm}$；例如紧净空 `95 mm` 加强筋算例 `Case-4` 实测可达 $5.17\text{ mm}$ 无碰撞净空）；
  5. **解析链式法则梯度**：通过 12×9 阻尼伪逆敏感度矩阵 $\frac{\partial\mathbf{q}}{\partial\mathbf{r}} = \begin{bmatrix} J_1^\dagger T_{1,\mathbf{r}} \\ J_2^\dagger T_{2,\mathbf{r}} \end{bmatrix}$ 将关节空间梯度精确回传至 B-spline 控制点：
     $$
     \nabla_{\mathbf{C}} J = B^T \left[ \left(\frac{\partial\mathbf{q}}{\partial\mathbf{r}}\right)^T \frac{\partial J}{\partial\mathbf{q}} + \frac{\partial J}{\partial\mathbf{r}_{\text{loc}}} \right]
     $$

---

## 第 4 节：12-DOF 耦合高速激光焊相平面 TOPP-RA 与瓶颈归因

### 4.1 统一同步路径参数化与耦合约束

在 ABB `SyncMoveOn` 单一同步时间轴 $t \mapsto s(t) \in [s_0, s_1]$ 上，引入相平面状态 $u(s) = \dot{s}^2(s) \ge 0$ 与分段常伪加速度 $c(s) = \ddot{s}(s) = \frac{1}{2}\frac{\mathrm{d}u}{\mathrm{d}s}$。由链式求导得 12 轴关节角速度与角加速度表达式：

$$
\dot{\mathbf{q}}(s) = \mathbf{q}'(s)\sqrt{u(s)}, \qquad
\ddot{\mathbf{q}}(s) = \mathbf{q}'(s)\,\ddot{s} + \mathbf{q}''(s)\,u(s)
$$

系统同时受以下硬约束制约（焊接段包含相对激光焊速上限 $v_{\text{weld}}$，辅助段仅受前两类 12-DOF 约束）：

$$
\begin{cases}
|q'_k(s)|\sqrt{u} \le \dot{q}_{k,\max}, & k = 1, \dots, 12 \\
\|\mathbf{p}'_{\text{seam}}(s)\|_2 \sqrt{u} \le v_{\text{weld}}, & \text{仅 } \texttt{weld} \text{ 段} \\
|q'_k(s)\,\ddot{s} + q''_k(s)\,u| \le \ddot{q}_{k,\max}, & k = 1, \dots, 12 \\
u(s_0) = u(s_1) = 0
\end{cases}
$$

### 4.2 成对可行域削顶与 Fourier-Motzkin 精确可控集投影

1. **点态精确可行上限 $u_{\text{feas}}(s_i)$**：
   除 12 轴速度上限 $u_{\text{vel}}$、激光工艺上限 $u_{\text{proc}}$ 与 $|q'_k| \le \epsilon$ 轴的纯曲率上限 $\ddot{q}_{k,\max}/|q''_k|$ 外，为防止高曲率尖峰处出现 $\max_j a_{\min,j}(u) > \min_k a_{\max,k}(u)$ 的空集陷阱，联立任意两活跃轴 $(j, k)$ 消去 $\ddot{s}$：
   $$
   \alpha_k = -\frac{q''_k}{q'_k}, \quad \beta_k = \frac{\ddot{q}_{k,\max}}{|q'_k|}, \qquad
   (\alpha_j - \alpha_k)\,u \le \beta_j + \beta_k \implies u_{\text{feas}}(s_i) = \min_{(\alpha_j>\alpha_k)} \frac{\beta_j + \beta_k}{\alpha_j - \alpha_k}
   $$
2. **区间 36 维线性不等式与后向 Fourier-Motzkin 投影**：
   在每个离散微段 $[s_i, s_{i+1}]$（步长 $\Delta s_i$）取线性变化的 $u(s)$，即 $c_i = \frac{u_{i+1}-u_i}{2\Delta s_i}$、中点 $u_{i+1/2} = \frac{u_i+u_{i+1}}{2}$，于左端 $s_i$、中点 $s_{i+1/2}$ 与右端 $s_{i+1}$ 联立共 $3 \times 12 = 36$ 条归一化约束 $|p_n u_i + q_n u_{i+1}| \le 1$。在后向递推中（已知 $u_{i+1} \in [0, u_{\text{ctrl},i+1}]$），将所有活跃不等式改写为下/上界线性函数 $\alpha_{\text{lo}} u_i + \beta_{\text{lo}} \le u_{i+1} \le \alpha_{\text{hi}} u_i + \beta_{\text{hi}}$，通过 **Fourier-Motzkin 消元**求得非空可控上界：
   $$
   u_{\text{ctrl},i} = \min\left( u_{\text{feas},i},\; \min_{\alpha_{\text{lo},l} > \alpha_{\text{hi},h}} \frac{\beta_{\text{hi},h} - \beta_{\text{lo},l}}{\alpha_{\text{lo},l} - \alpha_{\text{hi},h}} \right)
   $$
3. **前向贪心积分与总节拍**：
   从 $u_0 = 0$ 出发，每步取满足 36 条区间不等式且不超过 $u_{\text{ctrl},i+1}$ 的最大 $u_{i+1}$，分段线性 $u(s)$ 下的精确积分时间与总节拍为：
   $$
   \Delta t_i = \frac{2\,\Delta s_i}{\sqrt{u_i} + \sqrt{u_{i+1}}}, \qquad T_{\text{total}} = \sum_{i} \Delta t_i
   $$

### 4.3 逐时刻活跃瓶颈归因判据

在每个评估节点定义 25 维（非焊接段为 24 维）归一化约束利用率向量：

$$
\eta_{\text{laser}} = \frac{\|\mathbf{p}'_{\text{seam}}\|_2 \sqrt{u}}{v_{\text{weld}}}, \qquad
\eta_{\text{vel},k} = \frac{|\dot{q}_k|}{\dot{q}_{k,\max}}, \qquad
\eta_{\text{acc},k} = \frac{|\ddot{q}_k|}{\ddot{q}_{k,\max}} \quad (k=1,\dots,12)
$$

取利用率最大值 $\arg\max\{\eta_{\text{laser}}, \eta_{\text{vel},1..12}, \eta_{\text{acc},1..12}\}$ 归因当前活跃瓶颈为 `Laser_ConstSpeed`、`ROB1_J1..J6_Vel/Acc` 或 `ROB2_J1..J6_Vel/Acc`，并统计达到 $0.95\, v_{\text{weld}}$ 以上的焊缝弧长百分比作为**恒速保持率**。

---

## 第 5 节：OmniCore MultiMove 主动 `\T` 时序编译与防 `50024` 转弯区上界

### 5.1 协调移动工件系与同步指令映射

采用 ABB MultiMove Coordinated 主从移动工件坐标系 `wobj_part_rob1`（`ufprog := FALSE`, `ufmec := "ROB_1"`），在每一个同步区间 $[s_k, s_{k+1}]$：
- `T_ROB1` 以基座 `wobj0` 为参考执行 `tGripper` 目标位姿 $T_{\text{base1}}^{\text{tcp1}}(k+1) = (T_{\text{world}}^{\text{base1}})^{-1} T_{\text{world}}^{\text{flange1}}(k+1) T_{\text{flange1}}^{\text{tcp1}}$；
- `T_ROB2` 以 `wobj_part_rob1`（即 `ROB_1` 法兰系 `tool0`）为参考执行相对目标位姿：
  $$
  T_{\text{flange1}}^{\text{tcp2}}(k+1) = \big(T_{\text{world}}^{\text{flange1}}(k+1)\big)^{-1} T_{\text{world}}^{\text{tcp2}}(k+1)
  $$
在 `SyncMoveOn` / `SyncMoveOff` 块内，双任务通过单调递增 `\ID:=sync_id` 锁步，并直接由 TOPP-RA 时间序列注入精确分段时长：

$$
\texttt{MoveL } p_k\texttt{\textbackslash ID:=}id_k,\; v_{\text{seg}}\texttt{\textbackslash T:=}\Delta t_k,\; z_{\text{seg}},\; \texttt{tool\textbackslash WObj:=wobj}
$$

配合程序头统一施加与 `configs/cell_default.yaml` 一致的 `AccSet 60, 60;`，确保虚拟控制器与 TOPP-RA 动力学边界一致。

### 5.2 前瞻最小时间合并与防 `50024` `zonedata` 半径上界推导

为满足 OmniCore 运动规划前瞻队列要求，编译器先对焊接段进行曲率自适应细分（保证弦高误差 $e_{\text{chord}} < 0.05\text{ mm}$ 且空间步长位于 $4\text{–}8\text{ mm}$），随后执行**带几何/关节偏差守卫的前瞻合并**，确保所有输出段满足最小执行时间下限 $\Delta t_k \ge \Delta t_{\min} = 0.02\text{ s}$（合并守卫上限：焊接段弦高 $\le 0.05\text{ mm}$ 且关节偏差 $\le 1.0^\circ$；非焊接段弦高 $\le 5.0\text{ mm}$ 且关节偏差 $\le 4.0^\circ$）。

为消除高速短段间的转弯区重叠导致的 **`50024 Corner path failure`** 控制器报警，相邻段转弯区半径必须严格小于最短相邻步长的一半并保留前瞻裕度。系统按段内最短有效步长 $\Delta s_{\min}$ 施加上界约束：

$$
r_{\text{zone}} = \frac{1}{1000}\left\lfloor 1000 \cdot \min\Big(r_{\text{cfg}},\; 0.5,\; 0.35\,\Delta s_{\min}\Big) \right\rfloor \quad (\text{mm})
$$

其中 $r_{\text{cfg}} = 0.4\text{ mm}$；若 $r_{\text{zone}} < 0.05\text{ mm}$ 或段内节点少于 3 个，则自动退化为精确停点 `fine`；每段最后一个同步路点亦强制采用 `fine`，保证 `SyncMoveOff` 前后姿态精确收敛。
