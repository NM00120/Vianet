# -*- coding: utf-8 -*-
"""
整合版：完整 CARS + PCA + RF + SPA 特征选择框架
输出：每种方法分别保存 train/val/test 子集（样本编号为索引，列为波长，最后一列 Label）
可视化：英文图例，Times New Roman字体
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings("ignore")

# 固定随机种子
RANDOM_SEED = 123
np.random.seed(RANDOM_SEED)

# 设置Times New Roman字体
plt.rcParams["font.family"] = ["Times New Roman"]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 16  # 基准字体大小


# -------------------------
# 工具函数：加载数据（更鲁棒）
# -------------------------
def parse_wavelengths(columns):
    """
    尝试将列名解析为浮点型波长（nm），若不能解析则保留原始字符串。
    返回 (wavelengths_numeric_array_or_None, col_names_list)
    """
    wl_list = []
    numeric_ok = True
    for c in columns:
        try:
            # 去掉常见非数字字符 (兼容类似 '6e10~~11##255,127,80' 的脏列名)
            s = str(c).strip()
            # 尝试直接转 float
            v = float(s)
            wl_list.append(v)
        except:
            numeric_ok = False
            break

    if numeric_ok:
        return np.array(wl_list, dtype=float), [str(float(x)) for x in wl_list]
    else:
        # 解析失败：返回 None 和原始列名列表
        return None, [str(c) for c in columns]


def load_csv_dataset(path, index_col=0):
    """
    加载 csv。假设第一列为样本编号（index），最后一列为 Label，其余为波段列。
    返回：X (np.ndarray), y (np.ndarray), wavelengths (np.ndarray or None), col_names (list), sample_ids (list)
    """
    df = pd.read_csv(path, header=0)
    # 如果第一列不是样本编号，但用户文件第一列是编号且名为 something, 我们把第一列作为 index
    sample_ids = df.iloc[:, 0].astype(str).values  # 先保存第一列为样本编号
    # 特征列为第2列到倒数第2列（如果文件确实是：索引, 波段..., Label）
    features = df.iloc[:, 1:-1].copy()
    label = df.iloc[:, -1].values
    col_names = features.columns.tolist()
    # 尝试解析波长
    wavelengths, wl_colnames = parse_wavelengths(col_names)
    # 强制数值化特征（对脏数据尝试转换，无法转换的会被强制为 NaN）
    X = features.apply(pd.to_numeric, errors='coerce').values.astype(float)
    # 如果存在 NaN，填充为列均值（避免故障）
    if np.isnan(X).any():
        col_mean = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_mean, inds[1])
        print(f"Warning: {path} contains non-numeric values, filled NaN with column means.")
    return X, label, wavelengths, wl_colnames, sample_ids


# -------------------------
# SPA：序贯前向选择（基于 RMSECV）
# -------------------------
def rmsecv_pls(X, y, selected_idx, n_splits=5, max_components=5):
    """
    给定 X[:, selected_idx]，使用 PLSRegression 做 n_splits 折交叉，返回 RMSECV（均方根误差）
    """
    X_sub = X[:, selected_idx]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    rmses = []
    for train_idx, test_idx in kf.split(X_sub):
        Xtr, Xte = X_sub[train_idx], X_sub[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        n_comp = min(max_components, max(1, Xtr.shape[1] - 1))
        pls = PLSRegression(n_components=n_comp)
        pls.fit(Xtr, ytr)
        ypred = pls.predict(Xte).ravel()
        rmses.append(np.sqrt(mean_squared_error(yte, ypred)))
    return np.mean(rmses)


def spa_select(X, y, max_iter=None, cv=5):
    """
    简洁且稳定的 SPA：从一个最能代表的变量开始，序贯加入使 RMSECV 降低最多的波段，直到再加入不能显著降低为止或到达 max_iter
    返回选中波段索引的 numpy array（自动数量）
    """
    n_vars = X.shape[1]
    if max_iter is None:
        max_iter = n_vars

    # 初始：选择与 y 相关性绝对值最大的变量
    corrs = np.array([abs(np.corrcoef(X[:, j], y)[0, 1]) if np.std(X[:, j]) > 0 else 0 for j in range(n_vars)])
    start = int(np.nanargmax(corrs))
    selected = [start]
    best_rmse = rmsecv_pls(X, y, selected, n_splits=cv)
    improved = True

    while improved and len(selected) < max_iter:
        improved = False
        candidates = [j for j in range(n_vars) if j not in selected]
        best_candidate = None
        best_candidate_rmse = best_rmse
        for c in candidates:
            tmp = selected + [c]
            rmse = rmsecv_pls(X, y, tmp, n_splits=cv)
            if rmse + 1e-6 < best_candidate_rmse:
                best_candidate_rmse = rmse
                best_candidate = c
        if best_candidate is not None:
            selected.append(best_candidate)
            best_rmse = best_candidate_rmse
            improved = True

    return np.array(selected, dtype=int)


# -------------------------
# RF：基于重要性阈值选择（重要性 > 平均重要性）
# -------------------------
def rf_select(X, y, random_state=RANDOM_SEED):
    rf = RandomForestClassifier(n_estimators=500, random_state=random_state, n_jobs=-1)
    rf.fit(X, y)
    imp = rf.feature_importances_
    thresh = np.mean(imp)
    selected_idx = np.where(imp > thresh)[0]
    # 如果没有选到（极端情况），则选 top-k (k= max(2, n/10))
    if len(selected_idx) == 0:
        k = max(2, X.shape[1] // 10)
        selected_idx = np.argsort(imp)[-k:]
    return np.sort(selected_idx)


# -------------------------
# PCA：保留累计贡献率 >= 99%，再从主成分载荷中选取贡献大的波段
# -------------------------
def pca_select(X, wavelengths, var_threshold=0.99):
    pca = PCA(n_components=var_threshold, svd_solver='full', random_state=RANDOM_SEED)
    X_p = pca.fit_transform(X)
    components = pca.components_  # shape (n_comp, n_features)
    # 对每个主成分选取绝对值最大载荷的波段，最后合并去重
    idxs = []
    for comp in components:
        idxs.append(int(np.nanargmax(np.abs(comp))))
    idxs = np.unique(idxs)
    return np.sort(idxs)


# -------------------------
# 完整 CARS（参考你提供的 CARS_Cloud，保留迭代历史以便绘图）
# -------------------------
def cars_full(X, y, N=30, f=20, cv=5):
    """
    完整 CARS 实现的 Python 版本（近似你之前的实现）：
    - X: (n_samples, n_features)
    - y: labels (n_samples,)
    返回： best_indices (np.array), iteration_history (list of dict)
    iteration_history item: {'iter':i, 'selected':array, 'rmsecv':val}
    """
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    m, n = Xs.shape
    # 参数计算（与之前代码一致）
    u = np.power(n / 2.0, 1.0 / (N - 1.0))
    k = (1.0 / (N - 1.0)) * np.log(n / 2.0)

    beta_history = np.zeros(n)
    all_wave = np.arange(n)

    WaveData = []
    AccuracyHistory = []
    BetaHistory = []

    for i in range(1, N + 1):
        rng = np.random.RandomState(seed=RANDOM_SEED + i)
        ri = u * np.exp(-k * i)
        wave_num = max(1, int(np.round(ri * n)))
        # 计算权重采样分布
        if i == 1 or beta_history.sum() == 0:
            weights = np.ones(n)
            probs = None
        else:
            weights = beta_history.copy()
            # 非负并归一化
            weights = np.maximum(weights, 1e-12)
            probs = weights / weights.sum()

        # 采样子集
        if probs is None:
            selected = rng.choice(all_wave, size=wave_num, replace=False)
        else:
            # 若有效概率过少则退化为等概率采样
            if np.any(np.isnan(probs)) or probs.sum() <= 0:
                selected = rng.choice(all_wave, size=wave_num, replace=False)
            else:
                selected = rng.choice(all_wave, size=wave_num, replace=False, p=probs)

        selected = np.sort(selected)
        WaveData.append(selected)

        # 评估：使用 RMSECV（PLS 回归）
        try:
            # 动态主成分数：f 与 当前变量数的最小值
            n_comp_try = min(f, max(1, len(selected) - 1))
            # 计算 rmse cv（使用前面实现的 rmsecv_pls）
            rmse = rmsecv_pls(Xs, y, selected_idx=selected.tolist(), n_splits=cv, max_components=n_comp_try)
            AccuracyHistory.append(rmse)  # 记录的是 RMSE，越小越好
        except Exception as e:
            AccuracyHistory.append(np.inf)

        # 更新 beta（回归系数累加）
        try:
            pls = PLSRegression(n_components=min(max(1, n_comp_try), len(selected)))
            pls.fit(Xs[:, selected], y)
            beta = np.abs(pls.coef_).ravel()
            beta_full = np.zeros(n)
            beta_full[selected] = beta
            beta_history += beta_full
            BetaHistory.append(beta_full.copy())
        except Exception as e:
            BetaHistory.append(np.zeros(n))

    # 选择 RMSE 最小的一次作为最优
    AccuracyHistory = np.array(AccuracyHistory)
    best_iter = int(np.nanargmin(AccuracyHistory))
    best_selected = WaveData[best_iter]

    # 组织迭代历史（方便画图）
    iteration_history = []
    for i, sel in enumerate(WaveData):
        iteration_history.append({
            'iter': i + 1,
            'selected': sel,
            'rmsecv': float(AccuracyHistory[i]) if i < len(AccuracyHistory) else np.nan,
            'n_vars': len(sel)
        })

    return np.sort(best_selected), iteration_history, best_iter


# -------------------------
# 保存子数据集（包含样本编号作为索引）
# -------------------------
def save_selected_subsets(X, y, sample_ids, selected_idx, wl_colnames, out_path):
    """
    X: 原始数值矩阵 (n_samples, n_features)
    selected_idx: list/array of indices to keep
    wl_colnames: list of strings (original column names or parsed wavelength strings)
    out_path: full file path to save
    保存格式：索引为 sample_ids，列为 wl_colnames[selected_idx]，最后一列 "Label"
    """
    cols = [wl_colnames[i] for i in selected_idx] + ["Label"]
    df = pd.DataFrame(X[:, selected_idx], columns=cols[:-1], index=sample_ids)
    df["Label"] = y
    df.to_csv(out_path, index=True, encoding='utf-8-sig')
    print(f"Saved: {out_path} (Samples={X.shape[0]}, Features={len(selected_idx)})")


# -------------------------
# 绘图函数（英文图例）
# -------------------------
def plot_selected_on_mean_spectrum(X_train, wl_or_names, selected_idx, method_name, out_png):
    mean_spec = X_train.mean(axis=0)

    plt.figure(figsize=(8, 4))

    # x-axis handling
    try:
        wl_arr = np.array(wl_or_names, dtype=float)
        x = wl_arr
        xlabel = 'Wavelength (nm)'
        is_wavelength = True
    except:
        x = np.arange(len(mean_spec))
        xlabel = 'Band Index'
        is_wavelength = False

    # mean spectrum
    plt.plot(
        x,
        mean_spec,
        color='#0b3c5d',
        linewidth=1.6,
        label='Average spectrum'
    )

    # selected bands
    plt.scatter(
        x[selected_idx],
        mean_spec[selected_idx],
        s=36,
        facecolor='red',
        edgecolor='black',
        linewidth=0.6,
        zorder=3,
        label=f'{method_name} selected bands'
    )

    # ---------- 核心：把标注放到曲线外 ----------
    y_min, y_max = mean_spec.min(), mean_spec.max()
    y_offset = 0.04 * (y_max - y_min)   # 4% 的纵向偏移，期刊安全

    for idx in selected_idx:
        if is_wavelength:
            label_txt = f"{x[idx]:.3f}"
        else:
            label_txt = str(idx)

        plt.text(
            x[idx],
            mean_spec[idx] + y_offset,   # 向“外侧”抬高
            label_txt,
            color='red',
            fontsize=13,
            ha='center',
            va='bottom',
            clip_on=True
        )
    # --------------------------------------------

    plt.xlabel(xlabel)
    plt.ylabel('Reflectance (or Normalized Value)')

    plt.legend(
        frameon=True,
        framealpha=1,
        edgecolor='black',
        fontsize=16,
        loc='lower right'
    )

    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_cars_iterations(iter_history, best_iter_idx, out_png):
    iters = [it['iter'] for it in iter_history]
    nvars = [it['n_vars'] for it in iter_history]
    rmses = [it['rmsecv'] for it in iter_history]
    plt.figure(figsize=(10, 6))
    plt.subplot(211)
    plt.plot(iters, nvars, '-o')
    plt.scatter([iters[best_iter_idx]], [nvars[best_iter_idx]], c='red', s=70, label='Optimal Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Number of Variables')
    #plt.title('CARS Iteration: Variable Count')
    plt.grid(True)
    plt.legend()

    plt.subplot(212)
    plt.plot(iters, rmses, '-o')
    plt.scatter([iters[best_iter_idx]], [rmses[best_iter_idx]], c='red', s=70)
    plt.xlabel('Iteration')
    plt.ylabel('RMSECV')
    #plt.title('CARS Iteration: RMSECV (Lower is Better)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# -------------------------
# 主流程
# -------------------------
def main():
    # ---- 修改为SG路径 ----
    train_path = r"F:\chill\1 21HL\3process\0 Dataset\分2级\2手动组合\SG\21hl11_train.csv"
    val_path = r"F:\chill\1 21HL\3process\0 Dataset\分2级\2手动组合\SG\21hl11_val.csv"
    test_path = r"F:\chill\1 21HL\3process\0 Dataset\分2级\2手动组合\SG\21hl11_test.csv"

    # ---- 输出路径与PLS代码保持一致 ----
    out_dir = (r"F:\chill\1 21HL\论文中的图\tezhengxuanze\3")
    os.makedirs(out_dir, exist_ok=True)

    # ---- 加载数据 ----
    X_train, y_train, wavelengths, wl_colnames, sample_ids_train = load_csv_dataset(train_path)
    X_val, y_val, _, _, sample_ids_val = load_csv_dataset(val_path)
    X_test, y_test, _, _, sample_ids_test = load_csv_dataset(test_path)

    # 标签编码为整数
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)

    print("Data loaded:")
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    if wavelengths is None:
        print("Note: Could not parse numeric wavelengths, using band indices for plotting.")
    else:
        print(f"Wavelength range: {wavelengths.min():.1f} - {wavelengths.max():.1f} nm")

    # 标准化（只用训练集的 scaler）
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # -------------------------
    # 1) PCA Selection
    # -------------------------
    print("\nRunning PCA feature selection (cumulative contribution >= 99%)...")
    pca = PCA(n_components=0.99, svd_solver='full')
    pca.fit(X_train_s)
    # Select bands with highest loadings from principal components
    pca_components = pca.components_
    pca_idx = np.unique(np.argmax(np.abs(pca_components), axis=1))
    pca_idx = np.sort(pca_idx)
    print(f"PCA selected {len(pca_idx)} features")

    # Save PCA subsets
    save_selected_subsets(X_train, y_train_enc, sample_ids_train, pca_idx, wl_colnames,
                          os.path.join(out_dir, "PCA_train.csv"))
    save_selected_subsets(X_val, y_val_enc, sample_ids_val, pca_idx, wl_colnames, os.path.join(out_dir, "PCA_val.csv"))
    save_selected_subsets(X_test, y_test_enc, sample_ids_test, pca_idx, wl_colnames,
                          os.path.join(out_dir, "PCA_test.csv"))

    plot_selected_on_mean_spectrum(X_train, (wavelengths if wavelengths is not None else wl_colnames),
                                   pca_idx, "PCA", os.path.join(out_dir, "PCA_selected.pdf"))

    # -------------------------
    # 2) RF Selection
    # -------------------------
    print("\nRunning RF feature selection (importance > mean importance)...")
    rf_idx = rf_select(X_train_s, y_train_enc)
    rf_idx = np.sort(rf_idx)
    print(f"RF selected {len(rf_idx)} features")

    save_selected_subsets(X_train, y_train_enc, sample_ids_train, rf_idx, wl_colnames,
                          os.path.join(out_dir, "RF_train.csv"))
    save_selected_subsets(X_val, y_val_enc, sample_ids_val, rf_idx, wl_colnames, os.path.join(out_dir, "RF_val.csv"))
    save_selected_subsets(X_test, y_test_enc, sample_ids_test, rf_idx, wl_colnames,
                          os.path.join(out_dir, "RF_test.csv"))

    plot_selected_on_mean_spectrum(X_train, (wavelengths if wavelengths is not None else wl_colnames),
                                   rf_idx, "RF", os.path.join(out_dir, "RF_selected.pdf"))

    # -------------------------
    # 3) SPA Selection
    # -------------------------
    print("\nRunning SPA feature selection (sequential forward selection based on RMSECV)...")
    spa_idx = spa_select(X_train_s, y_train_enc, max_iter=50, cv=5)
    spa_idx = np.sort(spa_idx)
    print(f"SPA selected {len(spa_idx)} features")

    save_selected_subsets(X_train, y_train_enc, sample_ids_train, spa_idx, wl_colnames,
                          os.path.join(out_dir, "SPA_train.csv"))
    save_selected_subsets(X_val, y_val_enc, sample_ids_val, spa_idx, wl_colnames, os.path.join(out_dir, "SPA_val.csv"))
    save_selected_subsets(X_test, y_test_enc, sample_ids_test, spa_idx, wl_colnames,
                          os.path.join(out_dir, "SPA_test.csv"))

    plot_selected_on_mean_spectrum(X_train, (wavelengths if wavelengths is not None else wl_colnames),
                                   spa_idx, "SPA", os.path.join(out_dir, "SPA_selected.pdf"))

    # -------------------------
    # 4) CARS (Full Version)
    # -------------------------
    print("\nRunning CARS (full implementation)...")
    cars_idx, cars_history, best_iter = cars_full(X_train, y_train_enc, N=25, f=15, cv=5)
    cars_idx = np.sort(cars_idx)
    print(f"CARS selected {len(cars_idx)} features, optimal iteration: {best_iter + 1}")

    save_selected_subsets(X_train, y_train_enc, sample_ids_train, cars_idx, wl_colnames,
                          os.path.join(out_dir, "CARS_train.csv"))
    save_selected_subsets(X_val, y_val_enc, sample_ids_val, cars_idx, wl_colnames,
                          os.path.join(out_dir, "CARS_val.csv"))
    save_selected_subsets(X_test, y_test_enc, sample_ids_test, cars_idx, wl_colnames,
                          os.path.join(out_dir, "CARS_test.csv"))

    plot_selected_on_mean_spectrum(X_train, (wavelengths if wavelengths is not None else wl_colnames),
                                   cars_idx, "CARS", os.path.join(out_dir, "CARS_selected.pdf"))

    # CARS special plot: iteration curves
    plot_cars_iterations(cars_history, best_iter, os.path.join(out_dir, "CARS_iterations.pdf"))

    print("\nAll processing completed. Results saved to:", out_dir)


if __name__ == "__main__":
    main()