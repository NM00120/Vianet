import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List


# ==================== 预处理函数 ====================

def sg_filter(data: np.ndarray, window_length: int = 11, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay平滑滤波"""
    return savgol_filter(data, window_length=window_length, polyorder=polyorder, axis=1)


def msc(data: np.ndarray) -> np.ndarray:
    """多元散射校正 (Multiplicative Scatter Correction)"""
    # 计算平均光谱
    mean_spectrum = np.mean(data, axis=0)

    # 对每个样本进行校正
    corrected_data = np.zeros_like(data)
    for i in range(data.shape[0]):
        # 线性回归
        fit = np.polyfit(mean_spectrum, data[i, :], 1, full=True)
        corrected_data[i, :] = (data[i, :] - fit[0][1]) / fit[0][0]

    return corrected_data


def snv(data: np.ndarray) -> np.ndarray:
    """标准正态变量变换 (Standard Normal Variate)"""
    return (data - np.mean(data, axis=1, keepdims=True)) / np.std(data, axis=1, keepdims=True)


def first_derivative(data: np.ndarray) -> np.ndarray:
    """一阶导数"""
    return np.diff(data, axis=1)


def z_score(data: np.ndarray) -> np.ndarray:
    """Z-score标准化"""
    scaler = StandardScaler()
    return scaler.fit_transform(data.T).T


def msc_zscore(data: np.ndarray) -> np.ndarray:
    """MSC + Z-score标准化"""
    return z_score(msc(data))


def msc_nor(data: np.ndarray) -> np.ndarray:
    """MSC + 归一化到[0,1]"""
    corrected = msc(data)
    min_val = np.min(corrected, axis=1, keepdims=True)
    max_val = np.max(corrected, axis=1, keepdims=True)
    return (corrected - min_val) / (max_val - min_val)


def sg_first_derivative(data: np.ndarray) -> np.ndarray:
    """SG平滑 + 一阶导数"""
    sg_smooth = sg_filter(data)
    return first_derivative(sg_smooth)


def snv_first_derivative(data: np.ndarray) -> np.ndarray:
    """SNV + 一阶导数"""
    snv_data = snv(data)
    return first_derivative(snv_data)


# ==================== 数据加载与保存 ====================

def load_spectral_data(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    加载光谱数据
    返回: (光谱数据, 标签数据, 波段数据, 样本标号列表)
    """
    df = pd.read_csv(file_path, index_col=0)  # 首列作为索引

    # 获取样本标号
    sample_ids = df.index.tolist()

    # 分离标签和光谱数据
    labels = df.iloc[:, -1].values  # 最后一列是标签
    spectral_data = df.iloc[:, :-1].values.astype(np.float32)  # 除最后一列外都是光谱数据

    # 获取波段信息
    wavelengths = df.columns[:-1].astype(float).values

    return spectral_data, labels, wavelengths, sample_ids


def save_preprocessed_data(
        data: np.ndarray,
        labels: np.ndarray,
        wavelengths: np.ndarray,
        sample_ids: List[str],
        save_path: str,
        method_name: str
):
    """保存预处理后的数据"""
    # 创建输出目录
    os.makedirs(save_path, exist_ok=True)

    # 构建DataFrame
    df_spectral = pd.DataFrame(data, columns=wavelengths, index=sample_ids)
    df_labels = pd.DataFrame(labels, columns=['Label'], index=sample_ids)

    # 合并光谱和标签
    df_combined = pd.concat([df_spectral, df_labels], axis=1)

    # 保存文件
    file_name = f"preprocessed_{method_name}.csv"
    file_path = os.path.join(save_path, file_name)
    df_combined.to_csv(file_path)
    print(f"✓ 已保存: {file_path}")


# ==================== 批处理函数 ====================

def batch_preprocess(
        train_path: str,
        val_path: str,
        test_path: str,
        output_dir: str,
        methods: Dict[str, callable]
):
    """
    批量预处理所有数据集
    """
    # 加载数据
    print("正在加载数据集...")
    train_data, train_labels, wavelengths, train_ids = load_spectral_data(train_path)
    val_data, val_labels, _, val_ids = load_spectral_data(val_path)
    test_data, test_labels, _, test_ids = load_spectral_data(test_path)

    print(f"训练集: {train_data.shape[0]} 样本, {train_data.shape[1]} 波段")
    print(f"验证集: {val_data.shape[0]} 样本, {val_data.shape[1]} 波段")
    print(f"测试集: {test_data.shape[0]} 样本, {test_data.shape[1]} 波段")

    # 对每个预处理方法
    for method_name, method_func in methods.items():
        print(f"\n{'=' * 50}")
        print(f"正在处理: {method_name}")
        print(f"{'=' * 50}")

        # 处理训练集
        print(f"训练集...")
        train_processed = method_func(train_data)
        save_preprocessed_data(
            train_processed, train_labels,
            wavelengths[:train_processed.shape[1]], train_ids,
            os.path.join(output_dir, 'train'), method_name
        )

        # 处理验证集
        print(f"验证集...")
        val_processed = method_func(val_data)
        save_preprocessed_data(
            val_processed, val_labels,
            wavelengths[:val_processed.shape[1]], val_ids,
            os.path.join(output_dir, 'val'), method_name
        )

        # 处理测试集
        print(f"测试集...")
        test_processed = method_func(test_data)
        save_preprocessed_data(
            test_processed, test_labels,
            wavelengths[:test_processed.shape[1]], test_ids,
            os.path.join(output_dir, 'test'), method_name
        )

        # 绘制平均光谱曲线
        print(f"生成可视化...")
        plot_average_spectra(
            train_processed, train_labels,
            wavelengths[:train_processed.shape[1]],
            method_name,
            os.path.join(output_dir, 'plots')
        )


# ==================== 可视化函数 ====================

def plot_average_spectra(
        data: np.ndarray,
        labels: np.ndarray,
        wavelengths: np.ndarray,
        method_name: str,
        plot_dir: str
):
    """绘制平均光谱曲线"""
    os.makedirs(plot_dir, exist_ok=True)

    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 16,
        'axes.linewidth': 1.5,
        'xtick.major.width': 1.5,
        'ytick.major.width': 1.5
    })

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    # 获取唯一类别
    unique_labels = np.unique(labels)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for i, label in enumerate(unique_labels):
        class_data = data[labels == label]
        mean_spectrum = np.mean(class_data, axis=0)
        std_spectrum = np.std(class_data, axis=0)

        # 绘制均值曲线
        ax.plot(wavelengths, mean_spectrum,
                color=colors[i % len(colors)],
                linewidth=2.5,
                label=f'Class {label} (n={len(class_data)})',
                marker='o', markersize=4)

        # 绘制标准差阴影
        ax.fill_between(wavelengths,
                        mean_spectrum - std_spectrum,
                        mean_spectrum + std_spectrum,
                        color=colors[i % len(colors)],
                        alpha=0.15)

    ax.set_xlabel('Wavelength (nm)', fontsize=18, weight='bold')
    ax.set_ylabel('Absorbance', fontsize=18, weight='bold')
    ax.set_title(f'Average Spectra: {method_name}', fontsize=20, weight='bold', pad=20)

    ax.legend(loc='best', fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 优化布局
    plt.tight_layout()

    # 保存图像
    plot_path = os.path.join(plot_dir, f'average_spectra_{method_name}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ 可视化已保存: {plot_path}")


# ==================== 主执行函数 ====================

def main():
    # ============= 用户配置区域 =============
    # 输入文件路径
    TRAIN_PATH = "path/to/your/train.csv"
    VAL_PATH = "path/to/your/val.csv"
    TEST_PATH = "path/to/your/test.csv"

    # 输出目录
    OUTPUT_DIR = "preprocessed_results"

    # SG滤波参数（可根据数据调整）
    SG_PARAMS = {
        'window_length': 11,  # 必须是奇数，建议：波段数/10~1/5
        'polyorder': 2
    }
    # =======================================

    # 定义预处理方法
    preprocessing_methods = {
        'SG': lambda x: sg_filter(x, **SG_PARAMS),
        'MSC': msc,
        'SNV': snv,
        'SG+FD': sg_first_derivative,
        'Z-score': z_score,
        'SNV+FD': snv_first_derivative,
        'FD': first_derivative,
        'MSC+Zscore': msc_zscore,
        'MSC+NOR': msc_nor
    }

    # 执行批量预处理
    batch_preprocess(
        train_path=TRAIN_PATH,
        val_path=VAL_PATH,
        test_path=TEST_PATH,
        output_dir=OUTPUT_DIR,
        methods=preprocessing_methods
    )

    print(f"\n{'=' * 50}")
    print("预处理完成！所有文件已保存至:", OUTPUT_DIR)
    print(f"{'=' * 50}")


# 直接运行
if __name__ == "__main__":
    main()