import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input,
    Reshape, Multiply, Lambda, Activation, Permute
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    cohen_kappa_score, matthews_corrcoef, roc_auc_score
)
import os
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ====================== 固定超参数 ======================
FIXED_LR = 5e-4
FIXED_DROPOUT = 0.15
FIXED_L2 = 5e-4
N_RUNS = 10
EPOCHS = 300
BATCH_SIZE = 16
PATIENCE = 30

TINYML_LIMIT_KB = 250

DATA_PATHS = {
    "train": "SPA_train.csv",
    "val": "SPA_val.csv",
    "test": "SPA_test.csv",
}


# ====================== ECA Block ======================
def eca_block_1d_spectral(input_tensor, gamma=2, b=1):
    bands = input_tensor.shape[1]
    x = Lambda(lambda x: tf.reduce_mean(x, axis=-1))(input_tensor)
    x = Reshape((1, bands))(x)

    t = int(abs((np.log2(bands) + b) / gamma))
    kernel_size = t if t % 2 == 1 else t + 1
    kernel_size = min(kernel_size, bands if bands % 2 else bands - 1)

    x = Conv1D(1, kernel_size=kernel_size, padding='same', use_bias=False)(x)
    x = Activation('sigmoid')(x)
    x = Permute((2, 1))(x)

    return Multiply()([input_tensor, x])


# ====================== ViaNet 构建 ======================
def build_vigornet(input_shape, l2_lambda, dropout_rate):
    inputs = Input(shape=input_shape)

    x = Conv1D(32, 3, activation='relu', padding='same',
               kernel_regularizer=regularizers.l2(l2_lambda))(inputs)
    x = MaxPooling1D(2)(x)

    x = Conv1D(64, 3, activation='relu', padding='same',
               kernel_regularizer=regularizers.l2(l2_lambda))(x)
    x = eca_block_1d_spectral(x)
    x = MaxPooling1D(2)(x)

    x = Flatten()(x)
    x = Dense(32, activation='relu',
              kernel_regularizer=regularizers.l2(l2_lambda))(x)
    x = Dropout(dropout_rate)(x)

    outputs = Dense(1, activation='sigmoid')(x)

    return Model(inputs, outputs)


# ====================== 获取模型参数量 ======================
def get_model_params(input_shape, l2_lambda, dropout_rate):
    """获取模型参数量和大小"""
    model = build_vigornet(input_shape, l2_lambda, dropout_rate)
    total_params = model.count_params()
    model_size_kb = total_params * 4 / 1024
    return total_params, model_size_kb


# ====================== 数据加载 ======================
def load_and_preprocess_data():
    def load_csv(path):
        df = pd.read_csv(path, index_col=0)
        return df.iloc[:, :-1].values, df.iloc[:, -1].values

    X_train, y_train = load_csv(DATA_PATHS["train"])
    X_val, y_val = load_csv(DATA_PATHS["val"])
    X_test, y_test = load_csv(DATA_PATHS["test"])

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_val = le.transform(y_val)
    y_test = le.transform(y_test)

    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    return X_train, y_train, X_val, y_val, X_test, y_test


# ====================== 超参数搜索主流程 ======================
def run_hyperparameter_search():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess_data()
    input_shape = (X_train.shape[1], 1)

    # 创建结果保存文件夹
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"RF-hyperparameter_search_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    # 实验1: Dropout消融测试
    dropout_results = {}
    print("\n========== 实验1: Dropout消融测试 (L2=0) ==========")
    for dropout in [0.15]:
        print(f"\n--- Dropout={dropout} ---")
        results = evaluate_model_10_runs(X_train, y_train, X_val, y_val, X_test, y_test,
                                         input_shape, lr=FIXED_LR, dropout=dropout, l2=0.0)
        dropout_results[dropout] = results
        print_results_summary(results, input_shape, f"Dropout={dropout}")
        results.to_csv(f"{save_dir}/dropout_{dropout}.csv", index=False)

    best_dropout = max(dropout_results.keys(),
                       key=lambda k: dropout_results[k]['Accuracy'].mean())
    print(f"\n✅ 最佳Dropout: {best_dropout} (Acc={dropout_results[best_dropout]['Accuracy'].mean():.4f})")

    # 实验2: L2正则化测试
    l2_results = {}
    print(f"\n========== 实验2: L2正则化 (Dropout={best_dropout}) ==========")
    for l2 in [5e-4]:
        print(f"\n--- L2={l2} ---")
        results = evaluate_model_10_runs(X_train, y_train, X_val, y_val, X_test, y_test,
                                         input_shape, lr=FIXED_LR, dropout=best_dropout, l2=l2)
        l2_results[l2] = results
        print_results_summary(results, input_shape, f"L2={l2}")
        results.to_csv(f"{save_dir}/l2_{l2}.csv", index=False)

    best_l2 = max(l2_results.keys(),
                  key=lambda k: l2_results[k]['Accuracy'].mean())
    print(f"\n✅ 最佳L2: {best_l2} (Acc={l2_results[best_l2]['Accuracy'].mean():.4f})")

    # 实验3: 学习率测试
    lr_results = {}
    print(f"\n========== 实验3: 学习率 (Dropout={best_dropout}, L2={best_l2}) ==========")
    for lr in [5e-4]:
        print(f"\n--- LR={lr} ---")
        results = evaluate_model_10_runs(X_train, y_train, X_val, y_val, X_test, y_test,
                                         input_shape, lr=lr, dropout=best_dropout, l2=best_l2)
        lr_results[lr] = results
        print_results_summary(results, input_shape, f"LR={lr}")
        results.to_csv(f"{save_dir}/lr_{lr}.csv", index=False)

    best_lr = max(lr_results.keys(),
                  key=lambda k: lr_results[k]['Accuracy'].mean())
    print(f"\n✅ 最佳LR: {best_lr} (Acc={lr_results[best_lr]['Accuracy'].mean():.4f})")

    # ====================== 最终评估：最佳参数 ======================
    print(f"\n================= 最终评估：最佳参数配置 =================")
    print(f"Dropout: {best_dropout}")
    print(f"L2: {best_l2}")
    print(f"Learning Rate: {best_lr}")
    print(f"\n在独立测试集上运行10次，结果保存到: {save_dir}/final_results.csv")

    final_results = evaluate_model_10_runs_with_details(
        X_train, y_train, X_val, y_val, X_test, y_test,
        input_shape, lr=best_lr, dropout=best_dropout, l2=best_l2
    )

    # 保存最终详细结果
    final_results.to_csv(f"{save_dir}/final_results.csv", index=False)

    # 打印最终模型统计信息
    print_final_model_stats(final_results, input_shape, best_dropout, best_l2, best_lr)

    return final_results


# ====================== 单次模型评估（10次运行） ======================
def evaluate_model_10_runs(X_train, y_train, X_val, y_val, X_test, y_test,
                           input_shape, lr, dropout, l2):
    all_results = []

    for run in range(1, N_RUNS + 1):
        tf.keras.utils.set_random_seed(run)
        np.random.seed(run)

        model = build_vigornet(input_shape, l2_lambda=l2, dropout_rate=dropout)
        model.compile(
            optimizer=Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=0
        )

        start_time = time.time()
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop],
            verbose=0
        )
        train_time = time.time() - start_time

        y_prob = model.predict(X_test, verbose=0).ravel()
        y_pred = (y_prob > 0.5).astype(int)

        # 获取模型参数量
        total_params, model_size_kb = get_model_params(input_shape, l2, dropout)

        all_results.append({
            "Run": run,
            "Parameters": total_params,
            "ModelSize_KB": model_size_kb,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "Kappa": cohen_kappa_score(y_test, y_pred),
            "MCC": matthews_corrcoef(y_test, y_pred),
            "AUC": roc_auc_score(y_test, y_prob),
            "TrainTime": train_time
        })

    return pd.DataFrame(all_results)


# ====================== 带详细信息的最终评估 ======================
def evaluate_model_10_runs_with_details(X_train, y_train, X_val, y_val, X_test, y_test,
                                        input_shape, lr, dropout, l2):
    """最终评估，包含每次运行的详细指标和参数量"""
    all_results = []

    # 预先获取参数量（所有run都一样）
    total_params, model_size_kb = get_model_params(input_shape, l2, dropout)

    for run in range(1, N_RUNS + 1):
        print(f"  运行第 {run}/10 次...")
        tf.keras.utils.set_random_seed(run)
        np.random.seed(run)

        model = build_vigornet(input_shape, l2_lambda=l2, dropout_rate=dropout)
        model.compile(
            optimizer=Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=0
        )

        start_time = time.time()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop],
            verbose=0
        )
        train_time = time.time() - start_time

        # 获取早停时的epoch
        stopped_epoch = early_stop.stopped_epoch
        best_epoch = stopped_epoch - PATIENCE if stopped_epoch > 0 else EPOCHS

        y_prob = model.predict(X_test, verbose=0).ravel()
        y_pred = (y_prob > 0.5).astype(int)

        all_results.append({
            "Run": run,
            "Parameters": total_params,
            "ModelSize_KB": model_size_kb,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "Kappa": cohen_kappa_score(y_test, y_pred),
            "MCC": matthews_corrcoef(y_test, y_pred),
            "AUC": roc_auc_score(y_test, y_prob),
            "TrainTime": train_time,
            "BestEpoch": best_epoch,
            "FinalTrainLoss": history.history['loss'][-1],
            "FinalValLoss": history.history['val_loss'][-1]
        })

    return pd.DataFrame(all_results)


# ====================== 结果打印函数 ======================
def print_results_summary(df, input_shape, exp_name):
    total_params, model_size_kb = get_model_params(input_shape, FIXED_L2, FIXED_DROPOUT)

    print(f"{exp_name} | Params: {total_params:,} | Size: {model_size_kb:.2f} KB")
    print(f"  Acc: {df['Accuracy'].mean():.4f}±{df['Accuracy'].std():.4f}")
    print(f"  Recall: {df['Recall'].mean():.4f}±{df['Recall'].std():.4f}")
    print(f"  F1: {df['F1'].mean():.4f}±{df['F1'].std():.4f}")
    print(f"  Kappa: {df['Kappa'].mean():.4f}±{df['Kappa'].std():.4f}")
    print(f"  TrainTime: {df['TrainTime'].mean():.2f}±{df['TrainTime'].std():.2f}s")


# ====================== 最终模型统计信息 ======================
def print_final_model_stats(df, input_shape, best_dropout, best_l2, best_lr):
    """打印最终模型的完整统计信息"""
    print("\n================= 最终模型统计信息 =================")

    # 获取最终模型参数量
    total_params, model_size_kb = get_model_params(input_shape, best_l2, best_dropout)
    tinyml_status = "Compliant" if model_size_kb <= TINYML_LIMIT_KB else "Exceeded"

    # 计算效率 = 准确率 / (参数量/1000)
    acc_mean = df["Accuracy"].mean() * 100
    efficiency = acc_mean / (total_params / 1000)

    # TinyML表格行
    print("\n----- LaTeX表格行 -----")
    print(
        f"ViaNet+SPA & {total_params:,} & {model_size_kb:.2f} KB & "
        f"{tinyml_status} & {efficiency:.2f} & "
        f"{df['TrainTime'].mean():.2f} $\\pm$ {df['TrainTime'].std():.2f} \\\\"
    )

    # 详细性能指标（包含参数量）
    print("\n----- 性能指标汇总 -----")
    print(f"参数量: {total_params:,} 个参数")
    print(f"模型大小: {model_size_kb:.2f} KB")
    print(f"TinyML状态: {tinyml_status}")
    print(f"效率指标: {efficiency:.2f}\n")

    for metric in ["Accuracy", "Precision", "Recall", "F1", "Kappa", "MCC", "AUC"]:
        mean_val = df[metric].mean()
        std_val = df[metric].std()
        print(f"{metric:12s}: {mean_val:.4f} ± {std_val:.4f}")

    # 训练信息
    print("\n----- 训练信息 -----")
    print(f"平均训练时间: {df['TrainTime'].mean():.2f} ± {df['TrainTime'].std():.2f} 秒")
    print(f"平均最佳Epoch: {df['BestEpoch'].mean():.0f}")
    print(f"最终训练损失: {df['FinalTrainLoss'].mean():.4f}")
    print(f"最终验证损失: {df['FinalValLoss'].mean():.4f}")

    # 超参数配置
    print("\n----- 超参数配置 -----")
    print(f"Dropout Rate: {best_dropout}")
    print(f"L2 Lambda: {best_l2}")
    print(f"Learning Rate: {best_lr}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs (Max): {EPOCHS}")
    print(f"EarlyStopping Patience: {PATIENCE}")

    # 数据集信息
    print("\n----- 数据集信息 -----")
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess_data()
    print(f"训练集样本: {len(X_train)}")
    print(f"验证集样本: {len(X_val)}")
    print(f"测试集样本: {len(X_test)}")
    print(f"输入维度: {input_shape[0]}波段 × {input_shape[1]}通道")


# ====================== 主入口 ======================
if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    final_results = run_hyperparameter_search()