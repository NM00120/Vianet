import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, recall_score, f1_score, cohen_kappa_score
import warnings

warnings.filterwarnings("ignore")


# =========================
# 数据加载（合并 train + val）
# =========================
def load_data(train_path, val_path):
    df_train = pd.read_csv(train_path, index_col=0)
    df_val = pd.read_csv(val_path, index_col=0)

    df = pd.concat([df_train, df_val], axis=0)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    return X, y


# =========================
# 单次 PLS-DA 训练与评估
# =========================
def plsda_train_test(X_train, y_train, X_val, y_val, n_components):
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    n_classes = len(np.unique(y_train_enc))
    y_train_dummy = np.zeros((len(y_train_enc), n_classes))
    y_train_dummy[np.arange(len(y_train_enc)), y_train_enc] = 1

    pls = PLSRegression(n_components=n_components, scale=False)
    pls.fit(X_train, y_train_dummy)

    y_pred_prob = pls.predict(X_val)
    y_pred = np.argmax(y_pred_prob, axis=1)

    acc = accuracy_score(y_val_enc, y_pred)
    rec = recall_score(y_val_enc, y_pred, average="macro")
    f1 = f1_score(y_val_enc, y_pred, average="macro")
    kappa = cohen_kappa_score(y_val_enc, y_pred)

    return acc, rec, f1, kappa


# =========================
# 重复 K 折交叉验证
# =========================
def repeated_kfold_plsda(X, y, n_splits, n_repeats):
    n_classes = len(np.unique(y))
    max_components = min(n_classes, X.shape[1])
    n_components = min(5, max_components)

    all_repeat_scores = []

    for repeat in range(n_repeats):
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=repeat
        )

        fold_scores = []

        for train_idx, val_idx in cv.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            scores = plsda_train_test(
                X_train, y_train, X_val, y_val, n_components
            )
            fold_scores.append(scores)

        fold_scores = np.array(fold_scores)
        all_repeat_scores.append(fold_scores.mean(axis=0))

    return np.array(all_repeat_scores), n_components


# =========================
# 主函数
# =========================
def main():
    feature_methods = {
        "SG": (
            r"F:\chill\1 21HL\3process\期刊级_独立测试集_结果\21hl11_train.csv",
            r"F:\chill\1 21HL\3process\期刊级_独立测试集_结果\21hl11_val.csv",
            r"F:\chill\1 21HL\3process\期刊级_独立测试集_结果\21hl11_test.csv",
        )
    }

    cv_settings = {
        "5-fold CV": 5,
        "10-fold CV": 10
    }

    n_repeats = 10

    results = []

    for method, (train_path, val_path) in feature_methods.items():
        print(f"\n==============================")
        print(f"方法: {method}")
        print(f"==============================")

        X, y = load_data(train_path, val_path)
        print(f"样本数: {X.shape[0]}, 特征数: {X.shape[1]}")

        for cv_name, n_splits in cv_settings.items():
            scores, n_comp = repeated_kfold_plsda(
                X, y, n_splits=n_splits, n_repeats=n_repeats
            )

            mean = scores.mean(axis=0) * 100
            std = scores.std(axis=0) * 100

            print(f"\n[{cv_name} × {n_repeats}]")
            print(f"PLS components: {n_comp}")
            print(f"Accuracy : {mean[0]:.2f} ± {std[0]:.2f}")
            print(f"Recall   : {mean[1]:.2f} ± {std[1]:.2f}")
            print(f"F1-score : {mean[2]:.2f} ± {std[2]:.2f}")
            print(f"Kappa    : {mean[3]:.3f} ± {std[3]:.3f}")

            results.append({
                "Method": method,
                "CV": cv_name,
                "Components": n_comp,
                "Accuracy (%)": f"{mean[0]:.2f} ± {std[0]:.2f}",
                "Recall (%)": f"{mean[1]:.2f} ± {std[1]:.2f}",
                "F1 (%)": f"{mean[2]:.2f} ± {std[2]:.2f}",
                "Kappa": f"{mean[3]/100:.3f} ± {std[3]/100:.3f}"
            })

    df = pd.DataFrame(results)
    print("\n==============================")
    print("最终汇总结果")
    print("==============================")
    print(df.to_string(index=False))

    df.to_csv(r"F:\chill\1 21HL\3process\PLS_DA_5fold_10fold_Comparison.csv", index=False)


if __name__ == "__main__":
    main()
