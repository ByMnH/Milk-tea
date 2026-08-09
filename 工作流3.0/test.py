"""快速验证模型是否正常工作"""

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from config import DATA_DIR
from features import build_feature_vector

MODEL_PATH = DATA_DIR / "奶茶销量预测模型_lgb.pkl"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.txt"
MODEL_META_PATH = DATA_DIR / "model_meta.json"
FEATURE_CSV = DATA_DIR / "配料_onehot_特征表.csv"


def main():
    if not MODEL_PATH.exists():
        print("[ERR] 模型不存在，请先运行 run_all.py")
        return

    model = joblib.load(MODEL_PATH)
    feature_names = FEATURE_NAMES_PATH.read_text(encoding='utf-8').splitlines()

    transform = 'log1p'
    if MODEL_META_PATH.exists():
        meta = json.loads(MODEL_META_PATH.read_text(encoding='utf-8'))
        transform = meta.get('target_transform', 'log1p')
        print(f"模型类型: {meta.get('model_type')}")
        if 'comparison' in meta:
            print("模型对比:")
            for name, m in meta['comparison'].items():
                print(f"  {name}: 测试 R2={m['test_r2']}, MAPE={m['test_mape']}%")

    ingredients = ['红茶', '鲜奶', '珍珠']
    price = 18.0
    X = build_feature_vector(price, ingredients, feature_names)
    pred_log = model.predict(X)[0]
    pred = int(round(np.expm1(pred_log))) if transform == 'log1p' else int(round(pred_log))
    print(f"\n测试输入: {price}元, {ingredients}")
    print(f"预测销量: {pred} 杯")

    if FEATURE_CSV.exists():
        df = pd.read_csv(FEATURE_CSV)
        X_all = df.drop(columns=['月销量'])
        y = df['月销量']
        y_pred = np.expm1(model.predict(X_all)) if transform == 'log1p' else model.predict(X_all)
        print(f"全量数据 R2: {r2_score(y, y_pred):.4f}")


if __name__ == "__main__":
    main()
