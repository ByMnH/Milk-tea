"""Step4: 命令行销量预测（含完整衍生特征）"""

import json
import joblib
import numpy as np
from pathlib import Path

from config import DATA_DIR, TEAS, MILK_BASES
from features import build_feature_vector, has_valid_base, validate_ingredients

MODEL_PATH = DATA_DIR / "奶茶销量预测模型_lgb.pkl"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.txt"
MODEL_META_PATH = DATA_DIR / "model_meta.json"

REQUIRED_BASE_HINT = "红茶/绿茶/乌龙茶/茉莉绿茶/四季春/鲜奶/牛乳/椰奶/水"


def main():
    print("=" * 60)
    print("奶茶销量预测器 v3.0")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print("[ERR] 模型文件不存在，请先运行 step3")
        return

    try:
        model = joblib.load(MODEL_PATH)
        print("[OK] 模型加载成功")
    except Exception as e:
        print(f"[ERR] 模型加载失败: {e}")
        return

    if not FEATURE_NAMES_PATH.exists():
        print("[ERR] feature_names.txt 不存在，请重新运行 step3")
        return

    with open(FEATURE_NAMES_PATH, 'r', encoding='utf-8') as f:
        feature_names = [line.strip() for line in f if line.strip()]

    transform = 'log1p'
    if MODEL_META_PATH.exists():
        with open(MODEL_META_PATH, 'r', encoding='utf-8') as f:
            meta = json.load(f)
            transform = meta.get('target_transform', 'log1p')
            print(f"[INFO] 当前模型: {meta.get('model_type', 'unknown')}")

    ingredient_names = [n for n in feature_names
                        if n not in ('最低价格', '配料数量', '是否有珍珠', '是否有水果', '价格_log')]
    print(f"[OK] 特征总数: {len(feature_names)}，配料 {len(ingredient_names)} 种")
    print(f"\n输入格式: 价格,配料1,配料2,...")
    print(f"示例: 18,红茶,鲜奶,珍珠")
    print(f"必须包含基底（{REQUIRED_BASE_HINT}）")
    print("输入 q 退出\n")

    while True:
        raw = input("> ").strip()
        if raw.lower() == 'q':
            break
        if not raw:
            continue

        raw = raw.replace("，", ",").replace("、", ",")
        parts = [p.strip() for p in raw.split(",") if p.strip()]

        if len(parts) < 2:
            print("[ERR] 格式: 价格,配料1,配料2...")
            continue

        try:
            price = float(parts[0])
            if price <= 0:
                print("[ERR] 价格必须大于 0")
                continue
        except ValueError:
            print("[ERR] 价格必须是数字")
            continue

        valid, invalid = validate_ingredients(parts[1:], ingredient_names)
        if invalid:
            print(f"[WARN] 未识别配料: {invalid}")
        if not valid:
            print("[ERR] 无有效配料")
            continue
        if not has_valid_base(valid):
            print(f"[ERR] 缺少基底（{REQUIRED_BASE_HINT}）")
            continue

        X = build_feature_vector(price, valid, feature_names)
        pred_log = model.predict(X)[0]
        pred = int(round(np.expm1(pred_log))) if transform == 'log1p' else int(round(pred_log))

        print(f"价格: {price}元 | 配料: {valid}")
        print(f"预测月销量: {pred} 杯\n")


if __name__ == "__main__":
    main()
