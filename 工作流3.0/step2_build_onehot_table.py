"""Step2: 构建 One-Hot 特征表（含清洗、基底过滤、同特征销量取平均）"""

import ast
import json
import numpy as np
import pandas as pd
from config import (
    DATA_DIR, ALL_INGREDIENTS, FRUITS, DERIVED_FEATURES, BASES,
    MIN_SALES, MAX_SALES, MIN_PRICE, MAX_PRICE,
)


def parse_ingredients(x) -> list:
    if pd.isna(x) or x == '':
        return []
    if isinstance(x, list):
        return x
    try:
        result = ast.literal_eval(x)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError):
        return [i.strip() for i in str(x).split(',') if i.strip()]


def add_derived_features(df: pd.DataFrame, X_df: pd.DataFrame) -> pd.DataFrame:
    """添加与训练/预测一致的衍生特征"""
    X_df['配料数量'] = df['配料列表'].apply(len)
    X_df['是否有珍珠'] = df['配料列表'].apply(lambda x: int('珍珠' in x))
    X_df['是否有水果'] = df['配料列表'].apply(lambda x: int(any(i in FRUITS for i in x)))
    X_df['价格_log'] = np.log1p(df['最低价格'].values)
    return X_df


def main():
    files = list(DATA_DIR.glob("配料提取结果_*.xlsx"))
    if not files:
        print("[ERR] 请先运行 step1")
        return

    dfs = [pd.read_excel(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    print(f"原始数据: {len(df)} 条")

    # ── 清洗 ──
    df = df.dropna(subset=['月销量'])
    df['月销量'] = pd.to_numeric(df['月销量'], errors='coerce')
    df = df.dropna(subset=['月销量'])
    df['最低价格'] = pd.to_numeric(df['最低价格'], errors='coerce')
    df['最低价格'] = df['最低价格'].fillna(df['最低价格'].median())

    before = len(df)
    df = df[(df['月销量'] >= MIN_SALES) & (df['月销量'] <= MAX_SALES)]
    df = df[(df['最低价格'] >= MIN_PRICE) & (df['最低价格'] <= MAX_PRICE)]
    print(f"过滤异常销量/价格: {before} → {len(df)} 条")

    df['配料列表'] = df['提取配料'].apply(parse_ingredients)
    df = df[df['配料列表'].apply(len) > 0]
    print(f"保留有配料记录: {len(df)} 条")

    # 防御性：再次过滤无基底样本
    before_base = len(df)
    df = df[df['配料列表'].apply(lambda x: any(i in BASES for i in x))]
    print(f"过滤无基底样本: {before_base} → {len(df)} 条")

    # ── 同特征（配料+价格）销量取平均 ──
    df['_ing_key'] = df['配料列表'].apply(lambda x: ','.join(sorted(x)))
    before_agg = len(df)
    agg_dict = {'月销量': 'mean'}
    if '商品名称' in df.columns:
        agg_dict['商品名称'] = 'first'
    if '商家名称' in df.columns:
        agg_dict['商家名称'] = lambda x: '|'.join(sorted(set(str(v) for v in x if pd.notna(v)))[:3])

    df = df.groupby(['_ing_key', '最低价格'], as_index=False).agg(agg_dict)
    df['月销量'] = df['月销量'].round().astype(int)
    df['配料列表'] = df['_ing_key'].apply(lambda x: x.split(',') if x else [])
    df = df.drop(columns=['_ing_key'])
    print(f"同特征聚合（销量取平均）: {before_agg} → {len(df)} 条")

    if len(df) < 50:
        print("[WARN] 有效样本不足 50 条，模型可能不稳定，建议补充数据")

    # ── 词汇表 ──
    vocab_set = set(ALL_INGREDIENTS)
    for lst in df['配料列表']:
        vocab_set.update(lst)
    vocab = sorted(vocab_set)
    print(f"词汇表大小: {len(vocab)}")

    # ── One-Hot ──
    X = np.zeros((len(df), len(vocab)), dtype=np.int8)
    vocab_index = {name: i for i, name in enumerate(vocab)}
    for i, lst in enumerate(df['配料列表']):
        for ing in lst:
            if ing in vocab_index:
                X[i, vocab_index[ing]] = 1

    X_df = pd.DataFrame(X, columns=vocab)
    X_df['最低价格'] = df['最低价格'].values
    X_df = add_derived_features(df, X_df)
    X_df['月销量'] = df['月销量'].values

    out_csv = DATA_DIR / "配料_onehot_特征表.csv"
    X_df.to_csv(out_csv, index=False, encoding='utf-8-sig')

    with open(DATA_DIR / "onehot_vocab.txt", 'w', encoding='utf-8') as f:
        f.write('\n'.join(vocab))

    meta = {
        "vocab_size": len(vocab),
        "derived_features": DERIVED_FEATURES,
        "sample_count": len(df),
        "sales_mean": float(df['月销量'].mean()),
        "sales_median": float(df['月销量'].median()),
        "aggregation": "mean_sales_by_ingredients_and_price",
    }
    with open(DATA_DIR / "feature_meta.json", 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] 特征表已保存: {out_csv}")
    print(f"   形状: {X_df.shape}（{len(vocab)} 配料 + 1 价格 + {len(DERIVED_FEATURES)} 衍生 + 1 目标）")
    print(f"   月销量: 均值={df['月销量'].mean():.0f}, 中位数={df['月销量'].median():.0f}")


if __name__ == "__main__":
    main()
