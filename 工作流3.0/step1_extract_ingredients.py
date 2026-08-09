"""Step1: 从真实 Excel 中提取配料与月销量（含基底检查）"""

import pandas as pd
import re
from config import (
    RAW_DIR, DATA_DIR, ALL_INGREDIENTS,
    BASES, SINGLE_INGREDIENT_POLICY,
)

INGREDIENTS_SORTED = ALL_INGREDIENTS


def has_base(ings: list) -> bool:
    return any(i in BASES for i in ings)


def ensure_base(ings: list) -> tuple[list, str]:
    """返回 (修正后配料, 处理标记: ok|filled_water|dropped)"""
    if not ings:
        return [], "dropped"
    if has_base(ings):
        return ings, "ok"
    if SINGLE_INGREDIENT_POLICY == "fill_water":
        return ings + ["水"], "filled_water"
    return [], "dropped"


def extract(desc: str) -> list:
    """从商品描述中提取配料（最长匹配优先，每种配料最多计一次）"""
    if not isinstance(desc, str) or not desc.strip():
        return []
    found = []
    remaining = desc
    for ing in INGREDIENTS_SORTED:
        if ing in remaining:
            found.append(ing)
            remaining = remaining.replace(ing, ' ', 1)
    fixed, _ = ensure_base(found)
    return fixed


def parse_sales(text) -> int:
    """解析真实平台月销量文本，支持多种格式"""
    if pd.isna(text):
        return 0
    s = str(text).strip().replace(',', '').replace('，', '')
    if not s:
        return 0

    m = re.search(r'([\d.]+)\s*万', s)
    if m:
        return int(float(m.group(1)) * 10000)

    m = re.search(r'(\d+)', s)
    return int(m.group(1)) if m else 0


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """兼容不同来源 Excel 的列名"""
    rename_map = {}
    for col in df.columns:
        c = str(col).strip()
        if c in ('月售', '月销售量', 'sales'):
            rename_map[col] = '月销量'
        elif c in ('描述', '详情', 'product_desc'):
            rename_map[col] = '商品描述'
        elif c in ('价格', '售价', 'price'):
            rename_map[col] = '最低价格'
        elif c in ('名称', 'name'):
            rename_map[col] = '商品名称'
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def resolve_sales_column(df: pd.DataFrame) -> pd.Series:
    """合并数值列与文本列，得到统一的月销量"""
    if '月销量' in df.columns and '月销量文本' in df.columns:
        numeric = pd.to_numeric(df['月销量'], errors='coerce')
        text_parsed = df['月销量文本'].apply(parse_sales)
        return numeric.fillna(text_parsed).astype(int)
    if '月销量' in df.columns:
        return pd.to_numeric(df['月销量'], errors='coerce').fillna(0).astype(int)
    if '月销量文本' in df.columns:
        return df['月销量文本'].apply(parse_sales)
    raise KeyError('找不到月销量或月销量文本列')


def main():
    DATA_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)
    files = list(RAW_DIR.glob("*.xlsx"))
    if not files:
        print(f"[ERR] 未找到 Excel 文件，请将真实数据放入: {RAW_DIR}")
        return

    total_rows = 0
    total_stats = {"ok": 0, "filled_water": 0, "dropped": 0}

    for f in files:
        df = pd.read_excel(f)
        df = normalize_columns(df)

        required = {'商品描述', '最低价格'}
        missing = required - set(df.columns)
        if '月销量' not in df.columns and '月销量文本' not in df.columns:
            missing = missing | {'月销量'}
        if missing:
            print(f"[WARN] {f.name} 缺少列 {missing}，已跳过")
            continue

        df['月销量'] = resolve_sales_column(df)
        df['提取配料'] = df['商品描述'].apply(extract)

        # 二次基底检查与统计
        cleaned = []
        file_stats = {"ok": 0, "filled_water": 0, "dropped": 0}
        for ings in df['提取配料']:
            fixed, tag = ensure_base(ings)
            file_stats[tag] += 1
            total_stats[tag] += 1
            cleaned.append(fixed)
        df['提取配料'] = cleaned
        df['基底处理'] = df['提取配料'].apply(
            lambda x: "ok" if has_base(x) else "dropped"
        )

        before = len(df)
        df = df[df['提取配料'].apply(len) > 0]
        df['配料'] = df['提取配料'].apply(lambda x: ','.join(x))

        out_path = DATA_DIR / f"配料提取结果_{f.stem}.xlsx"
        df.to_excel(out_path, index=False, engine='openpyxl')

        has_ing = (df['提取配料'].apply(len) > 0).sum()
        print(f"[OK] {f.name} → {before} 条，有效 {len(df)} 条，成功提取配料 {has_ing} 条")
        print(f"     基底处理: ok={file_stats['ok']}, 补水={file_stats['filled_water']}, 剔除={file_stats['dropped']}")
        total_rows += len(df)

    print(f"\n[INFO] Step1 完成，共输出 {total_rows} 条")
    print(f"   汇总基底处理: ok={total_stats['ok']}, 补水={total_stats['filled_water']}, 剔除={total_stats['dropped']}")
    print(f"   输出目录: {DATA_DIR}")


if __name__ == "__main__":
    main()
