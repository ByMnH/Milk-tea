"""门店饮品目录加载与相似推荐"""

import ast
from pathlib import Path

import pandas as pd

from config import DATA_DIR, PROJECT_DIR

CATALOG_CSV = PROJECT_DIR / "data" / "products.csv"


def _parse_ingredients(value) -> set[str]:
    if pd.isna(value) or value == "":
        return set()
    if isinstance(value, list):
        return set(value)
    s = str(value).strip()
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return set(parsed)
    except (ValueError, SyntaxError):
        pass
    return {x.strip() for x in s.split(",") if x.strip()}


def _load_from_excel() -> pd.DataFrame:
    files = list(DATA_DIR.glob("配料提取结果_*.xlsx"))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        df = pd.read_excel(f)
        cols = ["商家名称", "商品名称", "最低价格", "配料", "月销量", "商品图片"]
        cols = [c for c in cols if c in df.columns]
        dfs.append(df[cols])
    return pd.concat(dfs, ignore_index=True)


def load_catalog() -> pd.DataFrame:
    """加载门店饮品目录，优先读项目内 CSV，否则从 Excel 重建"""
    if CATALOG_CSV.exists():
        df = pd.read_csv(CATALOG_CSV, encoding="utf-8-sig")
    else:
        df = _load_from_excel()
        if df.empty:
            return df
        CATALOG_CSV.parent.mkdir(exist_ok=True)
        df.to_csv(CATALOG_CSV, index=False, encoding="utf-8-sig")

    df["配料集合"] = df["配料"].apply(_parse_ingredients)
    df["最低价格"] = pd.to_numeric(df["最低价格"], errors="coerce")
    df["月销量"] = pd.to_numeric(df["月销量"], errors="coerce").fillna(0).astype(int)
    return df


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def find_similar_drinks(
    ingredients: list[str],
    price: float | None = None,
    top_k: int = 5,
) -> pd.DataFrame:
    """按配料相似度推荐门店饮品"""
    catalog = load_catalog()
    if catalog.empty or not ingredients:
        return pd.DataFrame()

    target = set(ingredients)
    rows = []
    for _, row in catalog.iterrows():
        ings = row["配料集合"]
        if not ings:
            continue
        sim = jaccard_similarity(target, ings)
        if sim <= 0:
            continue
        price_diff = abs(float(row["最低价格"]) - price) if price is not None else 0
        rows.append({
            "商家名称": row.get("商家名称", ""),
            "商品名称": row.get("商品名称", ""),
            "最低价格": row.get("最低价格"),
            "月销量": row.get("月销量", 0),
            "配料": row.get("配料", ""),
            "相似度": round(sim, 3),
            "商品图片": row.get("商品图片", ""),
            "_price_diff": price_diff,
        })

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["相似度", "月销量", "_price_diff"],
        ascending=[False, False, True],
    ).head(top_k)
    return result.drop(columns=["_price_diff"])
