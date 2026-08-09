"""Streamlit 前端：配料选择制作奶茶 + 销量预测 + 相似饮品推荐"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from catalog import find_similar_drinks
from config import APP_DATA_DIR as DATA_DIR, TEAS, MILK_BASES, FRUITS, ALL_INGREDIENTS, MIN_PRICE, MAX_PRICE
from features import build_feature_vector, has_valid_base

MODEL_PATH = DATA_DIR / "奶茶销量预测模型_lgb.pkl"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.txt"
MODEL_META_PATH = DATA_DIR / "model_meta.json"

CATEGORIES = {
    "茶底": sorted(TEAS),
    "奶基底": sorted(MILK_BASES),
    "小料": ['珍珠', '椰果', '脆波波', '冻冻', '芋圆', '麻薯', '奶冻', '布蕾', '西米', '小丸子', '红豆', '血糯米'],
    "水果": sorted(FRUITS),
    "风味": ['黑糖', '抹茶', '桂花', '玫瑰', '香草', '蜂蜜', '可可', '薄荷'],
}


def get_available_categories(feature_names: list) -> dict:
    vocab = set(feature_names)
    result = {}
    for cat, items in CATEGORIES.items():
        available = [i for i in items if i in vocab]
        if available:
            result[cat] = available
    categorized = {i for items in CATEGORIES.values() for i in items}
    others = sorted([i for i in ALL_INGREDIENTS if i in vocab and i not in categorized])
    if others:
        result["其他"] = others
    return result


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_feature_names():
    if not FEATURE_NAMES_PATH.exists():
        return []
    return FEATURE_NAMES_PATH.read_text(encoding="utf-8").splitlines()


def load_transform():
    if MODEL_META_PATH.exists():
        meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        return meta.get("target_transform", "log1p"), meta.get("model_type", "unknown")
    return "log1p", "unknown"


def predict_sales(model, feature_names, price, ingredients, transform):
    X = build_feature_vector(price, ingredients, feature_names)
    pred_log = model.predict(X)[0]
    if transform == "log1p":
        return int(round(np.expm1(pred_log)))
    return int(round(pred_log))


def render_ingredient_picker(categories: dict) -> list:
    """分类选择配料"""
    selected = []
    st.markdown("**🧪 选择配料**")
    for cat, items in categories.items():
        picked = st.multiselect(
            cat,
            items,
            default=[x for x in st.session_state.cup_ingredients if x in items],
            key=f"pick_{cat}",
        )
        selected.extend(picked)
    return list(dict.fromkeys(selected))


def render_cup_visual(ingredients: list):
    """杯子可视化"""
    if ingredients:
        balls = " ".join(f"`{i}`" for i in ingredients)
        st.markdown(
            f"""
            <div style="text-align:center;padding:20px;background:linear-gradient(180deg,#fff5f8,#ffd6e7);
            border-radius:20px;border:2px dashed #ff6b9d;margin:12px 0;">
                <div style="font-size:48px;">🧋</div>
                <div style="margin-top:8px;font-size:14px;color:#666;">杯中配料</div>
                <div style="margin-top:8px;">{balls}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="text-align:center;padding:28px;background:#fafafa;border-radius:20px;
            border:2px dashed #ddd;margin:12px 0;color:#999;">
                <div style="font-size:48px;">🥤</div>
                <div>在上方选择配料放入杯中</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_similar_drinks(similar: pd.DataFrame):
    if similar.empty:
        st.info("暂无相似门店饮品，可尝试增加更多配料")
        return

    st.markdown("#### 🏪 门店相似饮品推荐")
    for _, row in similar.iterrows():
        col_img, col_info = st.columns([1, 4])
        with col_img:
            img = row.get("商品图片")
            if isinstance(img, str) and img.startswith("http"):
                st.image(img, width=80)
            else:
                st.markdown("🧋")
        with col_info:
            st.markdown(
                f"**{row['商品名称']}**  \n"
                f"📍 {row['商家名称']}  \n"
                f"💰 ¥{row['最低价格']} · 月售 {row['月销量']} 杯 · 相似度 {row['相似度']:.0%}  \n"
                f"🧪 {row['配料']}"
            )
        st.divider()


def main():
    st.set_page_config(
        page_title="奶茶制作台",
        page_icon="🧋",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; max-width: 1400px; }
        .result-card {
            background: linear-gradient(135deg, #fff5f8, #ffffff);
            border: 2px solid #ffd6e7;
            border-radius: 20px;
            padding: 24px;
            text-align: center;
        }
        .sales-number {
            font-size: 3rem;
            font-weight: 800;
            color: #ff6b9d;
            line-height: 1.1;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    model = load_model()
    feature_names = load_feature_names()
    transform, model_type = load_transform()

    if model is None or not feature_names:
        st.error("模型未就绪，无法加载预测功能。")
        missing = []
        if model is None:
            missing.append(str(MODEL_PATH))
        if not feature_names:
            missing.append(str(FEATURE_NAMES_PATH))
        st.code("\n".join(missing), language="text")
        st.info("请确保 `data/` 目录包含模型文件和 feature_names.txt，然后在 Streamlit 中 Reboot app。")
        return

    if "cup_ingredients" not in st.session_state:
        st.session_state.cup_ingredients = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    categories = get_available_categories(feature_names)

    st.title("🧋 奶茶制作台")
    st.caption("选择配料 → 设定价格 → 确认制作，查看预测月销量与门店相似饮品")

    col_cup, col_result = st.columns([1.55, 1], gap="large")

    with col_cup:
        st.session_state.cup_ingredients = render_ingredient_picker(categories)
        render_cup_visual(st.session_state.cup_ingredients)

        price = st.slider(
            "定价（元）",
            min_value=float(MIN_PRICE),
            max_value=min(float(MAX_PRICE), 35.0),
            value=18.0,
            step=0.5,
        )

        if st.button("✨ 确认制作", type="primary", key="confirm_main"):
            st.session_state.pending_confirm = True

        if st.session_state.cup_ingredients:
            st.info("已选：" + "、".join(st.session_state.cup_ingredients))
        else:
            st.warning("请先选择至少一种配料")

    with col_result:
        st.subheader("📊 制作结果")

        should_run = st.session_state.get("pending_confirm") and st.session_state.cup_ingredients

        if should_run:
            ingredients = st.session_state.cup_ingredients
            if not has_valid_base(ingredients):
                st.warning("当前搭配缺少基底（茶/奶/水），预测结果可能偏差")

            sales = predict_sales(model, feature_names, price, ingredients, transform)
            similar = find_similar_drinks(ingredients, price=price, top_k=5)

            st.session_state.last_result = {
                "ingredients": ingredients,
                "price": price,
                "sales": sales,
                "similar": similar,
            }
            st.session_state.pending_confirm = False

        result = st.session_state.last_result

        if result:
            st.markdown(
                f"""
                <div class="result-card">
                    <div style="font-size:1rem;color:#888;margin-bottom:8px;">预测月销量</div>
                    <div class="sales-number">{result['sales']}</div>
                    <div style="font-size:1rem;color:#666;margin-top:8px;">杯 / 月</div>
                    <div style="margin-top:16px;color:#555;">
                        ¥{result['price']} · {'、'.join(result['ingredients'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("")
            render_similar_drinks(result["similar"])
        else:
            st.markdown(
                """
                <div class="result-card" style="color:#aaa;padding:48px 24px;">
                    制作完成后<br/>这里会显示预测月销量<br/>和门店相似饮品
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(f"模型: {model_type}")


if __name__ == "__main__":
    main()
