"""各步骤共用的配料词表与路径配置"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path.home() / "Desktop" / "奶茶数据仓库"
PROJECT_DATA_DIR = PROJECT_DIR / "data"

# 云端部署优先用项目内 data/；本地若 Desktop 有更新模型则用之
def _resolve_data_dir() -> Path:
    bundled = PROJECT_DATA_DIR / "奶茶销量预测模型_lgb.pkl"
    local = DATA_DIR / "奶茶销量预测模型_lgb.pkl"
    if bundled.exists():
        return PROJECT_DATA_DIR
    if local.exists():
        return DATA_DIR
    return PROJECT_DATA_DIR

APP_DATA_DIR = _resolve_data_dir()

RAW_DIR = Path.home() / "Desktop" / "配料提取处理站"
DOCS_DIR = PROJECT_DIR / "docs"

# 茶底（预测时必须包含其一）
TEAS = {'红茶', '绿茶', '乌龙茶', '茉莉绿茶', '四季春', '铁观音', '大红袍', '普洱'}

# 奶/乳基底
MILK_BASES = {'鲜奶', '牛乳', '椰奶', '冰博克', '厚椰乳', '燕麦奶'}

# 所有合法基底 = 茶 + 奶 + 水
BASES = TEAS | MILK_BASES | {'水'}

# 单配料样本处理: "fill_water" 自动补水 | "drop" 剔除
SINGLE_INGREDIENT_POLICY = "fill_water"

FRUITS = {'芒果', '草莓', '柠檬', '橙子', '百香果', '西柚', '葡萄', '水蜜桃', '凤梨', '芭乐', '荔枝'}

ALL_INGREDIENTS = sorted([
    '红茶', '绿茶', '乌龙茶', '茉莉绿茶', '四季春', '铁观音', '大红袍', '普洱',
    '鲜奶', '牛乳', '椰奶', '冰博克', '厚椰乳', '燕麦奶', '水',
    '珍珠', '椰果', '脆波波', '冻冻', '芋圆', '麻薯', '奶冻', '布蕾', '西米', '小丸子', '红豆', '血糯米',
    '芒果', '草莓', '柠檬', '橙子', '百香果', '西柚', '葡萄', '水蜜桃', '凤梨', '芭乐', '荔枝',
    '黑糖', '抹茶', '桂花', '玫瑰', '香草', '蜂蜜', '可可', '薄荷'
], key=len, reverse=True)

DERIVED_FEATURES = ['配料数量', '是否有珍珠', '是否有水果', '价格_log']

MIN_SALES = 10
MAX_SALES = 50000
MIN_PRICE = 5
MAX_PRICE = 80

# step3 模型开关: "lgb" | "rf" | "both"
MODEL_MODE = "both"
