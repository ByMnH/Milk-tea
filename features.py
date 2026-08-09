"""公共特征构造（step4 / app 共用）"""

import numpy as np
import pandas as pd
from config import FRUITS, TEAS, MILK_BASES, BASES


def build_feature_vector(price: float, ingredients: list, feature_names: list) -> pd.DataFrame:
    vec = {name: 0 for name in feature_names}
    vec['最低价格'] = price
    for ing in ingredients:
        if ing in vec:
            vec[ing] = 1
    vec['配料数量'] = len(ingredients)
    vec['是否有珍珠'] = int('珍珠' in ingredients)
    vec['是否有水果'] = int(any(i in FRUITS for i in ingredients))
    vec['价格_log'] = np.log1p(price)
    return pd.DataFrame([[vec[n] for n in feature_names]], columns=feature_names)


def has_valid_base(ingredients: list) -> bool:
    return any(i in BASES for i in ingredients)


def validate_ingredients(ingredient_inputs: list, ingredient_names: list) -> tuple[list, list]:
    valid = [p for p in ingredient_inputs if p in ingredient_names]
    invalid = [p for p in ingredient_inputs if p not in ingredient_names]
    return valid, invalid
