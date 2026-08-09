"""拖拽奶茶杯组件封装"""

from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT_PATH = Path(__file__).resolve().parent / "components" / "drag_cup"
drag_cup = components.declare_component("drag_cup", path=str(_COMPONENT_PATH))


def render_drag_cup(
    categories: dict,
    default_ingredients: list | None = None,
    key: str | None = None,
):
    return drag_cup(
        categories=categories,
        default_ingredients=default_ingredients or [],
        key=key,
        default=None,
    )
