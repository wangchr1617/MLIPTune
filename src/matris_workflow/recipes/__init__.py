"""Built-in scientific recipes for the shared workflow."""
from . import periodic, w12_chloride

DEFAULT = w12_chloride.name
RECIPES = {DEFAULT: w12_chloride, periodic.name: periodic}


def get_recipe(name):
    if not isinstance(name, str) or name not in RECIPES:
        raise ValueError(f"Unknown recipe {name!r}; available: {', '.join(RECIPES)}")
    return RECIPES[name]
