"""Explicit selection of model implementations by CLI name."""

from recsys.models.item_knn import ItemKNN
from recsys.models.top_popular import TopPopular

MODELS = {"TopPopular": TopPopular, "ItemKNN": ItemKNN}
