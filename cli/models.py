from enum import Enum
from typing import List, Optional, Dict
from pydantic import BaseModel


class AnalystType(str, Enum):
    MARKET = "market"
    # Wire value stays "social" for saved-config and string-keyed-caller
    # back-compat; the user-facing label is "Sentiment Analyst".
    SOCIAL = "social"
    # Merged News + Fundamentals analyst. It branches on asset type internally,
    # so it needs no crypto filtering the way FUNDAMENTALS did.
    CATALYST = "catalyst"
    # Superseded by CATALYST; retained so saved configs still load.
    NEWS = "news"
    FUNDAMENTALS = "fundamentals"


class AssetType(str, Enum):
    STOCK = "stock"
    CRYPTO = "crypto"
