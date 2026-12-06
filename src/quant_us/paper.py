from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PaperOrder:
    symbol: str
    quantity: int
    side: str
    order_type: str = "market"
    estimated_price: float | None = None
