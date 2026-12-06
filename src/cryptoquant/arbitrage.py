"""Bellman-Ford triangular and cross-pair cryptocurrency arbitrage detector."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ExchangeEdge:
    """Directed currency conversion edge weighted by -log(rate * (1 - taker_fee))."""

    source: str
    target: str
    rate: float
    taker_fee: float = 0.001
    pair: str = ""
    exchange: str = "sim"

    def __post_init__(self) -> None:
        if self.rate <= 0 or not math.isfinite(self.rate):
            raise ValueError("Exchange rate must be positive and finite.")
        if not (0.0 <= self.taker_fee < 1.0):
            raise ValueError("taker_fee must be in [0.0, 1.0).")
        if not self.pair:
            object.__setattr__(self, "pair", f"{self.source}/{self.target}")

    @property
    def effective_rate(self) -> float:
        """Rate net of taker fee."""
        return self.rate * (1.0 - self.taker_fee)

    @property
    def weight(self) -> float:
        """Bellman-Ford additive log-space edge weight."""
        return -math.log(self.effective_rate)


@dataclass(frozen=True, slots=True)
class ArbitrageOpportunity:
    """Detected profitable negative-weight cycle in an exchange rate graph."""

    cycle: tuple[str, ...]
    edges: tuple[ExchangeEdge, ...]
    gross_multiplier: float
    net_multiplier: float
    net_roi: float
    net_roi_bps: float
    total_weight: float

    def simulate_trade(self, start_amount: float = 10_000.0) -> dict[str, float]:
        """Simulate sequential execution around the detected arbitrage loop."""
        if start_amount <= 0:
            raise ValueError("start_amount must be positive.")
        current = float(start_amount)
        for edge in self.edges:
            current *= edge.effective_rate
        profit = current - start_amount
        return {
            "start_amount": float(start_amount),
            "end_amount": current,
            "net_profit": profit,
            "net_roi_pct": (profit / start_amount) * 100.0,
        }


class ArbitrageGraph:
    """Directed multi-asset exchange graph using Bellman-Ford negative cycle detection."""

    def __init__(self, default_taker_fee_bps: float = 10.0) -> None:
        if default_taker_fee_bps < 0 or default_taker_fee_bps >= 10_000.0:
            raise ValueError("default_taker_fee_bps must be in [0, 10000).")
        self.default_taker_fee = default_taker_fee_bps / 10_000.0
        self._edges: list[ExchangeEdge] = []
        self._nodes: set[str] = set()

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(self._nodes))

    @property
    def edges(self) -> tuple[ExchangeEdge, ...]:
        return tuple(self._edges)

    def _resolve_fee(
        self,
        taker_fee: float | None,
        fee_bps: float | None,
    ) -> float:
        if taker_fee is not None and fee_bps is not None:
            raise ValueError("Specify either taker_fee or fee_bps, not both.")
        if fee_bps is not None:
            return fee_bps / 10_000.0
        if taker_fee is not None:
            return taker_fee
        return self.default_taker_fee

    def add_edge(
        self,
        source: str,
        target: str,
        rate: float,
        *,
        taker_fee: float | None = None,
        fee_bps: float | None = None,
        pair: str = "",
        exchange: str = "sim",
    ) -> ExchangeEdge:
        """Add a directed conversion edge source -> target."""
        src = source.strip().upper()
        dst = target.strip().upper()
        if not src or not dst or src == dst:
            raise ValueError("source and target must be distinct non-empty currency symbols.")
        fee = self._resolve_fee(taker_fee, fee_bps)
        edge = ExchangeEdge(
            source=src,
            target=dst,
            rate=float(rate),
            taker_fee=fee,
            pair=pair or f"{src}/{dst}",
            exchange=exchange,
        )
        self._edges.append(edge)
        self._nodes.update((src, dst))
        return edge

    def add_pair(
        self,
        base: str,
        quote: str,
        *,
        rate: float | None = None,
        bid: float | None = None,
        ask: float | None = None,
        taker_fee: float | None = None,
        fee_bps: float | None = None,
        exchange: str = "sim",
    ) -> tuple[ExchangeEdge, ExchangeEdge]:
        """Add bidirectional edges for a trading pair using spot rate or bid/ask spread."""
        if rate is not None:
            if bid is not None or ask is not None:
                raise ValueError("Provide either rate or bid/ask, not both.")
            bid_val = float(rate)
            ask_val = float(rate)
        elif bid is not None and ask is not None:
            if bid <= 0 or ask <= 0 or bid > ask:
                raise ValueError("Require 0 < bid <= ask.")
            bid_val = float(bid)
            ask_val = float(ask)
        else:
            raise ValueError("Must provide either rate or both bid and ask.")

        base_sym = base.strip().upper()
        quote_sym = quote.strip().upper()
        pair_label = f"{base_sym}/{quote_sym}"
        sell_edge = self.add_edge(
            base_sym,
            quote_sym,
            bid_val,
            taker_fee=taker_fee,
            fee_bps=fee_bps,
            pair=pair_label,
            exchange=exchange,
        )
        buy_edge = self.add_edge(
            quote_sym,
            base_sym,
            1.0 / ask_val,
            taker_fee=taker_fee,
            fee_bps=fee_bps,
            pair=pair_label,
            exchange=exchange,
        )
        return sell_edge, buy_edge

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        default_taker_fee_bps: float = 10.0,
    ) -> ArbitrageGraph:
        """Load exchange rate edges or pairs from a JSON specification file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        fee_bps = float(payload.get("default_taker_fee_bps", default_taker_fee_bps))
        graph = cls(default_taker_fee_bps=fee_bps)

        for item in payload.get("edges", ()):
            graph.add_edge(
                item["source"],
                item["target"],
                float(item["rate"]),
                fee_bps=float(item["fee_bps"]) if "fee_bps" in item else None,
                taker_fee=float(item["taker_fee"]) if "taker_fee" in item else None,
                pair=item.get("pair", ""),
                exchange=item.get("exchange", "sim"),
            )
        for item in payload.get("pairs", ()):
            graph.add_pair(
                item["base"],
                item["quote"],
                rate=float(item["rate"]) if "rate" in item else None,
                bid=float(item["bid"]) if "bid" in item else None,
                ask=float(item["ask"]) if "ask" in item else None,
                fee_bps=float(item["fee_bps"]) if "fee_bps" in item else None,
                taker_fee=float(item["taker_fee"]) if "taker_fee" in item else None,
                exchange=item.get("exchange", "sim"),
            )
        return graph

    def detect_opportunities(
        self,
        *,
        min_roi: float = 1e-9,
        max_cycle_edges: int = 8,
    ) -> list[ArbitrageOpportunity]:
        """Find profitable arbitrage cycles via Bellman-Ford negative cycle detection."""
        nodes = self.nodes
        num_nodes = len(nodes)
        if num_nodes < 2 or not self._edges:
            return []

        # Virtual super-source distance 0 across all nodes detects cycles in any component.
        dist: dict[str, float] = dict.fromkeys(nodes, 0.0)
        parent: dict[str, ExchangeEdge | None] = dict.fromkeys(nodes, None)

        for _ in range(num_nodes - 1):
            updated = False
            for edge in self._edges:
                cand = dist[edge.source] + edge.weight
                if cand < dist[edge.target] - 1e-15:
                    dist[edge.target] = cand
                    parent[edge.target] = edge
                    updated = True
            if not updated:
                break

        seen_keys: set[tuple[tuple[str, str, str, float], ...]] = set()
        opportunities: list[ArbitrageOpportunity] = []

        for edge in self._edges:
            cand = dist[edge.source] + edge.weight
            if cand >= dist[edge.target] - 1e-12:
                continue

            dist[edge.target] = cand
            parent[edge.target] = edge
            cycle_edges = _extract_cycle_from_parent(edge.target, parent, num_nodes)
            if not cycle_edges or len(cycle_edges) > max_cycle_edges:
                continue

            canonical_edges = _canonicalize_cycle(cycle_edges)
            key = tuple(
                (e.source, e.target, e.exchange, round(e.rate, 12)) for e in canonical_edges
            )
            if key in seen_keys:
                continue

            gross_mult = math.prod(e.rate for e in canonical_edges)
            net_mult = math.prod(e.effective_rate for e in canonical_edges)
            net_roi = net_mult - 1.0
            if net_roi <= min_roi:
                continue

            seen_keys.add(key)
            cycle_nodes = (*[e.source for e in canonical_edges], canonical_edges[0].source)
            total_weight = sum(e.weight for e in canonical_edges)
            opportunities.append(
                ArbitrageOpportunity(
                    cycle=cycle_nodes,
                    edges=canonical_edges,
                    gross_multiplier=gross_mult,
                    net_multiplier=net_mult,
                    net_roi=net_roi,
                    net_roi_bps=net_roi * 10_000.0,
                    total_weight=total_weight,
                )
            )

        opportunities.sort(key=lambda opp: opp.net_roi, reverse=True)
        return opportunities


def _extract_cycle_from_parent(
    start_node: str,
    parent: dict[str, ExchangeEdge | None],
    max_steps: int,
) -> tuple[ExchangeEdge, ...] | None:
    cursor: str | None = start_node
    for _ in range(max_steps):
        if cursor is None:
            return None
        edge = parent.get(cursor)
        if edge is None:
            return None
        cursor = edge.source

    visited_pos: dict[str, int] = {}
    back_edges: list[ExchangeEdge] = []
    step = 0
    while cursor is not None and cursor not in visited_pos and step <= max_steps + 1:
        visited_pos[cursor] = len(back_edges)
        edge = parent.get(cursor)
        if edge is None:
            return None
        back_edges.append(edge)
        cursor = edge.source
        step += 1

    if cursor is None or cursor not in visited_pos:
        return None
    cycle_start = visited_pos[cursor]
    simple_back = back_edges[cycle_start:]
    if not simple_back:
        return None
    return tuple(reversed(simple_back))


def _canonicalize_cycle(cycle_edges: tuple[ExchangeEdge, ...]) -> tuple[ExchangeEdge, ...]:
    best_idx = min(
        range(len(cycle_edges)),
        key=lambda idx: (
            cycle_edges[idx].source,
            cycle_edges[idx].target,
            cycle_edges[idx].exchange,
        ),
    )
    return cycle_edges[best_idx:] + cycle_edges[:best_idx]


def build_sample_market(
    *,
    profitable: bool = True,
    taker_fee_bps: float = 10.0,
) -> ArbitrageGraph:
    """Create a deterministic multi-asset graph for offline testing and demos."""
    graph = ArbitrageGraph(default_taker_fee_bps=taker_fee_bps)
    graph.add_pair("BTC", "USD", rate=60_000.0, exchange="exchange-a")
    graph.add_pair("ETH", "BTC", rate=0.05, exchange="exchange-b")
    eth_usd_rate = 3_060.0 if profitable else 3_002.0
    sol_eth_rate = 0.049 if profitable else 0.050
    graph.add_pair("ETH", "USD", rate=eth_usd_rate, exchange="exchange-c")
    graph.add_pair("SOL", "USD", rate=150.0, exchange="exchange-a")
    graph.add_pair("SOL", "ETH", rate=sol_eth_rate, exchange="exchange-b")
    return graph


def opportunities_to_dict(opportunities: list[ArbitrageOpportunity]) -> list[dict[str, Any]]:
    """Serialize detected arbitrage cycles into JSON-friendly dictionaries."""
    return [
        {
            "cycle": list(opp.cycle),
            "gross_multiplier": round(opp.gross_multiplier, 8),
            "net_multiplier": round(opp.net_multiplier, 8),
            "net_roi_pct": round(opp.net_roi * 100.0, 6),
            "net_roi_bps": round(opp.net_roi_bps, 4),
            "total_weight": round(opp.total_weight, 8),
            "legs": [
                {
                    "from": e.source,
                    "to": e.target,
                    "pair": e.pair,
                    "exchange": e.exchange,
                    "rate": e.rate,
                    "taker_fee_bps": round(e.taker_fee * 10_000.0, 4),
                }
                for e in opp.edges
            ],
        }
        for opp in opportunities
    ]
