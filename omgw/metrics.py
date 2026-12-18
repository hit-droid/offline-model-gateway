"""Tiny Prometheus-compatible metrics registry (counters, gauges, histograms)."""

from __future__ import annotations

import threading

DEFAULT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

_LABEL_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n"}


def _escape(value: str) -> str:
    out = value
    for src, dst in _LABEL_ESCAPES.items():
        out = out.replace(src, dst)
    return out


class Metrics:
    """Thread-safe metric storage with a Prometheus text exposition renderer."""

    def __init__(self, buckets: tuple[float, ...] = DEFAULT_BUCKETS):
        self._lock = threading.Lock()
        self._buckets = tuple(buckets)
        self._counters: dict[tuple, float] = {}
        self._gauges: dict[tuple, float] = {}
        self._hists: dict[tuple, dict] = {}

    @staticmethod
    def _labels(labels: dict | None) -> tuple:
        return tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))

    def inc(self, name: str, labels: dict | None = None, amount: float = 1.0) -> None:
        key = (name, self._labels(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def set(self, name: str, value: float, labels: dict | None = None) -> None:
        key = (name, self._labels(labels))
        with self._lock:
            self._gauges[key] = float(value)

    def observe(self, name: str, value: float, labels: dict | None = None) -> None:
        key = (name, self._labels(labels))
        with self._lock:
            h = self._hists.get(key)
            if h is None:
                h = {"buckets": [0] * len(self._buckets), "sum": 0.0, "count": 0}
                self._hists[key] = h
            h["sum"] += value
            h["count"] += 1
            for i, bound in enumerate(self._buckets):
                if value <= bound:
                    h["buckets"][i] += 1

    def counter_value(self, name: str, labels: dict | None = None) -> float:
        with self._lock:
            return self._counters.get((name, self._labels(labels)), 0.0)

    @staticmethod
    def _fmt_labels(pairs: tuple, extra: tuple | None = None) -> str:
        all_pairs = list(pairs) + list(extra or ())
        if not all_pairs:
            return ""
        return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in all_pairs) + "}"

    @staticmethod
    def _fmt_num(v: float) -> str:
        if float(v).is_integer():
            return str(int(v))
        return repr(float(v))

    def render(self) -> str:
        """Return the metrics in Prometheus text exposition format (0.0.4)."""
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hists = {k: {"buckets": list(v["buckets"]), "sum": v["sum"], "count": v["count"]} for k, v in self._hists.items()}

        lines: list[str] = []

        by_name: dict[str, list[tuple[tuple, float]]] = {}
        for (name, labels), value in counters.items():
            by_name.setdefault(name, []).append((labels, value))
        for name in sorted(by_name):
            lines.append(f"# TYPE {name} counter")
            for labels, value in sorted(by_name[name]):
                lines.append(f"{name}{self._fmt_labels(labels)} {self._fmt_num(value)}")

        by_name = {}
        for (name, labels), value in gauges.items():
            by_name.setdefault(name, []).append((labels, value))
        for name in sorted(by_name):
            lines.append(f"# TYPE {name} gauge")
            for labels, value in sorted(by_name[name]):
                lines.append(f"{name}{self._fmt_labels(labels)} {self._fmt_num(value)}")

        by_name = {}
        for (name, labels), h in hists.items():
            by_name.setdefault(name, []).append((labels, h))
        for name in sorted(by_name):
            lines.append(f"# TYPE {name} histogram")
            for labels, h in sorted(by_name[name]):
                for i, bound in enumerate(self._buckets):
                    lines.append(
                        f"{name}_bucket{self._fmt_labels(labels, (('le', self._fmt_num(bound)),))} {h['buckets'][i]}"
                    )
                total = h["count"]
                lines.append(f"{name}_bucket{self._fmt_labels(labels, (('le', '+Inf'),))} {total}")
                lines.append(f"{name}_sum{self._fmt_labels(labels)} {self._fmt_num(h['sum'])}")
                lines.append(f"{name}_count{self._fmt_labels(labels)} {total}")

        return "\n".join(lines) + ("\n" if lines else "")
