"""Thin wrappers around `river` drift detectors, fed with the prequential absolute error of a forecaster.

make_detector(cfg) -> object with .update(value) -> bool (True when a drift is signalled).
cfg: {name: ADWIN | PageHinkley, params: {...}} passed to the river constructor.
ADWIN signals changes in both directions; PageHinkley is used with mode="up" (error increases only).
"""
from river import drift


class _Wrap:
    def __init__(self, det):
        self.det = det

    def update(self, value):
        self.det.update(float(value))
        return bool(self.det.drift_detected)


def make_detector(cfg):
    cls = {"ADWIN": drift.ADWIN, "PageHinkley": drift.PageHinkley}[cfg["name"]]
    return _Wrap(cls(**cfg.get("params", {})))
