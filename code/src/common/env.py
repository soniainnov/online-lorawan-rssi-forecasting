"""Environment logging (reproducibility rule)."""
import importlib
import platform
import sys


def environment(packages=("numpy", "pandas", "sklearn", "yaml", "river", "torch", "statsmodels")):
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in packages:
        try:
            env[p] = importlib.import_module(p).__version__
        except Exception:  # not installed or no __version__
            env[p] = None
    return env
