"""Audit status of the experiments behind a forecast, read from research/audits/<ID>.json at forecast time."""
import json

from apex import ROOT

NONE = "no audit record"


def status(exp_id):
    try:
        return json.loads((ROOT / "research" / "audits" / f"{exp_id}.json").read_text())["status"]
    except (OSError, KeyError, ValueError):
        return NONE


def label(exp_ids):
    return {i: status(i) for i in exp_ids}


def text(exp_ids):
    return ", ".join(f"{i} {status(i)}" for i in exp_ids)
