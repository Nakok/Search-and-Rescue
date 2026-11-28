"""Dump the effective training configuration to JSON (run in a clean environment by tests/test_central_config.py and, once, to
create the golden files from the code as it was BEFORE the central config existed):

    SAR_DETECTOR_CARD=tests/golden/card_for_golden.json python tests/golden/dump.py experiment > tests/golden/field_fleet3_card.json
"""
import dataclasses
import json
import sys


def stages():
    from ppo.curriculum import default_stages

    out = []
    for s in default_stages():
        d = {k: v for k, v in dataclasses.asdict(s).items() if k != "domain_rand"}
        d["domain_rand"] = dataclasses.asdict(s.domain_rand)
        out.append(d)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "experiment"
    if what == "experiment":
        from ppo.config import SAR_EXPERIMENTS

        json.dump(SAR_EXPERIMENTS["field_fleet3"], sys.stdout, indent=1, sort_keys=True, default=str)
    elif what == "stages":
        json.dump(stages(), sys.stdout, indent=1, sort_keys=True, default=str)
    elif what == "ppo":
        from ppo.config import SAR_EXPERIMENTS
        from ppo.train_sar import _cfg_to_ppo

        json.dump(dataclasses.asdict(_cfg_to_ppo(SAR_EXPERIMENTS["field_fleet3"])), sys.stdout, indent=1, sort_keys=True, default=str)
