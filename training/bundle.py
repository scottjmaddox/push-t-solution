"""Combine the trained models into one standalone inference file per fit."""

from training.consistency import destination
from training.dynamics import CONFIGS
from training.proposal_data import save
from training.settings import BASE, ROOT, TRAINING, WORK, load


def export(fit):
    worlds = []
    for t in TRAINING:
        state = load(ROOT / "outcomes" / f"world-roll-{t}-200.pt")
        refit = load(WORK / f"refit-{t}" / "model-10-50.pt")
        for key, v in refit["state"].items():
            assert "dynamics." + key in state["net"]
            state["net"]["dynamics." + key] = v
        worlds.append(state)
    evaluators = []
    for role in CONFIGS:
        items = [load(WORK / f"judge-{role}-{t}.pt") for t in TRAINING]
        assert all(d["config"] == items[0]["config"] for d in items)
        evaluators.append(
            {"config": items[0]["config"], "states": [d["state"] for d in items]}
        )
    visual = load(destination(fit))
    flow = load(WORK / f"flow-{fit}.pt")
    assert flow["fit"] == visual["metrics"]["fit"] == fit
    path = BASE / f"controller-{fit}.pt"
    save(
        {
            "format": "push-t-1",
            "worlds": worlds,
            "evaluators": evaluators,
            "proposer": TRAINING.index(fit),
            "agreement": visual["state"],
            "flow": flow["model"],
        },
        path,
    )
    print("Wrote", path)


if __name__ == "__main__":
    for fit in TRAINING:
        export(fit)
