import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.config import ROOT
from src.pipeline.columns import TARGETS
from src.training.data import feature_cols, kind, labelled, load_dataset
from src.training.models import make
from src.training.split import time_split

OUT = ROOT / "docs" / "figures" / "shap"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = labelled(load_dataset())
    feats = feature_cols(df)
    train, val, test = time_split(df)
    sample = test[feats].sample(min(2000, len(test)), random_state=0)
    for t in TARGETS:
        m = make("lgbm", kind(t)).fit(train[feats], train[f"target_{t}"])
        sv = shap.TreeExplainer(m).shap_values(sample)
        if isinstance(sv, list):  # classifier output differs between versions
            sv = sv[-1]
        for plot_type, suffix in (("dot", "summary"), ("bar", "bar")):
            shap.summary_plot(sv, sample, plot_type=plot_type, max_display=15, show=False)
            plt.title(f"SHAP ({suffix}): {t}")
            plt.tight_layout()
            plt.savefig(OUT / f"{t}_{suffix}.png", dpi=130)
            plt.close()
        print("saved SHAP plots for", t)


if __name__ == "__main__":
    main()
