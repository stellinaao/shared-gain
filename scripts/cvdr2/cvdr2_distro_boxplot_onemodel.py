import pickle
import numpy as np
import matplotlib.pyplot as plt

from sg.models import ShuffledEncoder, Encoder, make_tre
from core.data import default_sessions, subject_ids, session_ids
from utils.paths import VARS_DIR, FIGURES_DIR
from core.viz import plot_grouped_boxes
from utils.colors import colors_region
from utils.viz_utils import save_fig

for subj_id in ["MR82", "MR83"]:
    print(subj_id)
    encoder = make_tre(Encoder, tr_type="dme")(
        subj_id,
        default_sessions[subj_id],
        norm=True,
        tv_keys=["response", "rewarded", "response_prev", "rewarded_prev", "strategy"],
        stepsize_s=0.5,
        add_interaction=True,
        add_svd=True,
        num_svd=200,
    )
    encoder.verify()

    pivots_groups = {
        regr: [f"{regr}_{i}" for i in range(encoder.num_bins)]
        for regr in np.concatenate((encoder.tv_keys, encoder.tv_names["interaction"]))
    }
    pivots_groups["svd"] = [f"svd_{i}" for i in range(encoder.num_svd)]

    cvr2s = {
        regr: {reg: [] for reg in encoder.regions} for regr in pivots_groups.keys()
    }

    dr2s = {regr: {reg: [] for reg in encoder.regions} for regr in pivots_groups.keys()}

    for sess_id in session_ids[np.where(subject_ids == subj_id)[0][0]]:
        print(f"> {sess_id}")
        try:
            se = ShuffledEncoder(
                subj_id,
                sess_id,
                enc_class=make_tre(Encoder, tr_type="dme"),
                tv_keys=[
                    "response",
                    "rewarded",
                    "response_prev",
                    "rewarded_prev",
                    "strategy",
                ],
                add_interaction=True,
                norm=True,
                add_svd=True,
                num_svd=200,
                stepsize_s=0.5,
            )

            enc = se.encoder_full
            assert enc.robs.shape[1] == sum(len(v) for v in enc.reg_idxs.values()), (
                "unit count mismatch"
            )

            se.get_cvr2_groups(pivots_groups=pivots_groups, n_iters=5)
            se.get_dr2_groups(pivots_groups=pivots_groups, n_iters=5)
        except ValueError as e:
            print(f"{subj_id} {sess_id} skipped: {e}")
            continue

        for reg in se.encoder_full.regions:
            for regr in pivots_groups.keys():
                cvr2s[regr][reg].append(
                    se.cvr2_unit[regr].mean(axis=0)[se.encoder_full.reg_idxs[reg]]
                )
                dr2s[regr][reg].append(
                    se.dr2_unit[regr].mean(axis=0)[se.encoder_full.reg_idxs[reg]]
                )

        fpath = VARS_DIR / "cv_d_r2" / "grouped" / "svd" / "one_model"
        fpath.mkdir(exist_ok=True, parents=True)
        with open(fpath / f"{subj_id}_cvr2s.pkl", "wb") as f:
            pickle.dump(cvr2s, f)
        with open(fpath / f"{subj_id}_dr2s.pkl", "wb") as f:
            pickle.dump(dr2s, f)

    fig, axes = plt.subplots(
        ncols=1, nrows=3, figsize=(16, 12), sharey=True, tight_layout=True
    )

    for i, tv_type in enumerate(["base_regressors", "interaction", "movement"]):
        metrics = cvr2s
        regressors_ = encoder.tv_names[tv_type]

        _, ax = plot_grouped_boxes(
            data={
                group: {
                    reg: np.concatenate(metrics[group][reg]) for reg in encoder.regions
                }
                for group in regressors_  # e.g., group is 'response' or 'response_rewarded'
            },
            colors=colors_region,
            ax=axes[i],
        )
        ax.legend(loc="upper right")
        ax.set_title("one model")

    fig.suptitle(rf"{subj_id}, cv $r^2$")
    save_fig(
        fig,
        FIGURES_DIR / "cv_d_r2" / "boxplot_comp" / "grouped" / "svd" / "one_model",
        f"{subj_id}_cvr2_comp.png",
    )

    fig, axes = plt.subplots(
        ncols=1, nrows=3, figsize=(16, 12), sharey=True, tight_layout=True
    )
    for i, tv_type in enumerate(["base_regressors", "interaction", "movement"]):
        metrics = dr2s
        regressors_ = encoder.tv_names[tv_type]

        _, ax = plot_grouped_boxes(
            data={
                group: {
                    reg: np.concatenate(metrics[group][reg]) for reg in encoder.regions
                }
                for group in regressors_
            },
            colors=colors_region,
            ax=axes[i],
        )
        ax.legend(loc="upper right")
        ax.set_title("one model")

    fig.suptitle(rf"{subj_id}, $\Delta r^2$")
    save_fig(
        fig,
        FIGURES_DIR / "cv_d_r2" / "boxplot_comp" / "grouped" / "svd" / "one_model",
        f"{subj_id}_dr2_comp.png",
    )
