import numpy as np
import pickle
from utils.paths import VARS_DIR

from core.data import load_sess, subject_ids, session_ids
from sg.corr_utils import get_scorr, get_ncorr, plot_scorr_all, plot_ncorr_all

from joblib import Parallel, delayed


def fit(subj_id, sess_id):
    print(f"calculating for {subj_id}, {sess_id}")
    _, trial_data, psths, _, regions, _ = load_sess(
        subj_id=subj_id,
        sess_id=sess_id,
        tpre=0.5,
        tpost=1,
        binwidth_ms=25,
        alignment="choice",
        thresh=1,
    )

    scorr = get_scorr(psths, regions)
    ncorr = get_ncorr(psths, regions, trial_data)

    corr_dict = {
        "subj_id": subj_id,
        "sess_id": sess_id,
        "scorr": scorr,
        "ncorr": ncorr,
    }

    # save
    save_path = VARS_DIR / "corr" / subj_id / sess_id / "sncorr.pkl"

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(corr_dict, f)

    plot_scorr_all(scorr, regions, subj_id, sess_id, vmax=1, do_save=True)
    plot_ncorr_all(ncorr, regions, subj_id, sess_id, vmax=0.2, do_save=True)


jobs = [
    (subj_id, sess_id)
    for subj_id in ["MR82", "MR83"]
    for sess_id in session_ids[np.where(subject_ids == subj_id)[0][0]]
]

Parallel(n_jobs=8)(delayed(fit)(subj_id, sess_id) for subj_id, sess_id in jobs)
