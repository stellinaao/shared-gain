import numpy as np
from sg.svds import build_video_svd_data
from core.data import subject_ids, session_ids

for subj_id in ["MR94", "MR95"]:
    for sess_id in session_ids[np.where(subject_ids == subj_id)[0][0]]:
        build_video_svd_data(subj_id=subj_id, sess_id=sess_id)
