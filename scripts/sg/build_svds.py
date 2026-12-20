"""
build_svds.py

Build video SVDs for one session.

Author: Stellina X. Ao
Created: 2025-03-26 # again, definitely created before, but lost the record
Last Modified: 2026-03-26
Python Version: 3.11.14
"""

import numpy as np
from sg.svds import build_video_svd_data
from core.data import subject_ids, session_ids

# build_video_svd_data(subj_id="MM012", sess_idx=5)
for subj_id in ["MR82", "MR83"]:
    for sess_id in session_ids[np.where(subject_ids == subj_id)[0][0]]:
        build_video_svd_data(subj_id=subj_id, sess_id=sess_id)
