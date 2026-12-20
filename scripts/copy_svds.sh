#!/bin/bash

remote="hodgkin.local"
remote_base="/home/stellina/data"
base_dir="/Users/stellina/Desktop/ChurchlandLab/data-np"

while IFS=$'\t' read -r subj sess; do

    echo "Processing $subj / $sess"

    cd "$base_dir/$subj/$sess" || {
        echo "ERROR: Cannot cd into $subj/$sess"
        continue
    }

    scp -r "${remote}:${remote_base}/${subj}/${sess}/DynamicForaging" .

    if [ $? -eq 0 ]; then
        echo "Successfully copied $subj/$sess"
    else
        echo "ERROR copying $subj/$sess"
    fi

done < <(python -c '
import numpy as np
from core.data import subject_ids, session_ids

for subj_id in ["MR82", "MR83"]:
    for sess_id in session_ids[np.where(subject_ids==subj_id)[0][0]]:
        print(f"{subj_id}\t{sess_id}")
')

cd "$base_dir"
echo "All sessions processed!"
