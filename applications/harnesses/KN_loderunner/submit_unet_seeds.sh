#!/bin/bash
# Submit the U-Net baseline seed replicas: study <config><SS> = seed SS, one GPU
# job each. unet_baseline_9band.py trains, selects on val, calibrates and scores
# the test set itself (no eval_dense_latetime_9band.py step), writing
# runs/study_<config><SS>/dense_latetime_eval_9band/ for plot_seed_configs.py.
#
# DATASET picks the population and the config number:
#   10000         (default) config 910: the 10000 sets, kn_rubin_ztf_* lists;
#   500Mpc_25000  config 911: the 20-500 Mpc, 25000-object sets and their
#                 kn_lsst_500Mpc_25000_* split (the 223/224, 228-231 population).
# The U-Net has no resume, so a job that hits TIME loses the run: the 25000 set
# is 2.5x the objects per epoch, hence its longer default.
#
# Skips a replica whose output already exists (FORCE=1 re-runs it).
#
# Run from the KN_loderunner dir (runs/ is created there):
#   bash submit_unet_seeds.sh                          # 91000-91004
#   bash submit_unet_seeds.sh 5 6 7                    # extra seeds
#   DATASET=500Mpc_25000 bash submit_unet_seeds.sh     # 91100-91104
#   DRY_RUN=1 DATASET=500Mpc_25000 bash submit_unet_seeds.sh
# Env overrides: DATASET, CONDA_ENV (yoke311), TIME (4:00:00; 10:00:00 for
# 500Mpc_25000), DATA_DIR, FILELIST_DIR, ACCOUNT, PARTITION, FORCE, DRY_RUN.

set -euo pipefail

DATASET="${DATASET:-10000}"
CONDA_ENV="${CONDA_ENV:-yoke311}"
DATA_DIR="${DATA_DIR:-/net/sescratch1/exempt/artimis/atoivonen/data/KN_lightcurves}"
FILELIST_DIR="${FILELIST_DIR:-/net/sescratch1/exempt/artimis/atoivonen/filelists}"
ACCOUNT="${ACCOUNT:-y27_artimis_fmod_g}"
PARTITION="${PARTITION:-standard}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"
SEEDS=("$@")
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2 3 4)

case "$DATASET" in
    10000)
        # The script's defaults are the 10000 sets.
        CONFIG=910
        DATA_ARGS=""
        TIME="${TIME:-4:00:00}"
        ;;
    500Mpc_25000)
        CONFIG=911
        sets="${DATA_DIR}/rubin_lsst_ztf%s_${DATASET}_dataset_same_seed/lc_*.npz"
        lists="${FILELIST_DIR}/kn_lsst_${DATASET}"
        # Single-quoted so the job shell passes the globs through unexpanded.
        DATA_ARGS="--realistic_glob '$(printf "$sets" "")'"
        DATA_ARGS="${DATA_ARGS} --dense_glob '$(printf "$sets" _dense)'"
        DATA_ARGS="${DATA_ARGS} --uniform_glob '$(printf "$sets" _uniform)'"
        DATA_ARGS="${DATA_ARGS} --train_filelist ${lists}_train.txt"
        DATA_ARGS="${DATA_ARGS} --val_filelist ${lists}_val.txt"
        DATA_ARGS="${DATA_ARGS} --test_filelist ${lists}_test.txt"
        TIME="${TIME:-10:00:00}"
        ;;
    *)
        echo "ERROR: unknown DATASET '$DATASET' (10000 or 500Mpc_25000)." >&2
        exit 1
        ;;
esac

for f in unet_baseline_9band.py baseline_extrapolate_9band.py calibrate_intervals.py; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not in $(pwd); run from the KN_loderunner dir." >&2
        exit 1
    fi
done

n_sub=0
for s in "${SEEDS[@]}"; do
    study=$(printf "%d%02d" "$CONFIG" "$s")
    if [ "$FORCE" != 1 ] && \
       [ -f "runs/study_${study}/dense_latetime_eval_9band/eval_meta.json" ]; then
        echo "skip ${study}: output exists (FORCE=1 to re-run)"
        continue
    fi
    cmd="unet_baseline_9band.py --study ${study} --seed ${s} ${DATA_ARGS}"
    if [ "$DRY_RUN" = 1 ]; then
        echo "would submit ${study}: python -u ${cmd}"
        n_sub=$((n_sub + 1))
        continue
    fi
    sbatch --job-name="unet_${study}" --account="$ACCOUNT" --partition="$PARTITION" \
        --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=16 \
        --mem-per-gpu=50G --time="$TIME" --exclude=se024 \
        --output="unet_${study}_%j.out" <<EOF
#!/bin/bash
# Same clean conda activation as training_slurm.tmpl.
module load miniforge/26.9.4
eval "\$(conda shell.bash hook)"
for _ in 1 2 3 4 5 6 7 8; do
    [ "\${CONDA_SHLVL:-0}" -gt 0 ] || break
    conda deactivate
done
conda activate ${CONDA_ENV}
"\$CONDA_PREFIX/bin/python" -u ${cmd}
EOF
    n_sub=$((n_sub + 1))
done
echo "${n_sub} of ${#SEEDS[@]} U-Net replicas (config ${CONFIG}, ${DATASET}) submitted$([ "$DRY_RUN" = 1 ] && echo ' (dry run)')"
