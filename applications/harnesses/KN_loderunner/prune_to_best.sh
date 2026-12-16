#!/bin/bash
# Delete every checkpoint of a FINISHED, EVALUATED study except the one its
# test results came from. Run from the rundir (runs/) or from the KN_loderunner
# dir that holds runs/. DRY RUN unless -a.
#
# "Best" = the checkpoint eval_dense_latetime_9band.py scored the test set with
# (signature.ckpt in study_<N>/dense_latetime_eval_9band/eval_meta.json): the
# --sweep_epochs pick on validation RMSE, i.e. the one behind the reported
# numbers. The trainer's val-loss copy study<N>_modelState_best.pth (and its
# .epoch marker) can be a different epoch and is deleted too.
#
# In each study_<N> dir, every study<N>_modelState_epochNNNN.pth is deleted
# EXCEPT the eval's checkpoint and any epochs given with -k. A study is SKIPPED
# (nothing deleted) when:
#   - it has no eval_meta.json, or one without a checkpoint (U-Net studies),
#   - the eval's checkpoint is not in the study dir (moved / renamed),
#   - a ddp_s<N>_* job is still in squeue (training not finished).
# Val records, .out files and eval outputs are not touched. Other evals of the
# study (e.g. --exact_epoch runs) lose their checkpoints: keep them with -k.
#
#   bash ../prune_to_best.sh                         # dry run, every study_*
#   bash ../prune_to_best.sh study_232[0-9][0-9]     # dry run, 232 seeds
#   bash ../prune_to_best.sh -k "1000" study_23200   # also keep epoch 1000
#   bash ../prune_to_best.sh -a study_232[0-9][0-9]  # delete

set -uo pipefail

usage() {
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

APPLY=0
EXTRA=""
while getopts "ak:h" opt; do
    case "$opt" in
        a) APPLY=1 ;;
        k) EXTRA="$OPTARG" ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done
shift $((OPTIND - 1))

for e in $EXTRA; do
    if ! [[ "$e" =~ ^[0-9]+$ ]]; then
        echo "ERROR: -k needs epoch numbers, got '$e'" >&2
        exit 1
    fi
done

if [ $# -eq 0 ]; then
    if [ -d runs ] && ! ls -d study_* >/dev/null 2>&1; then
        cd runs || exit 1
    fi
    set -- study_*
fi

# Refuse a mistyped command line (options go before the study dirs).
for d in "$@"; do
    if [ ! -d "$d" ] || ! [[ "$(basename "${d%/}")" =~ ^study_[0-9]+$ ]]; then
        echo "ERROR: '$d' is not a study_<N> directory (options go before the" \
            "study dirs; -a takes no value). Nothing was changed." >&2
        exit 1
    fi
done

# Job names of everything still queued or running (empty without squeue).
queued=$(squeue -u "$USER" -h -o %j 2>/dev/null || true)

total_bytes=0
n_del_all=0
for d in "$@"; do
    d=${d%/}
    [[ "$(basename "$d")" =~ ^study_([0-9]+)$ ]]
    n=${BASH_REMATCH[1]}

    if grep -q "^ddp_s${n}_" <<< "$queued"; then
        echo "skip $d: a ddp_s${n}_* job is still queued / running"
        continue
    fi
    meta="$d/dense_latetime_eval_9band/eval_meta.json"
    if [ ! -f "$meta" ]; then
        echo "skip $d: no $meta (not evaluated)"
        continue
    fi
    ckpt=$(grep -o '"ckpt": *"[^"]*"' "$meta" | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
    if [ -z "$ckpt" ]; then
        echo "skip $d: no checkpoint in $meta"
        continue
    fi
    base=$(basename "$ckpt")
    if ! [[ "$base" =~ ^study${n}_modelState_epoch([0-9]{4})\.pth$ ]]; then
        echo "skip $d: eval checkpoint '$base' is not a per-epoch file of study $n"
        continue
    fi
    best=$((10#${BASH_REMATCH[1]}))
    if [ ! -f "$d/$base" ]; then
        echo "skip $d: eval checkpoint $base is not in $d"
        continue
    fi
    protect=" ${best} ${EXTRA} "

    n_del=0
    n_kept=0
    bytes=0
    for f in "$d"/study${n}_modelState_epoch[0-9][0-9][0-9][0-9].pth \
             "$d"/study${n}_modelState_best.pth \
             "$d"/study${n}_modelState_best.pth.epoch; do
        [ -e "$f" ] || continue
        if [[ "$f" =~ _epoch([0-9]{4})\.pth$ ]] \
            && [[ "$protect" == *" $((10#${BASH_REMATCH[1]})) "* ]]; then
            n_kept=$((n_kept + 1))
            continue
        fi
        bytes=$((bytes + $(stat -c %s "$f")))
        n_del=$((n_del + 1))
        if [ "$APPLY" = 1 ]; then
            rm -f "$f"
        fi
    done

    total_bytes=$((total_bytes + bytes))
    n_del_all=$((n_del_all + n_del))
    verb=$([ "$APPLY" = 1 ] && echo "deleted" || echo "would delete")
    echo "$d: eval epoch ${best}${EXTRA:+, -k [${EXTRA}]} -> ${verb} ${n_del}" \
        "($((bytes / 1000000000)) GB), kept ${n_kept}"
done

if [ "$APPLY" = 1 ]; then
    echo "Deleted ${n_del_all} files, freed $((total_bytes / 1000000000)) GB"
else
    echo "Would delete ${n_del_all} files, $((total_bytes / 1000000000)) GB" \
        "(dry run; add -a to delete)"
fi
