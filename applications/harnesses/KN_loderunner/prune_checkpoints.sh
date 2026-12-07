#!/bin/bash
# Thin out the per-epoch checkpoints (~4.7 GB each for the full-scope ViT) that
# the training loop saves every epoch. Run from the rundir (runs/) or from the
# KN_loderunner dir that holds runs/. DRY RUN unless -a.
#
# In each study_<N> dir, every study<N>_modelState_epochNNNN.pth is deleted
# EXCEPT:
#   - the last KEEP_LAST epochs on disk (-l, default 2; the restart chain
#     resumes from the latest, so a study that is still training is safe),
#   - every KEEP_EVERY-th epoch (-e, default 10), so --sweep_epochs evals still
#     find their checkpoints: 10 covers 200:300:10 and 600:1000:20, 20 covers
#     1200:2000:40,
#   - before epoch SPARSE_BEFORE (-s, default off) only every SPARSE_EVERY-th
#     epoch (-E, default 100) instead. Nothing reads checkpoints from before the
#     eval sweep window (the loss curves come from the val CSVs), so set -s to
#     the sweep start: 1200 for 2000-ep runs, 600 for 1000, 200 for 300,
#   - the best val epoch (last "Best-so-far val epoch N" in the training .out),
#   - every epoch an eval scored ("...study<N>_modelState_epochNNNN" in
#     eval_<N>_*.out, looked up in the dir that holds runs/),
#   - any epochs given with -k.
# _best.pth, val records, .out files and eval outputs are not touched.
#
#   bash ../prune_checkpoints.sh                     # dry run, every study_*
#   bash ../prune_checkpoints.sh -e 20 study_225 study_22[567]0[0-4]
#   bash ../prune_checkpoints.sh -e 20 -s 1200 study_225   # 1/100 before 1200
#   bash ../prune_checkpoints.sh -k "95 145" study_136
#   bash ../prune_checkpoints.sh -a                  # delete

set -uo pipefail

usage() {
    sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

APPLY=0
KEEP_EVERY=10
KEEP_LAST=2
SPARSE_BEFORE=0
SPARSE_EVERY=100
EXTRA=""
while getopts "ae:l:s:E:k:h" opt; do
    case "$opt" in
        a) APPLY=1 ;;
        e) KEEP_EVERY="$OPTARG" ;;
        l) KEEP_LAST="$OPTARG" ;;
        s) SPARSE_BEFORE="$OPTARG" ;;
        E) SPARSE_EVERY="$OPTARG" ;;
        k) EXTRA="$OPTARG" ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done
shift $((OPTIND - 1))

for opt in "-e $KEEP_EVERY" "-l $KEEP_LAST" "-E $SPARSE_EVERY"; do
    if ! [[ "${opt#* }" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${opt%% *} needs a positive integer, got '${opt#* }'" >&2
        exit 1
    fi
done
if ! [[ "$SPARSE_BEFORE" =~ ^[0-9]+$ ]]; then
    echo "ERROR: -s needs a non-negative integer, got '$SPARSE_BEFORE'" >&2
    exit 1
fi

if [ $# -eq 0 ]; then
    if [ -d runs ] && ! ls -d study_* >/dev/null 2>&1; then
        cd runs || exit 1
    fi
    set -- study_*
fi

# Refuse a mistyped command line (e.g. "-a 20": -a takes no value, so getopts
# stops there and every later option would be read as a study dir).
for d in "$@"; do
    if [ ! -d "$d" ] || ! [[ "$(basename "${d%/}")" =~ ^study_[0-9]+$ ]]; then
        echo "ERROR: '$d' is not a study_<N> directory (options go before the" \
            "study dirs; -a takes no value). Nothing was changed." >&2
        exit 1
    fi
done

total_bytes=0
n_del_all=0
for d in "$@"; do
    d=${d%/}
    if [ ! -d "$d" ] || ! [[ "$(basename "$d")" =~ ^study_([0-9]+)$ ]]; then
        echo "skip $d: not a study_<N> directory"
        continue
    fi
    n=${BASH_REMATCH[1]}

    last=$(ls "$d" | sed -n "s/^study${n}_modelState_epoch\([0-9]\{4\}\)\.pth$/\1/p" \
        | sort | tail -1)
    if [ -z "$last" ]; then
        echo "$d: no per-epoch checkpoints"
        continue
    fi
    last=$((10#$last))

    best=$(cat "$d"/study${n}_epoch*.out 2>/dev/null \
        | grep -o "Best-so-far val epoch [0-9]*" | tail -1 | awk '{print $4}')
    # The eval .out files land in the dir that holds runs/.
    evals=$(cat "$(dirname "$d")"/../eval_${n}_*.out 2>/dev/null \
        | grep -o "study${n}_modelState_epoch[0-9]\{4\}" \
        | sed 's/.*epoch0*//' | sort -un | tr '\n' ' ')
    protect=" ${best} ${evals} ${EXTRA} "

    n_del=0
    n_kept=0
    bytes=0
    for f in "$d"/study${n}_modelState_epoch[0-9][0-9][0-9][0-9].pth; do
        [ -e "$f" ] || continue
        e=${f##*epoch}
        e=$((10#${e%.pth}))
        every=$KEEP_EVERY
        if [ "$e" -lt "$SPARSE_BEFORE" ]; then
            every=$SPARSE_EVERY
        fi
        if [ "$e" -gt $((last - KEEP_LAST)) ] || [ $((e % every)) -eq 0 ] \
            || [[ "$protect" == *" $e "* ]]; then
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
    rule="every ${KEEP_EVERY}, last ${KEEP_LAST}"
    if [ "$SPARSE_BEFORE" -gt 0 ]; then
        rule="${rule}, every ${SPARSE_EVERY} before ${SPARSE_BEFORE}"
    fi
    echo "$d: last ${last}, best ${best:-?}, evals [${evals% }], ${rule}" \
        "-> ${verb} ${n_del} ($((bytes / 1000000000)) GB), kept ${n_kept}"
done

if [ "$APPLY" = 1 ]; then
    echo "Deleted ${n_del_all} checkpoints, freed $((total_bytes / 1000000000)) GB"
else
    echo "Would delete ${n_del_all} checkpoints, $((total_bytes / 1000000000)) GB" \
        "(dry run; add -a to delete)"
fi
