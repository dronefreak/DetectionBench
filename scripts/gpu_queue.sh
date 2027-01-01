#!/usr/bin/env bash
# Shared training queue: every free GPU takes the next job from the list.
#   bash gpu_queue.sh prep      download and convert the data (no GPU needed)
#   bash gpu_queue.sh run 0     keep GPU 0 busy until the list is empty
#   bash gpu_queue.sh status    show what is done, running and waiting
#   bash gpu_queue.sh fixrdd    get the corrected RDD2022 labels and release its jobs
# Stopped or crashed? Start the same "run" again: it resumes the unfinished job.
# Words in $CMD, $N_* and $C_* are split on purpose.
# shellcheck disable=SC1010,SC1091,SC2046,SC2086,SC2155,SC2206
set -uo pipefail
REPO=${REPO:-$HOME/projects/DetectionBench}
DATA=${DATA:-$HOME/datasets}
OUT=${OUT:-experiments}
DEADLINE=${DEADLINE:-2099-01-01} # no time limit by default
POLL=${POLL:-60}
Q=${Q:-$REPO/experiments/queue}

# output folder                     | hours | data             | command
JOBS='
doclaynet_1024/rfdetr-medium        | 33  | doclaynet/coco    | doclaynet_rfdetr
doclaynet_1024/yolo26m              | 19  | doclaynet/yolo    | yolo epochs=25 patience=10 batch_size=8 imgsz=1024 +extra_args.fliplr=0.0
doclaynet_1024/yolo26s              | 13  | doclaynet/yolo    | yolo epochs=25 patience=10 batch_size=16 imgsz=1024 +extra_args.fliplr=0.0
seadronessee_1024/rfdetr-large      | 13  | seadronessee/coco | rfdetr 1024 valid epochs=40 early_stopping_patience=12 batch_size=6 grad_accum_steps=3
rdd2022_sgd/yolo26m                 | 6.5 | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
gwhd_1024/rfdetr-large              | 4.5 | gwhd/coco         | rfdetr 1024 test epochs=30 early_stopping_patience=10 batch_size=6 grad_accum_steps=3
kitti_sgd/yolo26m                   | 5.5 | kitti/yolo        | yolo epochs=60 patience=20 batch_size=6 imgsz=1280
kitti_1024/rfdetr-large             | 7   | kitti/coco        | rfdetr 1024 valid epochs=40 early_stopping_patience=12 batch_size=6 grad_accum_steps=3
seadronessee_1280/yolo26m           | 10.5 | seadronessee/yolo | yolo epochs=60 patience=20 batch_size=6 imgsz=1280
rdd2022_sgd/yolov8m                 | 5.5 | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
rdd2022_sgd/yolo26s                 | 4.5 | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
gwhd_1024/yolo26m                   | 3.5 | gwhd/yolo         | yolo epochs=60 patience=20 batch_size=8 imgsz=1024
rdd2022_sgd/yolov8s                 | 4   | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
rdd2022_sgd/yolov8n                 | 4   | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
exdark_704/rfdetr-large             | 2.5 | exdark/coco       | rfdetr 704 test epochs=20 early_stopping_patience=8 batch_size=8 grad_accum_steps=2
rdd2022_704/rfdetr-large            | 13  | rdd2022/coco      | rfdetr 704 test epochs=24 early_stopping_patience=8 batch_size=8 grad_accum_steps=2
rdd2022_sgd/yolo11n                 | 4   | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
rdd2022_sgd/yolo26n                 | 4   | rdd2022/yolo      | yolo epochs=50 patience=10 batch_size=16 imgsz=640
rdd2022_fixed/yolo11x               | 10.5 | rdd2022/yolo     | yolo epochs=50 patience=10 batch_size=16 imgsz=640
rdd2022_fixed/rfdetr-medium         | 11.5 | rdd2022/coco     | rfdetr 576 test epochs=30 early_stopping_patience=8 batch_size=8 grad_accum_steps=3
rdd2022_fixed/rfdetr-small          | 9.5 | rdd2022/coco      | rfdetr 512 test epochs=30 early_stopping_patience=8 batch_size=8 grad_accum_steps=3
rdd2022_fixed/rfdetr-nano           | 6   | rdd2022/coco      | rfdetr 384 test epochs=30 early_stopping_patience=8 batch_size=8 grad_accum_steps=3
visdrone_1024/rfdetr-medium         | 11  | visdrone/coco     | rfdetr 1024 test epochs=50 early_stopping_patience=15 batch_size=6 grad_accum_steps=4
kitti_sgd/yolo26s                   | 4   | kitti/yolo        | yolo epochs=60 patience=20 batch_size=6 imgsz=1280
kitti_sgd/yolov8m                   | 5   | kitti/yolo        | yolo epochs=60 patience=20 batch_size=6 imgsz=1280
'

# ---------- training ----------
targs() { # epochs=5 +extra_args.x=1 -> training.epochs=5 +training.extra_args.x=1
	local a
	for a in "$@"; do case $a in +*) echo "+training.${a#+}" ;; *) echo "training.$a" ;; esac done
}
yolo() { # job args...
	local o=$OUT/$1 m=${1##*/} ds=${DS%/*} y resume=()
	shift
	y=$DATA/$ds/yolo.yaml
	[ "$ds" = doclaynet ] && y=$DATA/doclaynet/yolo/data.yaml
	[ -f "$o/$m/weights/last.pt" ] && resume=(training.resume=true)
	detectionbench-train dataset=$ds model.name=$m training.dataset_yaml="$y" \
		training.output_dir=$o evaluation.output_dir=$o/evaluation \
		training.optimizer=SGD training.learning_rate=0.01 training.workers=8 \
		$(targs "$@") ${YOLO_EXTRA:-} "${resume[@]}"
}
rfdetr() { # job resolution split args...
	local o=$OUT/$1 m=${1##*/} ds=${DS%/*} res=$2 split=$3 resume=()
	shift 3
	[ -f "$o/last.ckpt" ] && resume=(training.resume=$o/last.ckpt)
	detectionbench-train --config-name rfdetr dataset=$ds model.name=$m model.resolution=$res \
		training.dataset_dir="$DATA/$ds/coco" training.output_dir=$o \
		training.warmup_epochs=1.0 training.checkpoint_interval=1000 training.workers=8 \
		$(targs "$@") ${RFDETR_EXTRA:-} "${resume[@]}" &&
		detectionbench-evaluate --model $m --dataset $ds --dataset-dir "$DATA/$ds/coco" --split $split \
			--checkpoint $o/checkpoint_best_total.pth --output-dir $o/evaluation
}
doclaynet_rfdetr() { # no mirrored pages, and no page-size masks while scoring
	local o=$OUT/$1 m=${1##*/} resume=()
	[ -f "$o/last.ckpt" ] && resume=(training.resume=$o/last.ckpt)
	python -c "
from rfdetr.datasets.aug_configs import AUG_CONFIG
AUG_CONFIG['HorizontalFlip']['p'] = 0.0
from detectionbench.scripts.train_rfdetr import main; main()" \
		--config-name rfdetr dataset=doclaynet model.name=$m model.resolution=1024 \
		training.dataset_dir="$DATA/doclaynet/coco" training.output_dir=$o \
		training.epochs=15 training.early_stopping_patience=5 training.warmup_epochs=0.5 \
		training.batch_size=6 training.grad_accum_steps=3 training.checkpoint_interval=1000 training.workers=4 \
		${RFDETR_EXTRA:-} "${resume[@]}" &&
		python -c "
import supervision.dataset.formats.coco as c
f = c.coco_annotations_to_detections
c.coco_annotations_to_detections = lambda *a, **k: f(*a, **{**k, 'with_masks': False})
from detectionbench.scripts.evaluate import main; main()" \
			--model $m --dataset doclaynet --dataset-dir "$DATA/doclaynet/coco" \
			--checkpoint $o/checkpoint_best_total.pth --output-dir $o/evaluation
}

# ---------- queue ----------
trim() {
	local s=$1
	s=${s#"${s%%[![:space:]]*}"}
	echo "${s%"${s##*[![:space:]]}"}"
}
id() { echo "${1//\//__}"; }
state() { # job -> done | failed | running | interrupted | by-hand | waiting
	local s=$Q/$(id "$1")
	if [ -f "$s.done" ]; then
		echo done
	elif [ -f "$s.failed" ]; then
		echo failed
	elif [ -f "$s.pid" ]; then
		kill -0 "$(cat "$s.pid")" 2>/dev/null && echo running || echo interrupted
	elif [ -d "$OUT/$1" ]; then
		echo by-hand
	else echo waiting; fi
}
pick() { # sets JOB DS CMD; returns 1 = nothing now but data is still coming, 2 = nothing left
	local job hours ds cmd st left=2
	while IFS='|' read -r job hours ds cmd; do
		job=$(trim "$job")
		[ -n "$job" ] || continue
		hours=$(trim "$hours")
		ds=$(trim "$ds")
		st=$(state "$job")
		[ $st = waiting ] || [ $st = interrupted ] || continue
		if [ $st = waiting ] && [ "$(awk "BEGIN{print int($(date +%s)+$hours*3600)}")" -gt "$(date -d "$DEADLINE" +%s)" ]; then continue; fi
		if [ ! -f "$DATA/$ds.ready" ]; then
			left=1
			continue
		fi
		JOB=$job DS=$ds CMD=$(trim "$cmd")
		echo $$ >"$Q/$(id "$job").pid"
		return 0
	done <<<"$JOBS"
	return $left
}
gpu_free() { # free in 3 checks in a row, so a gap between training and scoring does not count
	local i
	for i in 1 2 3; do
		[ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ] || return 1
		[ $i = 3 ] || sleep "$POLL"
	done
}
run() {
	local gpu=$1 rc s try told=''
	export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
	exec 9>"$Q/gpu$gpu.lock"
	flock -n 9 || {
		echo "$(date '+%a %H:%M') GPU $gpu already has a queue running, this one takes over when it ends"
		flock 9
	}
	grep -lsx parked "$Q"/*.failed | xargs -r rm -f # extras that fixrdd moved to the end
	echo "$(date '+%a %H:%M') GPU $gpu: checking that it is free, the first job starts in about $((2 * POLL / 60)) min"
	while :; do
		until gpu_free "$gpu"; do
			[ "$told" = busy ] || echo "$(date '+%a %H:%M') GPU $gpu is busy, waiting for it to finish"
			told=busy
			sleep "$POLL"
		done
		exec 8>"$Q/pick.lock"
		flock 8
		pick
		rc=$?
		exec 8>&-
		if [ $rc = 2 ]; then
			echo "$(date '+%a %H:%M') nothing left that fits before $DEADLINE"
			return
		fi
		if [ $rc = 1 ]; then
			[ "$told" = data ] || echo "$(date '+%a %H:%M') GPU $gpu is free, waiting for data (is 'prep' running?)"
			told=data
			sleep "$POLL"
			continue
		fi
		told=''
		s=$Q/$(id "$JOB")
		for try in 1 2; do
			echo "$(date '+%a %H:%M') GPU $gpu: $JOB (try $try)" | tee -a "$Q/history.txt"
			# shellcheck disable=SC2086
			set -- $CMD
			"$1" "$JOB" "${@:2}" 2>&1 | tee -a "$s.log" && {
				touch "$s.done"
				break
			}
			compgen -G "$OUT/$JOB/last.ckpt" >/dev/null || compgen -G "$OUT/$JOB/*/weights/last.pt" >/dev/null || break
			sleep "$POLL"
		done
		[ -f "$s.done" ] || touch "$s.failed"
		echo "$(date '+%a %H:%M') GPU $gpu: $JOB $(state "$JOB")" | tee -a "$Q/history.txt"
	done
}
status() {
	local job hours ds cmd m
	while IFS='|' read -r job hours ds cmd; do
		job=$(trim "$job")
		[ -n "$job" ] || continue
		ds=$(trim "$ds")
		m=''
		[ -f "$OUT/$job/evaluation/metrics.json" ] && m=$(python -c "
import json,sys; d=json.load(open(sys.argv[1])); print('mAP50-95 %.2f' % (100*d.get('mAP50_95', d.get('map50_95'))))" "$OUT/$job/evaluation/metrics.json")
		[ -f "$DATA/$ds.ready" ] || [ -n "$m" ] || m='data not ready'
		printf '%-32s %-12s %5s h  %s\n' "$job" "$(state "$job")" "$(trim "$hours")" "$m"
	done <<<"$JOBS"
}

# ---------- data ----------
hfget() { # dataset folder
	until { [ -d "$2/.git" ] || git clone -q -n --depth 1 https://huggingface.co/datasets/dronefreak/$1 "$2"; } &&
		{ [ -f "$2/.git/index" ] || {
			rm -f "$2/.git/index.lock"
			GIT_LFS_SKIP_SMUDGE=1 git -C "$2" checkout -q -f HEAD
		}; } &&
		git -C "$2" lfs install --local >/dev/null && git -C "$2" lfs pull --include "data/**" &&
		git -C "$2" checkout -q -- data; do
		echo "interrupted, retrying in 60 s"
		sleep 60
	done
}
count() { # folder split:count... -> true if every split has that many images and labels
	local d=$1 x s n i l ok=0
	shift
	for x in "$@"; do
		s=${x%:*} n=${x#*:}
		i=$(find "$d" -path "*/$s/*" \( -name '*.jpg' -o -name '*.png' \) -size +1k 2>/dev/null | wc -l)
		l=$(find "$d" -path "*/$s/*" -name '*.txt' 2>/dev/null | wc -l)
		echo "  $s: $i images, $l labels (expected $n)"
		[ "$i" = "$n" ] && [ "$l" = "$n" ] || ok=1
	done
	return $ok
}
coco_count() { # folder split:count...
	local d=$1 x
	shift
	for x in "$@"; do
		[ "$(find "$d/${x%:*}" \( -name '*.jpg' -o -name '*.png' \) 2>/dev/null | wc -l)" = "${x#*:}" ] &&
			[ -s "$d/${x%:*}/_annotations.coco.json" ] || return 1
	done
}
get() { # folder hf-name split:count...
	local d=$DATA/$1 ds=$1 repo=$2
	shift 2
	echo "== $ds"
	mkdir -p "$d"
	count "$d/hf/data" "$@" || {
		echo "  downloading"
		hfget "$repo" "$d/hf"
		count "$d/hf/data" "$@"
	} ||
		{
			echo "  COUNTS ARE WRONG, $ds jobs will not start"
			return 1
		}
	{
		echo "path: $d/hf/data"
		grep -v '^path:' "$d/hf/data/data.yaml" | sed 's|\.\./||'
	} >"$d/yolo.yaml"
	touch "$d/yolo.ready"
}
coco() { # folder split:count... (image names as COCO splits)
	local d=$DATA/$1 ds=$1
	shift
	[ -f "$d/yolo.ready" ] || return 1
	coco_count "$d/coco" "$@" || {
		echo "== $ds: converting to COCO"
		detectionbench-convert-yolo-to-coco --input-dir "$d/hf/data" --dataset-yaml "$d/yolo.yaml" \
			--output-dir "$d/coco" --hardlink-images >"$Q/convert_$ds.log" 2>&1
	}
	if coco_count "$d/coco" "$@"; then
		touch "$d/coco.ready"
		echo "  $ds COCO ready"
	else
		echo "  $ds COCO IS INCOMPLETE, see $Q/convert_$ds.log"
		return 1
	fi
}
prep() {
	local d=$DATA/doclaynet
	get rdd2022 RDD2022 ${N_RDD:-train:26869 valid:5758 test:5758}
	get seadronessee SeaDronesSee ${N_SDS:-train:8930 val:1547}
	coco seadronessee ${C_SDS:-train:8930 valid:1547}
	coco_count "$DATA/visdrone/coco" ${C_VIS:-train:6471 valid:548 test:1610} && touch "$DATA/visdrone/coco.ready" && echo "== visdrone COCO ready"
	coco_count "$d/coco" ${C_DLN:-train:69375 valid:6489 test:4999} && touch "$d/coco.ready" && echo "== doclaynet COCO ready"
	if ! count "$d/yolo" ${N_DLN:-train:69375 val:6489 test:4999}; then
		detectionbench-convert-coco-to-yolo --input-dir "$d/coco" --output-dir "$d/yolo" --hardlink-images >"$Q/convert_doclaynet.log" 2>&1
	fi
	count "$d/yolo" ${N_DLN:-train:69375 val:6489 test:4999} && touch "$d/yolo.ready" && echo "== doclaynet YOLO ready"
	get kitti KITTI ${N_KIT:-train:3712 valid:3769} && coco kitti ${C_KIT:-train:3712 valid:3769}
	get gwhd GWHD ${N_GWH:-train:3657 val:1476 test:1382} && coco gwhd ${C_GWH:-train:3657 valid:1476 test:1382}
	get exdark ExDark ${N_EXD:-train:5874 valid:736 test:734} && coco exdark ${C_EXD:-train:5874 valid:736 test:734}
	coco rdd2022 ${C_RDD:-train:26869 valid:5758 test:5758}
	echo "prep finished"
}

fixrdd() { # labels from before 2027-01-01 had "other corruption" in the pothole class
	local d=$DATA/rdd2022 n j
	rm -f "$d"/*.ready
	until git -C "$d/hf" fetch -q --depth 1 origin main && git -C "$d/hf" checkout -q FETCH_HEAD -- data/labels; do
		echo "interrupted, retrying in 60 s"
		sleep 60
	done
	n=$(find "$d/hf/data/labels" -name '*.txt' -exec grep -h '^3 ' {} + | wc -l)
	echo "potholes: $n (expected 6544)"
	[ "$n" = ${N_POT:-6544} ] || {
		echo "WRONG COUNT, the RDD2022 jobs stay on hold"
		return 1
	}
	find "$d/hf/data" -name '*.cache' -delete
	rm -rf "$d/coco" # built from the old labels; its images are links to hf/
	for j in visdrone_1024/rfdetr-medium kitti_sgd/yolo26s kitti_sgd/yolov8m; do
		[ "$(state $j)" != waiting ] || echo parked >"$Q/$(id $j).failed"
	done
	get rdd2022 RDD2022 ${N_RDD:-train:26869 valid:5758 test:5758} && coco rdd2022 ${C_RDD:-train:26869 valid:5758 test:5758} &&
		echo "RDD2022 is fixed, its jobs are released"
}

cd "$REPO" && source .venv/bin/activate && unset PYTHONPATH && mkdir -p "$Q" || exit 1
case ${1:-} in
prep) prep ;;
run) run "${2:?give the GPU number}" ;;
status) status ;;
fixrdd) fixrdd ;;
*) sed -n 2,7p "$0" ;;
esac
