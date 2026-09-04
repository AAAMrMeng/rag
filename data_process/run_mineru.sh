#!/usr/bin/env bash

set -Eeuo pipefail

kbase_dir=/data/zirui/Kbase
mineru_bin=/home/zirui/miniconda3/envs/mineru_new/bin/mineru
input_path="$kbase_dir/clean_pdfs"
output_path="$kbase_dir/md"
log_path=""
resume=true
clear_cache=false
pending_dir=""

usage() {
  cat <<'EOF'
Usage:
  bash run_mineru.sh [-p INPUT] [-o OUTPUT] [OPTIONS]

Options:
  -p, --path PATH       Input file or directory (default: <Kbase>/clean_pdfs)
  -o, --output PATH     Output directory (default: <Kbase>/md)
      --log FILE        Log file (default: <Kbase>/logs/mineru-TIMESTAMP.log)
      --no-resume       Ignore resume_cache and process every input
      --clear-cache     Clear this output directory's resume_cache first
  -h, --help            Show this help

The cache is stored at OUTPUT/.mineru_resume_cache.tsv. A cached input is
skipped only while its absolute path, byte size, and modification time match.

Examples:
  bash run_mineru.sh -p /path/to/pdfs -o /path/to/output
  bash run_mineru.sh -p /path/to/pdfs -o /path/to/output --clear-cache
EOF
}

while (( $# > 0 )); do
  case "$1" in
    -p|--path)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a path" >&2; exit 2; }
      input_path=$2
      shift 2
      ;;
    -o|--output)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a path" >&2; exit 2; }
      output_path=$2
      shift 2
      ;;
    --log)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a file" >&2; exit 2; }
      log_path=$2
      shift 2
      ;;
    --no-resume)
      resume=false
      shift
      ;;
    --clear-cache)
      clear_cache=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ $(id -un) != zirui ]]; then
  echo "ERROR: run this script as user zirui" >&2
  exit 1
fi

if [[ ! -x "$mineru_bin" ]]; then
  echo "ERROR: MinerU executable not found: $mineru_bin" >&2
  exit 1
fi

if [[ ! -e "$input_path" ]]; then
  echo "ERROR: input does not exist: $input_path" >&2
  exit 1
fi

mkdir -p "$output_path"
input_path=$(realpath "$input_path")
output_path=$(realpath "$output_path")
cache_path="$output_path/.mineru_resume_cache.tsv"

mapfile -t engine_pids < <(
  pgrep -u "$(id -u)" -f '^VLLM::EngineCore$' || true
)
if (( ${#engine_pids[@]} > 0 )); then
  echo "ERROR: an existing vLLM EngineCore was found:" >&2
  ps -o pid,ppid,stat,etime,rss,cmd \
    -p "$(IFS=,; echo "${engine_pids[*]}")" >&2
  exit 1
fi

if [[ "$clear_cache" == true ]]; then
  : > "$cache_path"
else
  touch "$cache_path"
fi

declare -A cached_signatures=()
while IFS=$'\t' read -r cached_path cached_size cached_mtime; do
  [[ -n "$cached_path" ]] || continue
  cached_signatures["$cached_path"]="$cached_size:$cached_mtime"
done < "$cache_path"

record_source() {
  local source_file=$1
  local source_size source_mtime cache_tmp
  source_size=$(stat -c '%s' "$source_file") || return 1
  source_mtime=$(stat -c '%Y' "$source_file") || return 1
  cache_tmp=$(mktemp "${cache_path}.XXXXXX") || return 1
  awk -F '\t' -v source="$source_file" '$1 != source' "$cache_path" \
    > "$cache_tmp" || { rm -f "$cache_tmp"; return 1; }
  printf '%s\t%s\t%s\n' \
    "$source_file" "$source_size" "$source_mtime" >> "$cache_tmp" \
    || { rm -f "$cache_tmp"; return 1; }
  mv "$cache_tmp" "$cache_path" \
    || { rm -f "$cache_tmp"; return 1; }
}

cleanup() {
  if [[ -n "$pending_dir" && -d "$pending_dir" ]]; then
    find "$pending_dir" -mindepth 1 -maxdepth 1 -type l -delete
    rmdir "$pending_dir" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

pending_dir=$(mktemp -d "/tmp/mineru-pending-${UID}.XXXXXX")
declare -A stem_to_source=()
total_count=0
skipped_count=0
pending_count=0

queue_source() {
  local source_file=$1
  local filename stem source_size source_mtime signature
  source_file=$(realpath "$source_file")
  filename=${source_file##*/}
  stem=${filename%.*}
  source_size=$(stat -c '%s' "$source_file")
  source_mtime=$(stat -c '%Y' "$source_file")
  signature="$source_size:$source_mtime"
  ((total_count += 1))

  if [[ "$resume" == true \
        && "${cached_signatures[$source_file]-}" == "$signature" ]]; then
    ((skipped_count += 1))
    return 0
  fi

  if [[ -n "${stem_to_source[$stem]-}" ]]; then
    echo "ERROR: duplicate input stem is not supported: $stem" >&2
    exit 1
  fi
  ln -s "$source_file" "$pending_dir/$filename"
  stem_to_source["$stem"]="$source_file"
  ((pending_count += 1))
}

if [[ -d "$input_path" ]]; then
  while IFS= read -r -d '' source_file; do
    queue_source "$source_file"
  done < <(
    find "$input_path" -maxdepth 1 \
      \( -type f -o -type l \) \
      \( -iname '*.pdf' -o -iname '*.png' -o -iname '*.jpg' \
         -o -iname '*.jpeg' -o -iname '*.docx' -o -iname '*.pptx' \
         -o -iname '*.xlsx' \) \
      -print0
  )
else
  queue_source "$input_path"
fi

if (( total_count == 0 )); then
  echo "ERROR: no supported input files found: $input_path" >&2
  exit 1
fi

echo "Resume cache: $cache_path"
echo "Files: total=$total_count cached=$skipped_count pending=$pending_count"

if (( pending_count == 0 )); then
  echo "Nothing to process."
  exit 0
fi

if [[ -z "$log_path" ]]; then
  mkdir -p "$kbase_dir/logs"
  log_path="$kbase_dir/logs/mineru-$(date +%Y%m%d-%H%M%S).log"
else
  mkdir -p "$(dirname -- "$log_path")"
fi
log_path=$(realpath -m "$log_path")

export MINERU_API_MAX_CONCURRENT_REQUESTS=1
export MINERU_PROCESSING_WINDOW_SIZE=16
export MINERU_PDF_RENDER_THREADS=2
export MINERU_TASK_RESULT_TIMEOUT_SECONDS="${MINERU_TASK_RESULT_TIMEOUT_SECONDS:-18000}"
export MINERU_LOG_LEVEL="${MINERU_LOG_LEVEL:-INFO}"
export MINERU_MODEL_SOURCE=local
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"

exec > >(tee -a "$log_path") 2>&1

echo "Started:       $(date -Is)"
echo "Input:         $input_path"
echo "Output:        $output_path"
echo "Log:           $log_path"
echo "GPU fraction:  0.20"
echo "Task timeout:  $MINERU_TASK_RESULT_TIMEOUT_SECONDS seconds"
echo "Model source:  local (offline enforced)"

set +e
"$mineru_bin" \
  -p "$pending_dir" \
  -o "$output_path" \
  -b hybrid-engine \
  --gpu-memory-utilization 0.20 2>&1 |
while IFS= read -r line || [[ -n "$line" ]]; do
  printf '%s\n' "$line"
  if [[ "$line" =~ Completed[[:space:]]batch.*task#[0-9]+[[:space:]]\[([^]]+)\] ]]; then
    completed_stem=${BASH_REMATCH[1]}
    completed_source=${stem_to_source[$completed_stem]-}
    if [[ -n "$completed_source" ]]; then
      if ! record_source "$completed_source"; then
        echo "ERROR: failed to update resume cache for: $completed_stem" >&2
        exit 1
      fi
      echo "Resume cache recorded: $completed_stem"
    else
      echo "WARNING: no source mapping for completed task: $completed_stem" >&2
    fi
  fi
done
pipeline_status=("${PIPESTATUS[@]}")
status=${pipeline_status[0]}
if (( status == 0 && pipeline_status[1] != 0 )); then
  status=${pipeline_status[1]}
fi
set -e

echo "Finished:      $(date -Is)"
echo "Exit status:   $status"
exit "$status"
