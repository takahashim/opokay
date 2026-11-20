#!/bin/bash
# Runs `opokay summarize` / `review` over a directory of documents with named model presets,
# keeping each model's output apart so that they can be compared, and lists what exists.
#
#   scripts/docs.sh run  DIR TASK MODEL [--tag NAME] [--ruby] [-- OPOKAY_OPTIONS...]
#   scripts/docs.sh status DIR      # table of documents x outputs, also written to DIR/out/INDEX.md
#   scripts/docs.sh ocr DIR         # the text of scanned PDFs (NDL OCR-Lite; run does it first too)
#   scripts/docs.sh models          # the presets
#
# DIR holds the documents in DIR/pdf (.pdf, .epub, .txt, .md). TASK is summary, review or both.
# MODEL is a preset (see `models`) or NAME=PATH.gguf. The output goes to
# DIR/out/MODEL[-TAG]/TASK/NAME.TASK.md, with runs.jsonl (opokay's --log) and run.log beside it.
# --ruby runs the Ruby commands (ruby/exe/opokay-summarize, opokay-review: the same options and,
# greedy, the same output) instead of opokay's own. Documents whose output exists are skipped,
# so after adding files the same command does only the new ones. Runs wait for each other (one at a time on the GPU, a lock in $XDG_RUNTIME_DIR).
# opokay runs without a network (bwrap --unshare-net: only the loopback; the GPU and the files
# as they are); without bwrap the run stops, unless OPOKAY_ALLOW_NET=1.
# A PDF without text (a scan) is read by NDL OCR-Lite (on the CPU, without a network) into
# DIR/pdf/ocr/NAME.txt, its pages ending with a form feed, which opokay reads in its place; the
# tool is in $NDLOCR (~/.cache/opokay/ocr/ndlocr-lite) with its Python in $NDLOCR_PYTHON
# (~/.venvs/ndlocr/bin/python). A run without it leaves such PDFs failed.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
BIN=$REPO/target/release/opokay
HUB=~/.cache/huggingface/hub
LOCK=${XDG_RUNTIME_DIR:-/tmp}/opokay-gpu.lock

# what runs opokay: in a namespace of its own without a network
if command -v bwrap >/dev/null; then
    SANDBOX=(bwrap --unshare-net --die-with-parent --dev-bind / /)
elif [[ ${OPOKAY_ALLOW_NET:-} == 1 ]]; then
    SANDBOX=()
else
    echo "bwrap (bubblewrap) is needed to run opokay without a network; OPOKAY_ALLOW_NET=1 runs it as it is" >&2
    exit 2
fi

NDLOCR=${NDLOCR:-~/.cache/opokay/ocr/ndlocr-lite}
NDLOCR_PYTHON=${NDLOCR_PYTHON:-~/.venvs/ndlocr/bin/python}

gguf() { ls "$HUB"/models--$1/snapshots/*/"$2" 2>/dev/null | head -1; }

# preset -> MODEL_PATH, the options of every run, then summary's and review's own
preset() {
    case $1 in
    qwen35-35b)
        MODEL_PATH=$(gguf unsloth--Qwen3.5-35B-A3B-GGUF Qwen3.5-35B-A3B-Q4_K_M.gguf)
        COMMON=(); SUMMARY=(--parallel 3); REVIEW=() ;;
    qwen38-27b)
        MODEL_PATH=$(gguf lmstudio-community--Qwen3.8-27B-GGUF Qwen3.8-27B-Q4_K_M.gguf)
        COMMON=(--mtp "$MODEL_PATH"); SUMMARY=(--parallel 3); REVIEW=() ;;
    gemma4-26b)
        MODEL_PATH=$(gguf google--gemma-4-26B-A4B-it-qat-q4_0-gguf gemma-4-26B_q4_0-it.gguf)
        # (its KV is large: past 32768 tokens the GTT is full and it slows down many times, HISTORY 8.55;
        # so 2 side by side, and the review in parts that fit)
        COMMON=(--kv-tokens 32768); SUMMARY=(--parallel 3); REVIEW=(--part-tokens 24000) ;;
    qwen35-9b)
        MODEL_PATH=$(gguf unsloth--Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_S.gguf)
        COMMON=(--mtp ~/.cache/opokay/Qwen3.5-9B-mtp.safetensors); SUMMARY=(--parallel 3); REVIEW=() ;;
    *=*)
        MODEL_PATH=${1#*=}; COMMON=(); SUMMARY=(--parallel 3); REVIEW=() ;;
    *) echo "unknown model: $1 (scripts/docs.sh models)" >&2; exit 2 ;;
    esac
    [[ -f $MODEL_PATH ]] || { echo "model file not found for $1: '$MODEL_PATH'" >&2; exit 2; }
}

models() {
    cat <<'EOF'
qwen35-35b   Qwen3.5-35B-A3B Q4_K_M (MoE)       summary --parallel 3, review 1 at a time
qwen38-27b   Qwen3.8-27B Q4_K_M with its MTP    summary --parallel 3, review 1 at a time
gemma4-26b   Gemma 4 26B-A4B QAT Q4_0 (MoE)     KV 32768 (summary 2 side by side), review in parts of 24000 tokens
qwen35-9b    Qwen3.5-9B Q4_K_S with the MTP     summary --parallel 3, review 1 at a time
NAME=PATH    any GGUF, named NAME in out/
EOF
}

docs() { find "$1/pdf" -maxdepth 1 -type f \( -iname '*.pdf' -o -iname '*.epub' -o -iname '*.txt' -o -iname '*.md' \) | sort; }

# opokay's name for a document's output: the file's stem, or its name when another document has the same stem
out_name() { # FILE ALL_FILES...
    local f=$1 b stem n=0; shift
    b=$(basename "$f"); stem=${b%.*}
    for g in "$@"; do g=$(basename "$g"); [[ ${g%.*} == "$stem" ]] && n=$((n + 1)); done
    if [[ $n -gt 1 ]]; then echo "$b"; else echo "$stem"; fi
}

run_task() { # DIR TASK NAME EXTRA...
    local dir=$1 task=$2 name=$3; shift 3
    local out=$dir/out/$name/$task cmd opts
    mkdir -p "$out"
    if [[ $task == summary ]]; then cmd=summarize; opts=("${SUMMARY[@]}"); else cmd=review; opts=("${REVIEW[@]}"); fi
    local run=("$BIN" "$cmd")
    [[ $RUBY == 1 ]] && run=(ruby "$REPO/ruby/exe/opokay-$cmd")
    mapfile -t files < <(docs "$dir")
    local todo=()
    for f in "${files[@]}"; do [[ -e $out/$(out_name "$f" "${files[@]}").$task.md ]] || todo+=("$f"); done
    if [[ ${#todo[@]} -eq 0 ]]; then echo "[$name/$task] nothing new"; return; fi
    echo "[$name/$task] ${#todo[@]} document(s), waiting for the GPU..."
    (
        flock 9
        echo "== $(date '+%F %T') $cmd $name$([[ $RUBY == 1 ]] && echo " (ruby)"): ${todo[*]##*/}${SANDBOX[0]:+ (no network: ${SANDBOX[*]})}"
        rc=0
        "${SANDBOX[@]}" "${run[@]}" "$MODEL_PATH" "${todo[@]}" "${COMMON[@]}" "${opts[@]}" "$@" \
            --out-dir "$out" --skip-existing --log "$out/runs.jsonl" || rc=$?
        echo "== $(date '+%F %T') done$([[ $rc == 0 ]] || echo " (exit $rc)")"
        exit "$rc"
    ) 9>"$LOCK" >>"$out/run.log" 2>&1 && echo "[$name/$task] done (log: $out/run.log)" || {
        # (a document that fails, a scanned PDF say, leaves the others written; the next task still runs)
        FAILED=1
        echo "[$name/$task] done, some failed (see $out/run.log)"
    }
}

# Whether a PDF is a scan: under 20 characters of text a page (as opokay's rule).
scanned() { # PDF
    local chars pages
    chars=$(pdftotext -q -enc UTF-8 "$1" - 2>/dev/null | wc -m)
    pages=$(pdfinfo "$1" 2>/dev/null | awk '/^Pages:/ {print $2}')
    [[ $chars -lt $((20 * ${pages:-1})) ]]
}

ocr() { # DIR [quiet]
    local dir=$1 f stem dest tmp n=0 start
    mapfile -t files < <(docs "$dir")
    for f in "${files[@]}"; do
        [[ ${f,,} == *.pdf ]] || continue
        stem=$(basename "${f%.*}"); dest=$dir/pdf/ocr/$stem.txt
        [[ -e $dest ]] && continue
        scanned "$f" || continue
        if [[ ! -x $NDLOCR_PYTHON || ! -f $NDLOCR/src/ocr.py ]]; then
            echo "[ocr] $(basename "$f") is a scan, but NDL OCR-Lite is not in $NDLOCR (with $NDLOCR_PYTHON)" >&2
            continue
        fi
        mkdir -p "$dir/pdf/ocr"
        tmp=$(mktemp -d "$dir/pdf/ocr/.tmp.XXXXXX")
        start=$SECONDS
        echo "[ocr] $(basename "$f")..."
        if (cd "$NDLOCR/src" && "${SANDBOX[@]}" "$NDLOCR_PYTHON" ocr.py --sourcepdf "$f" --output "$tmp" \
            --pdf-render-dpi 300 >"$tmp/log" 2>&1) && compgen -G "$tmp/*.txt" >/dev/null; then
            # (the pages in order, each ending with a form feed as pdftotext's)
            for p in "$tmp"/*.txt; do cat "$p"; printf '\n\f'; done >"$dest.part"
            mv "$dest.part" "$dest"
            echo "[ocr] $(basename "$f"): $(compgen -G "$tmp/*.txt" | wc -l) pages, $(wc -m <"$dest") characters in $((SECONDS - start)) s -> $dest"
            rm -rf "$tmp"; n=$((n + 1))
        else
            echo "[ocr] $(basename "$f") failed (see $tmp/log)" >&2
        fi
    done
    [[ $n -gt 0 || ${2:-} == quiet ]] || echo "[ocr] nothing new"
}

status() { # DIR
    python3 -I - "$1" <<'EOF'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); out = d / "out"
exts = {".pdf", ".epub", ".txt", ".md"}
docs = sorted(p.name for p in (d / "pdf").iterdir() if p.suffix.lower() in exts)
cols = sorted(p.relative_to(out).as_posix() for p in out.glob("*/*") if p.is_dir()) if out.is_dir() else []
stems = [pathlib.Path(x).stem for x in docs]
def out_name(doc):  # as opokay names it: the stem, or the name when another document has the same stem
    return doc if stems.count(pathlib.Path(doc).stem) > 1 else pathlib.Path(doc).stem
def cell(col, doc):
    task = col.split("/")[1]
    f = out / col / f"{out_name(doc)}.{task}.md"
    if not f.exists():
        return "-"
    chars = len(f.read_text(encoding="utf-8"))
    rows = []
    log = out / col / "runs.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("document") == doc:
                rows.append(r)
    t = ""
    if rows:  # from the first reply's start to the last reply's end
        t = f", {(max(r['time'] for r in rows) - min(r['time'] - r['total_s'] for r in rows)) / 60:.1f} min"
    return f"[{chars:,} chars{t}]({col}/{out_name(doc)}.{task}.md)"
lines = ["| document | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
lines += [f"| {doc} | " + " | ".join(cell(c, doc) for c in cols) + " |" for doc in docs]
text = "\n".join(lines) + "\n" if cols else "(no outputs yet: " + ", ".join(docs) + ")\n"
if out.is_dir():
    (out / "INDEX.md").write_text("# outputs\n\n(scripts/docs.sh status: characters of the output, minutes from the first reply's start to the last's end)\n\n" + text, encoding="utf-8")
print(text, end="")
EOF
}

case ${1:-} in
models) models ;;
status) status "${2:?DIR}" ;;
ocr)
    [[ -d ${2:?DIR}/pdf ]] || { echo "no $2/pdf" >&2; exit 2; }
    ocr "$2" ;;
run)
    dir=${2:?DIR}; task=${3:?TASK}; model=${4:?MODEL}; shift 4
    tag=""; extra=(); RUBY=0
    while [[ $# -gt 0 ]]; do
        case $1 in --tag) tag=$2; shift 2 ;; --ruby) RUBY=1; shift ;; --) shift; extra=("$@"); break ;; *) echo "unknown: $1" >&2; exit 2 ;; esac
    done
    [[ -d $dir/pdf ]] || { echo "no $dir/pdf" >&2; exit 2; }
    [[ -x $BIN ]] || { echo "build it first: cargo build --release -p opokay" >&2; exit 2; }
    preset "$model"
    name=${model%%=*}${tag:+-$tag}
    ocr "$dir" quiet
    case $task in
    summary | review) run_task "$dir" "$task" "$name" "${extra[@]}" ;;
    both) run_task "$dir" summary "$name" "${extra[@]}"; run_task "$dir" review "$name" "${extra[@]}" ;;
    *) echo "TASK is summary, review or both" >&2; exit 2 ;;
    esac
    status "$dir" >/dev/null
    exit "${FAILED:-0}" ;;
*) sed -n '2,/^set -/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
