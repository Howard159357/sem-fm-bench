#!/usr/bin/env bash
# data/download.sh — download and extract the datasets used by SEM-FM-Bench into ../../datasets/
# (read-only raw data, never committed to git).
#
# Usage (Git Bash or WSL bash on Windows; same on Linux / macOS):
#   bash data/download.sh                 # Carinthia + Carinthia-S + NIST (MIIC: prints the manual steps)
#   bash data/download.sh carinthia       # one dataset: carinthia | carinthia-s | nist | miic | all
#   bash data/download.sh --check         # only count the files in each folder, no download
#
# Target folder: $SEMI_AI_DATASETS, default <repo>/../../datasets.
# Every zip is checked against the MD5 / SHA-256 published with the record, extracted with Python's zipfile, and kept
# in <folder>/_archive/. Rerunnable: a zip that exists with the right checksum is not downloaded again, an extracted
# folder is not extracted again.
# Python: $PYTHON if set, else python3 / python on PATH. Paths are converted for a Windows python.exe
# (wslpath -w / cygpath -w) and its \r line endings are stripped.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASETS_DEFAULT="$(cd "$HERE/../../.." 2>/dev/null && pwd)/datasets"
DATASETS="${SEMI_AI_DATASETS:-$DATASETS_DEFAULT}"
# Windows path (X:\...) -> POSIX path of the current shell
to_posix() {
  case "$1" in
    [A-Za-z]:[\\/]*)
      if command -v cygpath >/dev/null 2>&1; then cygpath -u "$1"
      elif command -v wslpath >/dev/null 2>&1; then wslpath -u "$1"
      else echo "$1"; fi ;;
    *) echo "$1" ;;
  esac
}
DATASETS="$(to_posix "$DATASETS")"

# ---- Python interpreter (json / md5 / zip all go through Python: no jq, unzip or md5sum needed) ----
pick_python() {
  if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
  if command -v python3 >/dev/null 2>&1; then echo "python3"; return; fi
  echo "python"
}
PY="$(pick_python)"
export PYTHONNOUSERSITE=1
# A Windows python.exe needs Windows-style file paths
case "$PY" in *.exe) PY_IS_WIN=1 ;; *) PY_IS_WIN=0 ;; esac
to_py() {  # to_py <posix path> -> a path Python understands
  if [ "$PY_IS_WIN" = 1 ]; then
    if command -v wslpath >/dev/null 2>&1; then wslpath -w "$1"
    elif command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"
    else echo "$1"; fi
  else echo "$1"; fi
}
py() { "$PY" "$@" | tr -d '\r'; }   # strip the \r of a Windows python
lower() { tr 'A-F' 'a-f'; }

# ---- Sources (file names, sizes and MD5 from the Zenodo API, queried 2026-10-31) ----
ZENODO_CARINTHIA=10715190       # Carinthia v2  · CC BY 4.0 · data.zip 133.8 MB + carinthia_dataset.html 2.6 MB
ZENODO_CARINTHIA_S=16895427     # Carinthia-S   · CC BY 4.0 · data.zip 139.2 MB + carinthia-s_dataset.html 2.1 MB
MD5_CARINTHIA_ZIP=457011cf9063e5a49751f33ea468309d
MD5_CARINTHIA_S_ZIP=3a41242574635cf1302fab15accb7730
MIIC_PAGE="https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi:10.21979/N9/WBLTFI"
MIIC_API="https://researchdata.ntu.edu.sg/api/access/dataset/:persistentId/?persistentId=doi:10.21979/N9/WBLTFI"

log() { printf '[download.sh] %s\n' "$*"; }
die() { printf '[download.sh] ERROR: %s\n' "$*" >&2; exit 1; }

md5_of() {
  py -c "import hashlib,sys; h=hashlib.md5(); f=open(sys.argv[1],'rb')
for b in iter(lambda: f.read(1<<20), b''): h.update(b)
print(h.hexdigest())" "$(to_py "$1")" | lower
}

unzip_to() {  # unzip_to <zip> <dir>
  py -c "import sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); z.extractall(sys.argv[2]); print(len(z.namelist()), 'entries extracted')" \
     "$(to_py "$1")" "$(to_py "$2")"
}

count_files() { find "$1" -type f ! -name '.gitkeep' ! -path '*/_archive/*' | wc -l | tr -d ' '; }

# Download (resume + retry); skipped when the file exists with the right MD5
fetch() {  # fetch <url> <out> [md5]
  local url="$1" out="$2" md5; md5="$(printf '%s' "${3:-}" | lower)"
  if [ -f "$out" ] && [ -n "$md5" ] && [ "$(md5_of "$out")" = "$md5" ]; then
    log "exists with correct MD5, skipped: $(basename "$out")"; return 0
  fi
  mkdir -p "$(dirname "$out")"
  log "download $url -> $out"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$out" "$url" || curl -L --fail --retry 5 --retry-delay 5 -o "$out" "$url"
  if [ -n "$md5" ]; then
    local got; got="$(md5_of "$out")"
    [ "$got" = "$md5" ] || die "MD5 mismatch: $(basename "$out") expected $md5 got $got (delete it and rerun)"
    log "MD5 OK: $(basename "$out")"
  fi
}

# Zenodo: list every file of the record through the API and fetch it (zip extracted, html description kept)
fetch_zenodo() {  # fetch_zenodo <record_id> <target_dir> <zip_md5>
  local rec="$1" dir="$2" zipmd5="$3"
  mkdir -p "$dir/_archive"
  local listing
  listing="$(curl -s --fail --retry 3 -m 60 "https://zenodo.org/api/records/$rec" \
    | py -c "import sys,json
d=json.load(sys.stdin)
for f in d.get('files',[]):
    print(f['key'], f['links']['self'], f.get('checksum','md5:').split(':',1)[1].lower())")" \
    || die "could not list the files of Zenodo record $rec (network?)"
  [ -n "$listing" ] || die "Zenodo record $rec has no files"
  while read -r key url md5; do
    [ -n "$key" ] || continue
    case "$key" in
      *.zip)
        if [ -n "$zipmd5" ] && [ "$md5" != "$(printf '%s' "$zipmd5" | lower)" ]; then
          log "note: the MD5 reported by Zenodo ($md5) differs from the built-in value; using Zenodo's"
        fi
        fetch "$url" "$dir/_archive/$key" "$md5"
        if [ -f "$dir/_archive/.extracted_$key" ]; then
          log "already extracted, skipped: $key"
        else
          log "extract $key -> $dir"
          unzip_to "$dir/_archive/$key" "$dir"
          date -u +%Y-%m-%dT%H:%M:%SZ > "$dir/_archive/.extracted_$key"
        fi ;;
      *) fetch "$url" "$dir/$key" "$md5" ;;   # description html etc. go to the folder root
    esac
  done <<< "$listing"
  log "done $dir: $(count_files "$dir") files"
}

do_carinthia()   { log "== Carinthia v2 (Zenodo $ZENODO_CARINTHIA, CC BY 4.0) =="; fetch_zenodo "$ZENODO_CARINTHIA" "$DATASETS/carinthia" "$MD5_CARINTHIA_ZIP"; }
do_carinthia_s() { log "== Carinthia-S (Zenodo $ZENODO_CARINTHIA_S, CC BY 4.0) =="; fetch_zenodo "$ZENODO_CARINTHIA_S" "$DATASETS/carinthia-s" "$MD5_CARINTHIA_S_ZIP"; }

# NIST mds2-3838 "Detection Limits for SEM Image Segmentation" v1.2.2 (Bajcsy, Sathe, Vladar 2025). Public domain in the
# US / NIST worldwide licence (https://www.nist.gov/open/license); obligation: credit NIST + official citation (see README).
# Four files with sha256 from the NIST metadata of v1.2.2 (checked 2026-11-26; only mask_sets.zip changed since v1.0.0). AImodel_sets.zip (343 MB TensorFlow models) is NOT fetched.
NIST_BASE="https://data.nist.gov/od/ds/mds2-3838"
NIST_FILES="intensity_sets.zip 5cd9f4caff80e9afab83515032347a17e9974554ea148f01280090504807e078
mask_sets.zip f57b444b30d0d391471d3b0573c4d27e9ede707f78c0ef4b1af7c50ba579772b
metrics_sets.zip a2b89522c6d8d3fae6afefa97dd99932b564d6455beb96ae0c69083622cffa36
README.txt d696d68841090b87b6e565c5f6415321ef9e45b0803360640e31cd30530d7b6f"

sha256_of() {
  py -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb')
for b in iter(lambda: f.read(1<<20), b''): h.update(b)
print(h.hexdigest())" "$(to_py "$1")" | lower
}

fetch_sha256() {  # fetch_sha256 <url> <out> <sha256>
  local url="$1" out="$2" sha; sha="$(printf '%s' "$3" | lower)"
  if [ -f "$out" ] && [ "$(sha256_of "$out")" = "$sha" ]; then log "exists with correct SHA256, skipped: $(basename "$out")"; return 0; fi
  mkdir -p "$(dirname "$out")"
  log "download $url -> $out"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$out" "$url" || curl -L --fail --retry 5 --retry-delay 5 -o "$out" "$url"
  local got; got="$(sha256_of "$out")"
  [ "$got" = "$sha" ] || die "SHA256 mismatch: $(basename "$out") expected $sha got $got (delete it and rerun)"
  log "SHA256 OK: $(basename "$out")"
}

do_nist() {
  log "== NIST detection-limit sets (mds2-3838 v1.2.2; public domain / NIST licence, credit NIST and cite) =="
  local dir="$DATASETS/nist-detection-limits"; mkdir -p "$dir/_archive"
  while read -r name sha; do
    [ -n "$name" ] || continue
    case "$name" in
      *.zip)
        fetch_sha256 "$NIST_BASE/$name" "$dir/_archive/$name" "$sha"
        # the marker holds the zip's sha256, so a new release of the zip (e.g. mask_sets.zip v1.2) is extracted again
        if [ "$(cat "$dir/_archive/.extracted_$name" 2>/dev/null)" = "$sha" ]; then log "already extracted, skipped: $name"; else
          log "extract $name -> $dir/${name%.zip}"; unzip_to "$dir/_archive/$name" "$dir/${name%.zip}"
          printf '%s\n' "$sha" > "$dir/_archive/.extracted_$name"; fi ;;
      *) fetch_sha256 "$NIST_BASE/$name" "$dir/$name" "$sha" ;;
    esac
  done <<< "$NIST_FILES"
  date -u +%Y-%m-%d > "$dir/_archive/.accessed"   # the citation needs (Accessed: <date>)
  log "done $dir: $(count_files "$dir") files (AImodel_sets.zip not downloaded)"
}

do_miic() {
  log "== MIIC (DR-NTU doi:10.21979/N9/WBLTFI; non-commercial research only; cite Huang et al., ICIP 2021) =="
  local dir="$DATASETS/miic"; mkdir -p "$dir/_archive"
  log "trying the Dataverse API bulk download (fails, and falls back to manual steps, if the record requires accepting terms)..."
  if curl -L --fail --retry 2 -m 7200 -o "$dir/_archive/miic_dataverse.zip" "$MIIC_API" 2>/dev/null \
     && py -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).testzip()" "$(to_py "$dir/_archive/miic_dataverse.zip")" >/dev/null 2>&1; then
    unzip_to "$dir/_archive/miic_dataverse.zip" "$dir"
    log "done $dir: $(count_files "$dir") files"
  else
    rm -f "$dir/_archive/miic_dataverse.zip"
    cat <<MSG
[download.sh] MIIC must be downloaded by hand:
  1. open $MIIC_PAGE
  2. "Access Dataset" -> download all (Original Format); accept the terms of use yourself (non-commercial research).
  3. extract the zip into $dir/ (keep the folder structure); the zip may go to $dir/_archive/.
  4. rerun bash data/download.sh --check to verify the file counts.
MSG
  fi
}

do_check() {
  printf '%-24s %8s  %s\n' "dataset" "files" "path"
  for d in carinthia carinthia-s miic nist-detection-limits; do
    local p="$DATASETS/$d" n=0; [ -d "$p" ] && n="$(count_files "$p")"
    printf '%-24s %8s  %s\n' "$d" "$n" "$p"
  done
}

log "target folder: $DATASETS (Python: $PY)"
mkdir -p "$DATASETS"
case "${1:-all}" in
  --check|check) do_check ;;
  carinthia) do_carinthia ;;
  carinthia-s|carinthia_s) do_carinthia_s ;;
  nist) do_nist ;;
  miic) do_miic ;;
  all) do_carinthia; do_carinthia_s; do_nist; do_miic; do_check ;;
  *) die "unknown argument: $1 (use: carinthia | carinthia-s | nist | miic | all | --check)" ;;
esac
