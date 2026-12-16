#!/bin/bash
# G7 / B11: a copy of the Coder's .rad whose MTP head experts are re-encoded smaller. The original file is
# never written: it is mounted read-only where it is mounted at all, and its sha256 is checked before and after.
#
#   GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf MMPROJ=MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
#       bash /path/to/g7-drafter/g7_convert.sh all e3          # run from the repository root
#
# Steps (each can be run alone, in this order; `all V` runs check list fetch skel convert V):
#   check        tools, image, inputs, disk; sha256 of the model (expected b3877a7d...)
#   list         rad-info of the model: listing, planes, recipe; the head's sizes now and per variant
#   fetch        the head's routed experts in bf16 from Qwen/Qwen3.8-Flash-Next, by range reads (about 5 GB)
#   skel         the skeleton (tools/skeleton.py --mtp-list --mtp-donor --mtp-as-is), from a patched copy of tools/
#   plan V       reflinked copy WORK/V/<model basename>, then rad-convert --plan-only --in-place on it
#   convert V    plan V, then rad-convert --in-place --replace on the copy; then verify V
#   verify V     the copy lists and holds every weight it did not re-encode exactly as the original; sha256
#   punch V      give back the disk of the copy's old expert planes (rad-info --unreferenced, fallocate)
#   variants     what e3, e3d4 and e2 re-encode
#
# Env: GGUF MMPROJ (needed by skel/plan/convert), MODEL (default build/model/qwen3.8-flash-next-coder-iq1_m.rad),
# WORK (default build/g7), IMAGE, HF_REPO (Qwen/Qwen3.8-Flash-Next), HF_REV (main), HF_TOKEN (if gated), HF_BASE_URL,
# MEM (24g), FULL=1 (verify compares every byte, about 2x the file read; default samples each plane).
# Undo: delete WORK (the copies and the fetched experts); nothing else is changed.
set -euo pipefail
G7=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$PWD}
MODEL=${MODEL:-build/model/qwen3.8-flash-next-coder-iq1_m.rad}
WORK=${WORK:-build/g7}
IMAGE=${IMAGE:-docker.io/stilldeadcode/radiance:2.10.1}
HF_REPO=${HF_REPO:-Qwen/Qwen3.8-Flash-Next}
HF_REV=${HF_REV:-main}
MEM=${MEM:-24g}
SHA=${G7_EXPECT_SHA:-b3877a7d8ad90f2294556e9cb9fceb4e429a64a08216de8965a6cf8ce813f3ba}   # override only in test/
PODMAN=${PODMAN:-podman}
cd "$REPO"
[ -f tools/skeleton.py ] || { echo "run from the gguf-on-radiance checkout (no tools/skeleton.py in $REPO)"; exit 1; }
mkdir -p "$WORK"
MODEL=$(realpath "$MODEL"); WORK=$(realpath "$WORK"); BASE=$(basename "$MODEL")
HOMES=/b/cmake/radiance_home:/b/stub_home:/opt/radiance/share/radiance
die() { echo "g7: $*" >&2; exit 1; }
say() { echo "== $*"; }

radinfo() {   # radinfo FILE [rad-info options...]: read-only mount
    local f; f=$(realpath "$1"); shift
    "$PODMAN" run --rm --network none --entrypoint /opt/radiance/bin/rad-info \
        -v "$REPO/build:/b:ro" -v "$(dirname "$f"):/r:ro" -e RADIANCE_HOME=$HOMES \
        "$IMAGE" "$@" "/r/$(basename "$f")"
}

sha_check() {
    say "sha256 of $MODEL (several minutes)"
    local s; s=$(sha256sum "$MODEL" | cut -d' ' -f1)
    echo "$s" > "$WORK/model.sha256.$1"
    [ "$s" = "$SHA" ] || die "model sha256 is $s, expected $SHA"
    echo "model unchanged: $s"
}

variant() {
    [ -n "${1:-}" ] || die "give a variant: $(python3 -I "$G7/mtp_recipe.py" variants | cut -c1-5 | tr -s ' \n' ' ')"
    python3 -I "$G7/mtp_recipe.py" rules "$1" > /dev/null
}

do_check() {
    local bad=0
    for t in "$PODMAN" python3 sha256sum realpath fallocate; do command -v "$t" > /dev/null || { echo "missing: $t"; bad=1; }; done
    "$PODMAN" image exists "$IMAGE" || { echo "image missing: $IMAGE ($PODMAN pull $IMAGE)"; bad=1; }
    for d in build/cmake/radiance_home build/stub_home; do [ -d "$d" ] || { echo "missing: $d (README steps 5-6)"; bad=1; }; done
    [ -f "$MODEL" ] || { echo "missing: $MODEL"; bad=1; }
    for v in GGUF MMPROJ; do
        if [ -z "${!v:-}" ]; then echo "set $v (skel needs it)"; bad=1
        elif [ "${!v}" = none ] && [ $v = MMPROJ ]; then echo "MMPROJ=none: test only, the served file has the vision tower"
        elif [ ! -f "${!v}" ]; then echo "missing: $v=${!v}"; bad=1; fi
    done
    [ $bad = 0 ] || die "check failed"
    local need free
    need=$(( $(stat -c %s "$MODEL") / 1048576 + 8192 ))
    free=$(df -Pm "$WORK" | awk 'NR==2{print $4}')
    if cp --reflink=always "$G7/mtp_recipe.py" "$WORK/.reflink-test" 2> /dev/null; then
        echo "reflink copies work on $WORK: each variant's copy costs about 1.5 GB"
        need=$(( 8192 ))
    else
        echo "no reflink on $WORK: each variant's copy is a full copy of the model, $(( need / 1024 - 8 )) GB"
    fi
    rm -f "$WORK/.reflink-test"
    [ "$free" -ge "$need" ] || die "$WORK has $free MiB free, one variant needs about $need MiB"
    echo "disk: $free MiB free on $WORK"
    sha_check before
}

do_list() {
    say "rad-info of $MODEL"
    radinfo "$MODEL" -v > "$WORK/model.list"
    radinfo "$MODEL" --planes '*' > "$WORK/model.planes"
    radinfo "$MODEL" --recipe > "$WORK/model.recipe"
    grep -c "blk\.48\.\|mtp\." "$WORK/model.list" | sed 's/^/head weights listed: /'
    for v in e3d4 e3 e2; do echo; python3 -I "$G7/mtp_recipe.py" sizes "$WORK/model.list" $v; done | tee "$WORK/sizes.txt"
}

do_fetch() {
    local out="$WORK/mtp/mtp-experts.safetensors"
    mkdir -p "$WORK/mtp"
    if [ -f "$out" ]; then echo "have $out"; return; fi
    say "the head's experts from $HF_REPO@$HF_REV"
    python3 -I "$G7/mtp_fetch.py" --repo "$HF_REPO" --rev "$HF_REV" --base-url "${HF_BASE_URL:-https://huggingface.co}" --prefix mtp.layers.0.mlp.experts. --list \
        > "$WORK/mtp/fetch.list"
    grep -q "^mtp\.layers\.0\.mlp\.experts\.[0-9]*\.gate_proj\.weight" "$WORK/mtp/fetch.list" \
        || die "$HF_REPO names its experts otherwise (see $WORK/mtp/fetch.list); mtp_recipe.py index expects mtp.layers.0.mlp.experts.N.{gate,up,down}_proj.weight"
    python3 -I "$G7/mtp_fetch.py" --repo "$HF_REPO" --rev "$HF_REV" --base-url "${HF_BASE_URL:-https://huggingface.co}" --prefix mtp.layers.0.mlp.experts. "$out"
}

do_skel() {
    [ -f "$WORK/model.list" ] || die "run list first"
    say "tools with the --mtp-as-is change"
    rm -rf "$WORK/tools"; cp -r tools "$WORK/tools"
    if ! grep -q mtp-as-is "$WORK/tools/skeleton.py"; then
        (cd "$WORK" && patch -p1 --forward --quiet < "$G7/0001-skeleton-mtp-as-is.patch") || die "the patch does not apply to this tools/"
    fi
    rm -rf "$WORK/skel"
    say "skeleton"
    local mm=(--mmproj "$(realpath "$MMPROJ")"); [ "$MMPROJ" = none ] && mm=()
    python3 -I "$WORK/tools/skeleton.py" "$(realpath "$GGUF")" "$WORK/skel" "${mm[@]}" \
        --src-path "/m/$(basename "$GGUF")" --mtp-list "$WORK/model.list" --mtp-donor "$MODEL" --mtp-as-is
}

prep() {   # prep V: skel-V (links to skel + index), recipe-V, the copy
    local v=$1
    [ -d "$WORK/skel" ] || die "run skel first"
    [ -f "$WORK/mtp/mtp-experts.safetensors" ] || die "run fetch first"
    rm -rf "$WORK/skel-$v"; mkdir "$WORK/skel-$v"
    for f in "$WORK"/skel/*; do ln -s "../skel/$(basename "$f")" "$WORK/skel-$v/$(basename "$f")"; done
    rm -f "$WORK/skel-$v/model.safetensors.index.json"
    python3 -I "$G7/mtp_recipe.py" index "$v" "$WORK/skel-$v" "$WORK/mtp/mtp-experts.safetensors"
    { python3 -I "$G7/mtp_recipe.py" rules "$v"; cat "$WORK/skel/recipe.txt"; } > "$WORK/recipe-$v.txt"
    REPL=(); while read -r g; do REPL+=(--replace "$g"); done < <(python3 -I "$G7/mtp_recipe.py" replace "$v")
    COPY="$WORK/$v/$BASE"
    if [ ! -f "$COPY" ]; then
        mkdir -p "$WORK/$v"
        say "copy of the model to $COPY"
        cp --reflink=auto "$MODEL" "$COPY.part" && mv "$COPY.part" "$COPY"
    fi
}

convert() {   # convert V [--plan-only ...]
    local v=$1 log=$2; shift 2
    "$PODMAN" run --rm --network none --memory "$MEM" --name "q4g-g7-$v" --entrypoint /opt/radiance/bin/rad-convert \
        -v "$REPO/build:/b:ro" -v "$WORK:/w" -v "$(dirname "$(realpath "$GGUF")"):/m:ro" -v "$WORK/$v:/o" \
        -e RADIANCE_HOME=$HOMES "$IMAGE" \
        "/w/skel-$v" --recipe "/w/recipe-$v.txt" --cpu --reuse "/o/$BASE" --in-place "${REPL[@]}" \
        -o "/o/$BASE" "$@" > "$log" 2>&1
}

do_plan() {
    variant "$1"; prep "$1"
    say "plan $1"
    local rc=0
    convert "$1" "$WORK/plan-$1.log" --plan-only --sources "/w/sources-$1.jsonl" || rc=$?
    tail -25 "$WORK/plan-$1.log"
    [ $rc = 0 ] || die "plan $1 failed (rc=$rc, $WORK/plan-$1.log); the copy was not written"
}

do_convert() {
    variant "$1"
    [ ! -f "$WORK/$1/.converted" ] || die "$WORK/$1 is already converted: run verify $1, or delete $WORK/$1 to start again"
    do_plan "$1"
    say "convert $1 (log $WORK/convert-$1.log)"
    local t0=$SECONDS rc=0
    convert "$1" "$WORK/convert-$1.log" || rc=$?
    tail -15 "$WORK/convert-$1.log"
    [ $rc = 0 ] || die "convert $1 failed (rc=$rc): the copy may be half written, delete $WORK/$1 before trying again"
    touch "$WORK/$1/.converted"
    echo "converted in $(( (SECONDS - t0) / 60 )) min"
    do_verify "$1"
}

do_verify() {
    variant "$1"
    local v=$1 copy="$WORK/$1/$BASE"
    [ -f "$copy" ] || die "no $copy"
    [ -f "$WORK/model.planes" ] || die "run list first"
    say "verify $v"
    radinfo "$copy" -v > "$WORK/$v/copy.list"
    radinfo "$copy" --planes '*' > "$WORK/$v/copy.planes"
    python3 -I "$G7/mtp_recipe.py" check "$v" "$WORK/model.list" "$WORK/$v/copy.list"
    REPL=(); while read -r g; do REPL+=(--replaced "$g"); done < <(python3 -I "$G7/mtp_recipe.py" replace "$v")
    python3 -I "$G7/verify_planes.py" "$MODEL" "$WORK/model.planes" "$copy" "$WORK/$v/copy.planes" \
        "${REPL[@]}" $([ -n "${FULL:-}" ] || echo --quick)
    python3 -I "$G7/mtp_recipe.py" sizes "$WORK/$v/copy.list" | tee "$WORK/$v/sizes.txt"
    sha_check "after-$v"
    echo
    echo "for the G9 sitting:  DRAFTER_MODEL=${copy#"$REPO"/}   (DRAFTER_CONFIG empty)"
    echo "warm it first:       cat ${copy#"$REPO"/} > /dev/null"
}

do_punch() {
    variant "$1"
    local copy="$WORK/$1/$BASE" n=0 off len
    while read -r off len; do
        [[ $off =~ ^[0-9]+$ ]] || continue
        fallocate --punch-hole --offset "$off" --length "$len" "$copy"; n=$((n + len))
    done < <(radinfo "$copy" --unreferenced)
    echo "punched $(( n / 1048576 )) MiB out of $copy"
}

case "${1:-}" in
    check) do_check ;;
    list) do_list ;;
    fetch) do_fetch ;;
    skel) do_skel ;;
    plan) do_plan "${2:-}" ;;
    convert) do_convert "${2:-}" ;;
    verify) do_verify "${2:-}" ;;
    punch) do_punch "${2:-}" ;;
    variants) python3 -I "$G7/mtp_recipe.py" variants ;;
    all) variant "${2:-}"; do_check; do_list; do_fetch; do_skel; do_convert "$2" ;;
    *) sed -n '2,24p' "$0"; exit 2 ;;
esac
