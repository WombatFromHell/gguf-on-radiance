#!/bin/bash
# tools/pack.sh: build the model pack, the Radiance container the server reads, from the GGUF.
# CPU only, in the stock runtime image: about 20-40 minutes for Flash-Next Coder on an SSD, more on a hard disk. The container is
# limited to 4 GB of RAM (PACK_MEMORY), and PACK_MBPS=N keeps its writes to N MB a second where a full-speed write
# starves the machine (a hard disk behind a virtual machine). About 61 GB written for Flash-Next Coder and 87 GB for Flash-Next.
#
#   tools/pack.sh MODELDIR DONOR.rad [OUT.rad]
#   tools/pack.sh MODELDIR --no-mtp  [OUT.rad]
#
# MODELDIR holds the GGUF's two shards (Flash-Next Coder IQ1_M, or Flash-Next IQ3_S, IQ3_XXS, IQ2_XS or Q2_0) and
# mmproj-Qwen3.8-Flash-Next-BF16.gguf (docs/PACK.md says where from). DONOR.rad is a Radiance container that already
# holds the Flash-Next MTP draft head: tools/fetch_mtp_head.py downloads one (1.6 GB), or a pack this script made
# before. Only the head comes from it: its quantised weights are reused by rad-convert --reuse (tools/changed.py
# keeps it from taking anything else), its plain bf16 weights are copied into the skeleton (norm gains +1,
# tools/drafter.py; a pack of ours already stores them so, and they are then copied as they are).
# --no-mtp packs without the head; the default config (MTP depth 1) then can't draft.
# Q2_0 also needs ple_key-bf16.bin there (tools/fetch_ple_key.py).
# OUT.rad defaults to build/model/qwen3.8-flash-next-coder-iq1_m.rad or qwen3.8-flash-next-BUILD.rad (iq3_s, iq3_xxs,
# iq2_xs, q2_0), the paths the serve scripts read.
#
# Needs tools/build.sh first (build/cmake and build/stub_home). Writes build/pack/: skel/, the logs, and
# donor.list. A plan-only pass runs first, so a rule the plugins refuse stops before anything is written
# (PACK_PLAN=1 stops after it). The
# finished pack is checked for empty weights (tools/check_pack.py).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${RAD_IMAGE:-docker.io/stilldeadcode/radiance:2.10.1}   # RAD_IMAGE: an image whose plugins match this tree's ABI
HOMES=/b/cmake/radiance_home:/b/stub_home:/opt/radiance/share/radiance
die() { echo "pack: $*" >&2; exit 1; }
[ $# -ge 2 ] || die "usage: tools/pack.sh MODELDIR DONOR.rad|--no-mtp [OUT.rad]"
mdir=$(realpath "$1")
gguf=$(ls "$mdir"/*-00001-of-00002.gguf 2>/dev/null || true)
[ "$(wc -l <<< "$gguf")" = 1 ] || die "more than one model in $mdir:"$'\n'"$gguf"
mm=$mdir/mmproj-Qwen3.8-Flash-Next-BF16.gguf
[ -n "$gguf" ] && [ -f "${gguf/00001-of/00002-of}" ] || die "no shards 00001-of-00002 and 00002-of-00002 in $mdir"
[ -f "$mm" ] || die "no mmproj-Qwen3.8-Flash-Next-BF16.gguf in $mdir"
donor=""; [ "$2" = --no-mtp ] || donor=$(realpath "$2")
[ -z "$donor" ] || [ -f "$donor" ] || die "no donor container at $2"
case $(basename "$gguf") in          # the names the serve configs read
  *IQ1_M*) name=qwen3.8-flash-next-coder-iq1_m ;;
  *IQ3_S*) name=qwen3.8-flash-next-iq3_s ;;
  *IQ3_XXS*) name=qwen3.8-flash-next-iq3_xxs ;;
  *IQ2_XS*) name=qwen3.8-flash-next-iq2_xs ;;
  *-Q2_0-*) name=qwen3.8-flash-next-q2_0 ;;
  *) name=$(basename "$gguf" -00001-of-00002.gguf) ;;
esac
out=${3:-$here/build/model/$name.rad}
mkdir -p "$(dirname "$out")"; out=$(realpath "$out")
[ ! -e "$out" ] || die "$out exists; move it aside first (nothing is overwritten)"
[ -d "$here/build/cmake/radiance_home" ] && [ -d "$here/build/stub_home" ] || die "run tools/build.sh first"
work=$here/build/pack; rm -rf "$work/skel"; mkdir -p "$work"

mtp=() dmount=() reuse=()
if [ -n "$donor" ]; then
  echo "== listing the donor's draft head"
  podman run --rm --network none --entrypoint /opt/radiance/bin/rad-info -v "$here/build:/b:ro" \
      -v "$(dirname "$donor"):/d:ro" -e RADIANCE_HOME=$HOMES $IMAGE -v "/d/$(basename "$donor")" > "$work/donor.list"
  n=$(grep -c "blk\.48\.\|mtp\." "$work/donor.list" || true)
  [ "$n" -gt 0 ] || die "the donor lists no draft head (blk.48 / mtp.); see $work/donor.list"
  echo "donor head weights: $n"
  mtp=(--mtp-list "$work/donor.list" --mtp-donor "$donor")
  # A pack made from a GGUF holds the gains with the +1 already in; adding it again leaves a head that drafts nothing.
  if grep -q "^ *source quant  *gguf" "$work/donor.list"; then mtp+=(--mtp-as-is); echo "donor norm gains: copied as they are"; fi
  dmount=(-v "$(dirname "$donor"):/d:ro"); reuse=(--reuse "/d/$(basename "$donor")" --changed /w/changed.txt)
fi

ple=()      # only the Q2_0 GGUF holds the n-gram key projection quantised; its pack takes the bf16 one
[ ! -f "$mdir/ple_key-bf16.bin" ] || ple=(--ple-key "$mdir/ple_key-bf16.bin")
[ "$name" != qwen3.8-flash-next-q2_0 ] || [ ${#ple[@]} -gt 0 ] || die "no ple_key-bf16.bin in $mdir: run python3 tools/fetch_ple_key.py $mdir"
echo "== skeleton"
python3 -I "$here/tools/skeleton.py" "$gguf" "$work/skel" --mmproj "$mm" --src-path "/m/$(basename "$gguf")" "${ple[@]}" "${mtp[@]}"
sh "$here/tools/tok_gate.sh" "$work/skel"

convert() {  # convert LOG [extra rad-convert options]. --no-error: nothing is requantised, so there is no error to report
  local log=$1; shift
  # RAD_CONVERT: a host rad-convert (the SDK image is ABI 51 and cannot load ABI-52 plugins). Same
  # arguments, host paths, no throttle, no donor mount.
  if [ -n "${RAD_CONVERT:-}" ]; then
    env RADIANCE_HOME=${RAD_HOME:-$here/build/cmake/radiance_home:$here/build/stub_home} \
      "$RAD_CONVERT" "$work/skel" --recipe "$work/skel/recipe.txt" --cpu --no-error "${reuse[@]}" \
      -o "$out" "$@" > "$log" 2>&1
    return $?
  fi
  podman run --rm --network none --memory "${PACK_MEMORY:-4g}" --name q4g-pack --entrypoint /opt/radiance/bin/rad-convert \
      -v "$here/build:/b:ro" -v "$work:/w" -v "$mdir:/m:ro" -v "$(dirname "$out"):/o" "${dmount[@]}" \
      -e RADIANCE_HOME=$HOMES $IMAGE \
      /w/skel --recipe /w/skel/recipe.txt --cpu --no-error "${reuse[@]}" -o "/o/$(basename "$out")" "$@" > "$log" 2>&1 & local job=$! last=0 now over
  # PACK_MBPS=N: write at most N MB a second, by pausing the container after each step for as long as that step was over.
  # Time lost to anything else is not caught up: a burst at full speed is what the limit is there to prevent
  while [ -n "${PACK_MBPS:-}" ] && kill -0 $job 2>/dev/null; do
    sleep 1
    now=$(du -B1 "$out" 2>/dev/null | cut -f1 || true); now=${now:-0}
    over=$(( (now - last) / 1000000 / PACK_MBPS - 1 )); last=$now
    if [ "$over" -gt 0 ] && podman pause q4g-pack >/dev/null 2>&1; then sleep "$over"; podman unpause q4g-pack >/dev/null 2>&1 || true; fi
  done
  wait $job
}
echo "== plan (no writes)"
reused=("${reuse[@]}"); reuse=()      # the plan maps every weight to what it reads; only the real run needs the donor
convert "$work/plan.log" --plan-only --sources /w/sources.jsonl || die "the plan was refused; see $work/plan.log"
[ -z "${PACK_PLAN:-}" ] || { echo "the plan is accepted (PACK_PLAN=1: stopping before the conversion); see $work/plan.log"; exit 0; }
if [ -n "$donor" ]; then
  python3 -I "$here/tools/changed.py" "$work/sources.jsonl" "$work/donor.list" "$work/changed.txt" > "$work/reused"
  reuse=("${reused[@]}")
fi
echo "== convert (progress in $work/convert.log)"
convert "$work/convert.log" || die "conversion failed; see $work/convert.log"

if [ -n "$donor" ]; then   # the head's quantised weights and nothing else (--changed, above)
  want=$(cat "$work/reused"); got=$(sed -n 's/^I --reuse: \([0-9]*\) weight.*/\1/p' "$work/convert.log")
  [ "$got" = "$want" ] || die "${got:-no} weights were copied from the donor, expected $want: don't use $out"
fi
podman run --rm --network none --entrypoint /opt/radiance/bin/rad-info -v "$here/build:/b:ro" \
    -v "$(dirname "$out"):/r:ro" -e RADIANCE_HOME=$HOMES $IMAGE -v "/r/$(basename "$out")" > "$work/pack.list"
h=$(grep -c "blk\.48\.\|mtp\." "$work/pack.list" || true)
echo "packed $out ($(du -h "$out" | cut -f1)); draft head weights: $h"
[ -z "$donor" ] || [ "$h" -gt 0 ] || die "the pack has no draft head; see $work/convert.log"
python3 -I "$here/tools/check_pack.py" "$work/pack.list" "$out" || die "don't use $out"
sha256sum "$out" | tee "$work/pack.sha256"
