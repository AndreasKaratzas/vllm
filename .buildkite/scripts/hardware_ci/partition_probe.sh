#!/bin/bash
# Throwaway CI probe for the amd-smi secondary-partition thread (rocm-systems#16301/#16302,
# aiter#8224). Read-only: sysfs reads, read-only amd-smi queries, torch device properties.
# Prints "PPROBE <section> key=value" lines and one final "PPROBE_SUMMARY" line. Exits 0.
#
#   Q1/Q2  render node -> device (amdgpu_xcp_* or a PCI function) and the 6 partition
#          attributes on the GPU's (or VF's) function-0 PCI device
#   aiter  the exact path aiter#8224 76f52d0e reads (torch PCI ids -> <dom:bus:dev>.0)
#   Q3     stock amd-smi vs amd-smi built from PR 16302 head and from its merge base
set -u
PR_SHA=${PPROBE_PR_SHA:-refs/pull/16302/head}
BASE_SHA=${PPROBE_BASE_SHA:-f6cca211038c019b7f76c5148267fb0fb2dd46ec}
SDK_DEV=${SDK_DEV:-$(python3 -c 'import os, _rocm_sdk_devel as m; print(os.path.dirname(m.__file__))' 2>/dev/null)}
WORK=${PPROBE_WORK:-${TMPDIR:-/tmp}/pprobe}
ATTRS=(current_compute_partition available_compute_partition
  compute_partition_config/supported_xcp_configs current_memory_partition
  available_memory_partition enforce_isolation)
mkdir -p "$WORK"
shopt -s nullglob
p() { printf 'PPROBE %s\n' "$*"; }
rd() {  # value of a sysfs file, or <absent>/<err:...>
  local v
  [[ -e $1 ]] || { echo "<absent>"; return; }
  v=$(cat -- "$1" 2>&1) || { echo "<err:${v##*: }>"; return; }
  v=${v//$'\n'/ }; v=${v% }; echo "${v// /_}"
}
kv() { local k=$1; shift; printf '%s=%s ' "$k" "$*"; }

echo "--- :mag: partition probe"
p env "$(kv queue "${BUILDKITE_AGENT_META_DATA_QUEUE:-?}")$(kv node "${VLLM_CI_K8S_NODE_NAME:-?}")$(kv job "${BUILDKITE_JOB_ID:-local}")$(kv par "${BUILDKITE_PARALLEL_JOB:-}")$(kv uid "$(id -u)")$(kv kernel "$(uname -r)")$(kv amdgpu "$(rd /sys/module/amdgpu/version)")$(kv render_md "${BUILDKITE_AGENT_META_DATA_RENDER_DEVICES:-}")$(kv sysfs "$(findmnt -n -o FSTYPE,OPTIONS /sys 2>/dev/null | tr ' ' ':')")"
p dev "$(stat -c '%n:%t:%T' /dev/kfd /dev/dri/* 2>&1 | tr '\n' ' ')"
map=""
for d in /sys/class/drm/renderD*; do
  map+="${d##*renderD}:$(basename "$(readlink -f "$d/device")"),"
done
p drm_map "host_render_nodes=${map%,}"

S_BDF="" S_PID="" S_DEV="" S_PARENT="" S_PCCP="" S_PCMP="" S_PISO="" S_OWNCCP="" S_FUNCS="" S_PDEVID=""
for r in /dev/dri/renderD*; do
  m=${r#/dev/dri/renderD}
  devlink=$(readlink -f "/sys/class/drm/renderD$m/device")
  own=""
  for a in "${ATTRS[@]}"; do own+="$(kv "${a##*/}" "$(rd "$devlink/$a")")"; done
  p render "minor=$m device=$devlink $own"
  e=("$devlink"/*); e=("${e[@]##*/}"); entries="${e[*]}"
  p render_dir "minor=$m entries=${entries:0:400}"
  node="" loc="" dom=""
  for n in /sys/class/kfd/kfd/topology/nodes/*; do
    props=$(cat "$n/properties" 2>/dev/null) || continue
    [[ $(awk '$1=="drm_render_minor"{print $2}' <<<"$props") == "$m" ]] || continue
    node=${n##*/}
    loc=$(awk '$1=="location_id"{print $2}' <<<"$props")
    dom=$(awk '$1=="domain"{print $2}' <<<"$props")
    p kfd "minor=$m node=$node location_id=$loc domain=$dom $(awk '$1~/^(simd_count|simd_per_cu|num_xcc|gfx_target_version|device_id|unique_id)$/{printf "%s=%s ", $1, $2}' <<<"$props")"
  done
  if [[ -n $loc ]]; then
    bdf=$(printf '%04x:%02x:%02x.%x' "$dom" $((loc >> 8)) $(((loc >> 3) & 0x1f)) $((loc & 7)))
  else  # fall back to amd-smi's BDF (one GPU per pod)
    bdf=$(amd-smi list --json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["bdf"])' 2>/dev/null)
    p kfd "minor=$m no readable KFD node; amd-smi bdf=${bdf:-none}"
    [[ $bdf =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] || continue
    loc=$((16#${bdf:5:2} << 8 | 16#${bdf:8:2} << 3 | ${bdf:11:1}))
  fi
  parent=${bdf%.*}.0
  pdir=/sys/bus/pci/devices/$parent
  f=(/sys/bus/pci/devices/"${parent%.0}".*); f=("${f[@]##*/}"); funcs="${f[*]}"; funcs=${funcs// /,}
  g=("$pdir"/ip_discovery/die/*/GC/*)
  par=""
  for a in "${ATTRS[@]}"; do
    par+="$(kv "${a##*/}" "$(rd "$pdir/$a")")"
    [[ -e $pdir/$a ]] && par+="$(kv "${a##*/}_mode" "$(stat -L -c %a "$pdir/$a")")"
  done
  p parent "bdf=$bdf partition_id=$((loc & 7)) parent=$parent exists=$([[ -d $pdir ]] && echo 1 || echo 0) pci_functions=$funcs $par"
  p parent_id "parent=$parent vendor=$(rd "$pdir/vendor") device=$(rd "$pdir/device") revision=$(rd "$pdir/revision") class=$(rd "$pdir/class") driver=$([[ -e $pdir/driver ]] && basename "$(readlink -f "$pdir/driver")" || echo none) physfn=$([[ -e $pdir/physfn ]] && echo 1 || echo 0) sriov_totalvfs=$(rd "$pdir/sriov_totalvfs") gc_dirs=${#g[@]}"
  [[ -n $S_BDF ]] && continue
  S_BDF=$bdf S_PID=$((loc & 7)) S_DEV=$(basename "$devlink") S_PARENT=$parent S_FUNCS=$funcs
  S_PCCP=$(rd "$pdir/current_compute_partition") S_PCMP=$(rd "$pdir/current_memory_partition")
  S_PISO=$(rd "$pdir/enforce_isolation") S_OWNCCP=$(rd "$devlink/current_compute_partition")
  S_PDEVID=$(rd "$pdir/device")
done

# aiter#8224 head (76f52d0e chip_info.get_partition_info): torch PCI ids -> <dom:bus:dev>.0.
S_AITER=$(python3 - <<'EOF' 2>&1 | tail -1
import glob, os, torch
d = torch.cuda.current_device()
pr = torch.cuda.get_device_properties(d)
pci = "/sys/bus/pci/devices/%04x:%02x:%02x.0" % (pr.pci_domain_id, pr.pci_bus_id, pr.pci_device_id)
try:
    mode = open(os.path.join(pci, "current_compute_partition")).read().strip() or None
except OSError as e:
    mode = "<%s>" % e.__class__.__name__
n = {"SPX": 1, "DPX": 2, "TPX": 3, "QPX": 4}.get(mode)
if mode == "CPX":
    n = len(glob.glob(os.path.join(pci, "ip_discovery/die/*/GC/*")))
mpc = pr.multi_processor_count
print("arch=%s mpc=%d path=%s mode=%s num_partitions=%s full_chip=%s" % (
    pr.gcnArchName, mpc, pci, mode, n, mpc * n if n else None))
EOF
)
p aiter "$S_AITER"

cat >"$WORK/api.py" <<'EOF'
import json, sys
import amdsmi as a
a.amdsmi_init(a.AmdSmiInitFlags.INIT_AMD_GPUS)
libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libamd_smi" in l})
print("PPROBE api_lib %s file=%s libs=%s" % (sys.argv[1], a.__file__, ",".join(libs)))
for h in a.amdsmi_get_processor_handles():
    out = {"bdf": a.amdsmi_get_gpu_device_bdf(h)}
    for name in ("amdsmi_get_gpu_compute_partition", "amdsmi_get_gpu_memory_partition",
                 "amdsmi_get_gpu_accelerator_partition_profile",
                 "amdsmi_get_gpu_process_isolation"):
        try:
            out[name[15:]] = getattr(a, name)(h)
        except Exception as e:
            out[name[15:]] = "%s:%s" % (e.__class__.__name__, getattr(e, "err_code", e))
    print("PPROBE api %s %s" % (sys.argv[1], json.dumps(out, default=str, separators=(",", ":"))))
a.amdsmi_shut_down()
EOF

smi() {  # smi <label> <amd-smi binary> [env...]: CLI + Python API, one line each
  local tag=$1 bin=$2; shift 2
  p cli "$tag version: $(env "$@" "$bin" version 2>&1 | head -1)"
  p cli "$tag list: $(env "$@" "$bin" list --json 2>&1 | tr -d ' \n')"
  p cli "$tag partition_current: $(env "$@" "$bin" partition --current --json 2>&1 | tr -d ' \n')"
  p cli "$tag static_p: $(env "$@" "$bin" static -p --json 2>&1 | tr -d ' \n')"
  env "$@" python3 -W ignore::DeprecationWarning "$WORK/api.py" "$tag" 2>&1 | sed '/^PPROBE/!s/^/PPROBE api_err '"$tag"' /'
}
first() {  # first value of key $2 in the "$1 partition_current" CLI line
  sed -n "s/.*PPROBE cli $1 partition_current: .*\"$2\":\"\{0,1\}\([A-Za-z0-9/]*\).*/\1/p" "$WORK/out.log" | head -1
}

{
  smi stock "$(command -v amd-smi)"
  if [[ ${PPROBE_BUILD:-1} == 1 ]]; then
    for tag in pr:$PR_SHA base:$BASE_SHA; do
      name=${tag%%:*} sha=${tag#*:} src=$WORK/src-${tag%%:*}
      t0=$SECONDS
      rm -rf "$src" "$WORK/build-$name" "$WORK/inst-$name" && mkdir -p "$src"
      if ! (cd "$src" && git init -q . && git remote add origin https://github.com/ROCm/rocm-systems.git \
          && git config core.sparseCheckout true && git sparse-checkout init --cone \
          && git sparse-checkout set projects/amdsmi \
          && git fetch -q --filter=blob:none --depth 1 origin "$sha" && git checkout -q FETCH_HEAD \
          && { [[ $sha == refs/* ]] || [[ $(git rev-parse HEAD) == "$sha" ]]; }) >"$WORK/fetch-$name.log" 2>&1; then
        p build "$name sha=$sha FETCH_FAILED $(tail -2 "$WORK/fetch-$name.log" | tr '\n' ' ')"; continue
      fi
      t1=$SECONDS
      sha=$(git -C "$src" rev-parse HEAD)
      if ! { cmake -S "$src/projects/amdsmi" -B "$WORK/build-$name" -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_INSTALL_PREFIX="$WORK/inst-$name" -DENABLE_ESMI_LIB=OFF -DBUILD_CUID=OFF -DBUILD_TESTS=OFF \
          -DCMAKE_PREFIX_PATH="${SDK_DEV:-/nonexistent}/lib/rocm_sysdeps" \
          && cmake --build "$WORK/build-$name" -j "$(($(nproc) < 16 ? $(nproc) : 16))" \
          && cmake --install "$WORK/build-$name"; } >"$WORK/build-$name.log" 2>&1; then
        p build "$name sha=$sha BUILD_FAILED $(grep -m3 -iE 'error|not found' "$WORK/build-$name.log" | tr '\n' ' ' | cut -c1-600)"; continue
      fi
      p build "$name sha=$sha ok fetch_s=$((t1 - t0)) build_s=$((SECONDS - t1)) nproc=$(nproc)"
      smi "$name" "$WORK/inst-$name/bin/amd-smi" AMDSMI_LIB_OVERRIDE="$WORK/inst-$name/lib/libamd_smi.so.27" \
        PYTHONPATH="$WORK/inst-$name/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}"
    done
  fi
} 2>&1 | tee "$WORK/out.log"

p summary_src "$(grep -c '^PPROBE' "$WORK/out.log") lines in $WORK/out.log"
printf 'PPROBE_SUMMARY %s\n' "$(kv queue "${BUILDKITE_AGENT_META_DATA_QUEUE:-?}")$(kv node "${VLLM_CI_K8S_NODE_NAME:-?}")$(kv bdf "$S_BDF")$(kv partition_id "$S_PID")$(kv render_device "$S_DEV")$(kv pci_functions "$S_FUNCS")$(kv parent "$S_PARENT")$(kv parent_pci_id "$S_PDEVID")$(kv parent_ccp "$S_PCCP")$(kv parent_cmp "$S_PCMP")$(kv parent_iso "$S_PISO")$(kv own_ccp "$S_OWNCCP")$(kv aiter_mode "$(sed -n 's/.* mode=\([^ ]*\).*/\1/p' <<<"$S_AITER")")$(kv aiter_full_chip "$(sed -n 's/.* full_chip=\([^ ]*\).*/\1/p' <<<"$S_AITER")")$(kv stock_cli "$(first stock accelerator_type)/$(first stock memory)")$(kv base_cli "$(first base accelerator_type)/$(first base memory)")$(kv pr_cli "$(first pr accelerator_type)/$(first pr memory)")"
exit 0
