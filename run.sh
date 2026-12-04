#!/usr/bin/env bash
# Run a command inside the FEniCSx container with this folder mounted at /work.
# Usage: ./run.sh python3 scripts/single_cut_buckling.py
# The FFCx JIT cache is kept in .cache/ so compiled forms survive between runs.
# On Linux the container runs as you (--user), so the files it writes belong to you, not to
# root; KIRISMILES_DOCKER_USER overrides this as in scripts/kirigami_cli.py docker_user_args().
cd "$(dirname "$0")"
HERE="$(pwd -W 2>/dev/null || pwd)"
mkdir -p .cache
USER_ARGS=()
if [ -n "${KIRISMILES_DOCKER_USER+set}" ]; then
  case "$KIRISMILES_DOCKER_USER" in
    ""|root) ;;
    *) USER_ARGS=(--user "$KIRISMILES_DOCKER_USER" -e HOME=/tmp) ;;
  esac
elif [ "$(uname -s)" = Linux ] && ! docker info --format '{{json .SecurityOptions}}' 2>/dev/null | grep -q rootless; then
  USER_ARGS=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
fi
MSYS_NO_PATHCONV=1 exec docker run --rm --init --label kirigami=1 "${USER_ARGS[@]}" \
  -v "$HERE:/work" -v "$HERE/.cache:/kcache/fenics" -e XDG_CACHE_HOME=/kcache -w /work \
  -e PYTHONPATH=/work:/usr/local/dolfinx-real/lib/python3.12/dist-packages:/usr/local/lib \
  -e OMP_NUM_THREADS=1 dolfinx/dolfinx:v0.9.0 "$@"
