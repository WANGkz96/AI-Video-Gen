#!/usr/bin/env bash
set -euo pipefail

# Build the same pinned ComfyUI runtime on Packet and Vast. Do not depend on
# whatever ComfyUI revision a provider's base image happens to include.

COMFY_ROOT="${COMFYUI_ROOT:-/workspace/ComfyUI}"
COMFY_PYTHON="${COMFY_PYTHON:-python3}"
COMFY_PORT="${COMFYUI_PORT:-18188}"
DEFAULT_COMFY_REF="5c460d8172fe30761ff67c0df3d5643bb74e0d70"
DEFAULT_LTX_NODE_REF="3bf3ca62595f1764c47d01c35c8e5dfe47e1a88f"
if [ "${AI_VIDEO_GEN_ENABLE_CINEMATIC_LTX:-0}" = "1" ]; then
  DEFAULT_COMFY_REF="5f0d863aa0c52425ff27d48747bc45f9ab83c454"
  DEFAULT_LTX_NODE_REF="ced6bad92b82f90028e1e1fd5a37527302550fc5"
fi
COMFY_REF="${COMFYUI_REF:-${DEFAULT_COMFY_REF}}"
LTX_NODE_REF="${COMFYUI_LTXVIDEO_REF:-${DEFAULT_LTX_NODE_REF}}"
CONVERTER_REF="${COMFYUI_CONVERTER_REF:-bc8538278f82053b3ca10a44d62d02596f8e1a37}"
WORKFLOW_TEMPLATES_REF="${COMFYUI_WORKFLOW_TEMPLATES_REF:-0e5c5efb32ba6f3365d6da07da64aaf668157042}"
LTX_NODE_DIR="${COMFY_ROOT}/custom_nodes/ComfyUI-LTXVideo"
CONVERTER_DIR="${COMFY_ROOT}/custom_nodes/comfyui-workflow-to-api-converter-endpoint"
BLUEPRINT_DIR="${COMFY_ROOT}/blueprints"
I2V_WORKFLOW_NAME="video_ltx2_5_i2v.json"
T2V_WORKFLOW_NAME="video_ltx2_5_t2v.json"
LTX_MODEL_ROOT="${AI_VIDEO_GEN_LTX_MODEL_ROOT:-${COMFY_ROOT}}"

sync_repo() {
  local repo_url="$1"
  local target="$2"
  local ref="$3"
  if [ ! -d "${target}/.git" ]; then
    # The Packet bootstrap creates ComfyUI's persistent model/custom-node
    # directories before this script runs.  `git clone <url> <target>` rejects
    # that otherwise harmless non-empty directory, so initialise the checkout
    # in place.  This also keeps future model caches outside Git's control.
    mkdir -p "${target}"
    git -C "${target}" init -q
    git -C "${target}" remote add origin "${repo_url}"
  else
    git -C "${target}" remote set-url origin "${repo_url}"
  fi
  git -C "${target}" fetch --depth=1 origin "${ref}"
  git -C "${target}" checkout --detach --force FETCH_HEAD
}

if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update
    apt-get install -y --no-install-recommends git curl ca-certificates ffmpeg libgl1 libglib2.0-0 libsndfile1
    rm -rf /var/lib/apt/lists/*
  elif sudo -n true >/dev/null 2>&1; then
    sudo apt-get update
    sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git curl ca-certificates ffmpeg libgl1 libglib2.0-0 libsndfile1
    sudo rm -rf /var/lib/apt/lists/*
  else
    echo "ComfyUI provisioning requires root or passwordless sudo for system packages." >&2
    exit 1
  fi
fi

mkdir -p "${COMFY_ROOT}/custom_nodes" "${BLUEPRINT_DIR}"
sync_repo "https://github.com/comfyanonymous/ComfyUI.git" "${COMFY_ROOT}" "${COMFY_REF}"
sync_repo "https://github.com/Lightricks/ComfyUI-LTXVideo.git" "${LTX_NODE_DIR}" "${LTX_NODE_REF}"
sync_repo "https://github.com/SethRobinson/comfyui-workflow-to-api-converter-endpoint.git" "${CONVERTER_DIR}" "${CONVERTER_REF}"

if [ "${COMFYUI_PACKET_CPU_STFT:-0}" = "1" ]; then
  "${COMFY_PYTHON}" "$(dirname "$0")/patch_comfy_packet_stft.py" "${COMFY_ROOT}/comfy/audio.py"
fi

"${COMFY_PYTHON}" -m pip install --upgrade pip "setuptools<82" wheel
"${COMFY_PYTHON}" -m pip install -r "${COMFY_ROOT}/requirements.txt"
"${COMFY_PYTHON}" -m pip install -r "${LTX_NODE_DIR}/requirements.txt"
# The pinned LTX node revision still imports ``pad`` from Kornia's pyramid
# module. Kornia 0.8.3 removed that re-export, which makes the whole custom
# node pack fail to load (including the otherwise present LTXFloatToInt node).
# Keep the reproducible Packet bootstrap on the last compatible release.
"${COMFY_PYTHON}" -m pip install "kornia<0.8.3"

# Use ComfyUI's stock templates, pinned to one revision. The single-stage
# Lightricks example lacks the latent upscaler and uses an older tiled decode.
for workflow in "${I2V_WORKFLOW_NAME}" "${T2V_WORKFLOW_NAME}"; do
  curl --fail --location --silent --show-error --retry 3 \
    "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/${WORKFLOW_TEMPLATES_REF}/templates/${workflow}" \
    -o "${BLUEPRINT_DIR}/${workflow}.download"
  "${COMFY_PYTHON}" -m json.tool "${BLUEPRINT_DIR}/${workflow}.download" >/dev/null
  mv "${BLUEPRINT_DIR}/${workflow}.download" "${BLUEPRINT_DIR}/${workflow}"
done

# Install dependencies before the API starts, but keep the other CUDA runtime
# absent during standard mixed LongCat generation.
if [ "${COMFYUI_DEFER_START:-0}" = "1" ]; then
  echo "ComfyUI prepared; process start deferred until LongCat releases the GPU."
else
  COMFYUI_ROOT="${COMFY_ROOT}" COMFY_PYTHON="${COMFY_PYTHON}" COMFYUI_PORT="${COMFY_PORT}" \
    AI_VIDEO_GEN_LTX_MODEL_ROOT="${LTX_MODEL_ROOT}" \
    bash "$(dirname "${BASH_SOURCE[0]}")/start_comfyui.sh"
fi
