# syntax=docker/dockerfile:1.7
#
# SM120 overlay for the Mistral NemoChonk fork.
#
# The base image already ships the compiled vLLM built from
# vllm-project/vllm at the wheel commit below. The fork's csrc/ is
# byte-identical to that commit, so no CUDA compile is needed: this image
# installs the fork's Python tree as an editable package on top of the
# precompiled binaries, with the one capability gate widened for SM120.
FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2

ARG FORK_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG FORK_REF=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ARG SRC_DIR=/opt/vllm-nemochonk

USER root

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Fetch exactly the recorded fork commit so a moving fork cannot change the
# image silently; a missing commit fails the build instead of drifting.
RUN set -eux; \
    mkdir -p "$SRC_DIR"; \
    cd "$SRC_DIR"; \
    git init -q; \
    git remote add origin "$FORK_REPO"; \
    git fetch --depth 1 origin "$FORK_REF"; \
    git checkout -q --detach FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "$FORK_REF"; \
    git log -1 --format='fork commit %H %s'

# The only source change: allow SM120 in the sparse-MQA capability gate.
# The greps fail the build when the substitution is a no-op.
RUN set -eux; \
    target="$SRC_DIR/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py"; \
    perl -0pi -e 's/return capability\.major in \(9, 10\)\n/return capability.major in (9, 10, 12)\n/' "$target"; \
    test "$(grep -c 'return capability.major in (9, 10, 12)' "$target")" = "1"; \
    test "$(grep -c 'return capability.major in (9, 10)' "$target")" = "0"; \
    grep -n 'return capability.major in (9, 10, 12)' "$target"

# Install the fork's Python package over the base image's precompiled
# binaries. --no-build-isolation keeps the setuptools pins visible to setup.py.
RUN set -eux; \
    cd "$SRC_DIR"; \
    python3 -m pip install --no-cache-dir \
      'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14'; \
    VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$WHEEL_COMMIT" \
      python3 -m pip install --no-cache-dir -e '.[runai]' --no-build-isolation

# Fail the build unless the installed vLLM is the fork's tree and its patched
# capability gate accepts an SM120 device capability. The editable install puts
# the fork's source tree in place of the base image's installed package, so the
# compiled CUDA extensions must have been extracted from the precompiled wheel
# into that same tree; a source tree without them cannot serve.
RUN set -eux; \
    python3 - <<'PY'
import importlib
import os

import vllm
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQABackend,
)
from vllm.platforms.interface import DeviceCapability

root = os.path.dirname(vllm.__file__)
print("vllm package root:", root)
assert root.startswith("/opt/vllm-nemochonk/"), root

extensions = sorted(
    os.path.relpath(os.path.join(base, name), root)
    for base, _, names in os.walk(root)
    for name in names
    if name.endswith(".so")
)
print(f"compiled extensions ({len(extensions)}):")
for path in extensions:
    print("  " + path)
# The CUDA platform imports _C_stable_libtorch and _moe_C_stable_libtorch; this
# nightly ships no plain vllm._C, so requiring that name would be wrong.
for required in (
    "_C_stable_libtorch.abi3.so",
    "_moe_C_stable_libtorch.abi3.so",
    "cumem_allocator.abi3.so",
    "spinloop.abi3.so",
    "fs_io_C.abi3.so",
    "vllm_flash_attn/_vllm_fa2_C.abi3.so",
):
    assert required in extensions, required
try:
    print(
        "vllm._C_stable_libtorch imported:",
        importlib.import_module("vllm._C_stable_libtorch"),
    )
except Exception as exc:  # noqa: BLE001
    print("vllm._C_stable_libtorch import failed:", repr(exc))

for major in (9, 10, 12):
    assert MistralSparseMQABackend.supports_compute_capability(
        DeviceCapability(major, 0)
    ), major
assert not MistralSparseMQABackend.supports_compute_capability(
    DeviceCapability(11, 0)
)
print("sparse_mqa capability gate accepts SM90, SM100 and SM120")
PY
