# vllm-nemochonk-nano-sm120

Build recipe for `ghcr.io/aexol/vllm-nemochonk-nano-sm120:latest`, a
`linux/amd64` image of the Mistral NemoChonk vLLM fork with its sparse-MQA
capability gate widened to accept SM120 devices.

The Dockerfile overlays the fork's Python tree (commit
`16916ca8d880553d3fa46e40715654c1b6d2f2c3`) onto
`vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`. The fork's
`csrc/` matches that wheel commit, so the build installs no CUDA code.

`main` and `workflow_dispatch` push `:latest` and `:sha-<12>`.
