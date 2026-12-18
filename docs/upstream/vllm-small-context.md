# A small-context vLLM 0.11.0 test failure

In the first offline AR pilot the public vLLM 0.11.0 runner on RTX 3090 failed
while copying sampled IDs to host memory. The companion n-gram run on the same
four-token model completed. Neither run is included in the paired main table.
This is a historical compatibility note, with no assertion about current releases.

The [allocation in v0.11.0](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/worker/gpu_model_runner.py#L438-L442)
uses the model length as its first dimension. The [copy site](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/worker/gpu_model_runner.py#L4156-L4157)
takes a slice based on the number of sampled rows. With context length 32 and
64 concurrent rows, the recorded error reports dimensions 32 and 64.
The [sanitized observation](../../results/v02/lut-vllm-ar-pilot.json) contains
no prompts, host details or model paths.

To reproduce only on an isolated local process, run the [LUT instructions](../LUT.md)
with `--max-model-len 32` on the offline AR command. The first pilot used the
same 4,096 requests and concurrency as the main study. For the main controls,
we reran both AR and n-gram with context length 64. Both completed and are
retained. A local engine process can terminate on the old version. Use the
default length 64 for ordinary canary tests.
