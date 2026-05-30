```python
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""End-to-end test for the HCCL weight transfer engine.

This test starts a vLLM server with dummy weights and the HCCL weight transfer
backend enabled, then runs the trainer side of an RLHF-style weight sync from a
separate NPU. It verifies that broadcasting the *real* weights of a HuggingFace
model into the running server (via the HTTP control plane + HCCL data plane)
turns the server's nonsense (dummy-weight) generations into coherent output.

Topology (requires 2 NPUs):
- NPU 0: vLLM inference worker (rank 1 in the HCCL group)
- NPU 1: trainer / weight source (rank 0 in the HCCL group)

Refer to ``examples/rl/rlhf_http_hccl.py`` for the end-user workflow.

Run with::

    pytest tests/e2e/multicard/2-cards/test_weight_transfer_hccl.py
"""

import threading

import pytest
import requests
import torch
import torch_npu  # noqa: F401  # registers the NPU backend
from transformers import AutoModelForCausalLM
from vllm.utils.network_utils import get_ip, get_open_port

from tests.e2e.conftest import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"

# Device 0 hosts the inference worker, device 1 hosts the trainer.
INFERENCE_WORLD_SIZE = 1
TRAINER_DEVICE_INDEX = INFERENCE_WORLD_SIZE

PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
]

# HTTP timeouts (seconds). Weight broadcast can take a while for large models.
INIT_TIMEOUT = 120
UPDATE_TIMEOUT = 300
CONTROL_TIMEOUT = 60


def _post(server: RemoteOpenAIServer, route: str, *, json=None, timeout=CONTROL_TIMEOUT):
    response = requests.post(server.url_for(route), json=json, timeout=timeout)
    response.raise_for_status()
    return response


def _generate(client, prompts):
    completions = []
    for prompt in prompts:
        response = client.completions.create(
            model=MODEL_NAME,
            prompt=prompt,
            max_tokens=16,
            temperature=0,
        )
        completions.append(response.choices[0].text)
    return completions


def _collect_weight_metadata(train_model):
    """Collect parameter metadata and size the packed buffer for broadcasting."""
    names: list[str] = []
    dtype_names: list[str] = []
    shapes: list[list[int]] = []
    max_tensor_bytes = 0
    for name, parameter in train_model.named_parameters():
        names.append(name)
        dtype_names.append(str(parameter.dtype).split(".")[-1])
        shapes.append(list(parameter.shape))
        tensor_bytes = parameter.numel() * parameter.element_size()
        max_tensor_bytes = max(max_tensor_bytes, tensor_bytes)

    # Keep the 1 GiB default unless a single tensor needs more (+128 MiB headroom).
    packed_buffer_size_bytes = max(max_tensor_bytes + 128 * 2**20, 2**30)
    return names, dtype_names, shapes, packed_buffer_size_bytes


def _has_lifecycle_endpoints(server: RemoteOpenAIServer) -> bool:
    """Detect whether the server exposes the vLLM-main start/finish endpoints.

    On vLLM main, ``/start_weight_update`` and ``/finish_weight_update`` drive
    the layerwise reload lifecycle. On v0.20.2 these endpoints do not exist and
    ``update_weights`` is self-contained, so a probe returns 404.
    """
    try:
        response = requests.post(
            server.url_for("start_weight_update"),
            json={"is_checkpoint_format": True},
            timeout=CONTROL_TIMEOUT,
        )
    except requests.RequestException:
        return False
    if response.status_code == 404:
        return False
    response.raise_for_status()
    return True


@pytest.mark.skipif(
    torch.npu.device_count() < 2,
    reason="HCCL weight transfer e2e test requires at least 2 NPUs.",
)
def test_hccl_weight_transfer_updates_server_weights():
    port = get_open_port()
    server_args = [
        "--enforce-eager",
        "--load-format",
        "dummy",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--tensor-parallel-size",
        str(INFERENCE_WORLD_SIZE),
        "--max-model-len",
        "1024",
        "--gpu-memory-utilization",
        "0.6",
        "--port",
        str(port),
        "--trust-remote-code",
    ]
    # The dev-mode endpoints (/init_weight_transfer_engine, /update_weights,
    # /pause, /resume, ...) are only registered when VLLM_SERVER_DEV_MODE=1.
    # Pin the server to NPU 0 so the trainer can own NPU 1 exclusively.
    env_dict = {
        "VLLM_SERVER_DEV_MODE": "1",
        "ASCEND_RT_VISIBLE_DEVICES": "0",
        "VLLM_ASCEND_ENABLE_NZ": "0",
    }

    with RemoteOpenAIServer(
        MODEL_NAME,
        vllm_serve_args=server_args,
        server_port=port,
        env_dict=env_dict,
        auto_port=False,
    ) as server:
        client = server.get_client()

        # 1) Baseline generation with dummy weights (expected to be nonsense).
        outputs_before = _generate(client, PROMPTS)
        print(f"Outputs BEFORE weight update: {outputs_before}")

        # 2) Load the real weights on the trainer NPU.
        torch.npu.set_device(TRAINER_DEVICE_INDEX)
        train_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16)
        train_model.to(f"npu:{TRAINER_DEVICE_INDEX}")

        # Import after the server is up so the HCCL engine plugin is registered.
        from vllm_ascend.distributed.weight_transfer.hccl_engine import (
            HCCLTrainerSendWeightsArgs,
            HCCLWeightTransferEngine,
        )

        master_address = get_ip()
        master_port = get_open_port()
        rank_offset = 1
        world_size = INFERENCE_WORLD_SIZE + 1  # workers + trainer

        # 3) Build the HCCL process group on both sides. The server side blocks
        #    until the trainer connects, so kick it off in a background thread.
        init_info = dict(
            master_address=master_address,
            master_port=master_port,
            rank_offset=rank_offset,
            world_size=world_size,
        )
        init_thread = threading.Thread(
            target=_post,
            args=(server, "init_weight_transfer_engine"),
            kwargs={"json": {"init_info": init_info}, "timeout": INIT_TIMEOUT},
        )
        init_thread.start()
        model_update_group = HCCLWeightTransferEngine.trainer_init(
            dict(
                master_address=master_address,
                master_port=master_port,
                world_size=world_size,
            ),
        )
        init_thread.join()

        # 4) Pause generation and start the weight update lifecycle. On vLLM
        #    main this probe also performs the actual /start_weight_update call,
        #    so we must not call it again below.
        _post(server, "pause")
        use_lifecycle = _has_lifecycle_endpoints(server)

        names, dtype_names, shapes, packed_buffer_size_bytes = _collect_weight_metadata(train_model)
        update_info = dict(
            names=names,
            dtype_names=dtype_names,
            shapes=shapes,
            packed=True,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
        )
        if not use_lifecycle:
            # v0.20.2 folds the layerwise reload lifecycle into update_weights.
            update_info["is_checkpoint_format"] = True

        # update_weights blocks on the server while it waits for HCCL broadcasts,
        # so run it in a thread while the trainer produces the data.
        update_thread = threading.Thread(
            target=_post,
            args=(server, "update_weights"),
            kwargs={"json": {"update_info": update_info}, "timeout": UPDATE_TIMEOUT},
        )
        update_thread.start()

        trainer_args = HCCLTrainerSendWeightsArgs(
            group=model_update_group,
            packed=True,
            packed_buffer_size_bytes=packed_buffer_size_bytes,
        )
        HCCLWeightTransferEngine.trainer_send_weights(
            iterator=train_model.named_parameters(),
            trainer_args=trainer_args,
        )
        update_thread.join()

        # 5) Finalize the lifecycle and resume generation.
        if use_lifecycle:
            _post(server, "finish_weight_update")
        _post(server, "resume")

        # 6) Generation after the real weights are loaded.
        outputs_after = _generate(client, PROMPTS)
        print(f"Outputs AFTER weight update: {outputs_after}")

    # The dummy-weight outputs and the real-weight outputs must differ for at
    # least one prompt, proving the weights were actually transferred.
    assert all(text for text in outputs_after), "empty response after weight update"
    assert outputs_before != outputs_after, "weights were not updated via HCCL transfer"
```