"""Small IPC admission probe; no simulator or policy training required."""
from pathlib import Path
from uuid import uuid4

import pytest
import torch
import torch.multiprocessing as mp

from dex_scale.replay_buffers.tensor_store import TensorStore
from dex_scale.rollouts.episode import counted_info_tensor_specs

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')]


def _writer(name, pipe, device):
    torch.cuda.set_device(device)
    store = TensorStore(name, 2, 4, create=False)
    store.attach_via_ipc()
    observations = store.get_core_tensor('observations')
    pointer = observations.data_ptr()
    pipe.send('attached')
    try:
        while True:
            specs = pipe.recv()
            if specs is None:
                break
            fields = store.attach_info_tensors({f'info_{name}' for name in specs})
            assert store.get_core_tensor('observations') is observations
            assert observations.data_ptr() == pointer
            for tensor in fields.values():
                tensor.fill_(3)
            torch.cuda.synchronize(store.device)
            del fields, tensor
            pipe.send('written')
    finally:
        del observations
        store.close()
        pipe.send('closed')
        pipe.close()


def test_cuda_info_append_preserves_replay_aliases_and_repeated_attachment():
    torch.cuda.set_device(0)
    baseline = torch.cuda.memory_allocated(0)
    name = f'info_expand_{uuid4().hex}'
    owner = TensorStore(name, 2, 4, device='cuda:0')
    owner.create_core_tensors(obs_shape=(3,), action_shape=(2,))
    owner.enable_cuda_ipc()
    before = {key: tensor.data_ptr() for key, tensor in owner.get_all_tensors().items()}
    context = mp.get_context('spawn')
    parent, child = context.Pipe()
    process = context.Process(target=_writer, args=(name, child, min(torch.cuda.device_count() - 1, 1)))
    process.start()
    child.close()
    try:
        assert parent.poll(60) and parent.recv() == 'attached'
        for index in range(3):
            specs = counted_info_tensor_specs({f'score{index}': {
                'shape': (), 'dtype': 'float32', 'is_scalar_aggregate': True,
            }})
            owner.publish_info_tensors(owner.prepare_info_tensors(specs))
            parent.send(specs)
            assert parent.poll(30) and parent.recv() == 'written'
            for key in specs:
                assert torch.all(owner.get_extra_tensor(f'info_{key}') == 3)
            for key, pointer in before.items():
                assert owner.get_all_tensors()[key].data_ptr() == pointer
            allocated = torch.cuda.memory_allocated(0)
            # Reattaching an unchanged schema must not allocate another owner
            # tensor or replace an already imported writer view.
            for _ in range(5):
                assert owner.prepare_info_tensors(specs) == {}
                parent.send(specs)
                assert parent.poll(30) and parent.recv() == 'written'
                assert torch.cuda.memory_allocated(0) == allocated
        parent.send(None)
        assert parent.poll(30) and parent.recv() == 'closed'
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)
        parent.close()
        owner.close()
        Path(f'/tmp/{name}_cuda_handles.pkl').unlink(missing_ok=True)
    assert torch.cuda.memory_allocated(0) == baseline
