"""CPU coverage of attachment ownership around the CUDA IPC boundary."""

import gc
from contextlib import nullcontext
from multiprocessing.connection import Client
from pathlib import Path
from threading import Event
from unittest.mock import Mock, call
from weakref import finalize

import pytest
import torch

from dex_scale.utils import ipc

pytestmark = pytest.mark.replay_buffer


@pytest.fixture
def exports(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, torch.Tensor], Mock, Mock]:
    source = torch.arange(8, dtype=torch.float32)
    tensors = {"observations": source[:4], "alias": source[2:6]}

    def publish(named: dict[str, torch.Tensor]) -> dict:
        return {
            "storages": {1: (publish_mock.call_count,)},
            "tensors": {
                key: {
                    "sid": 1,
                    "shape": tuple(value.shape),
                    "dtype": str(value.dtype),
                    "storage_offset": value.storage_offset(),
                    "stride": tuple(value.stride()),
                }
                for key, value in named.items()
            },
        }

    publish_mock = Mock(side_effect=publish)
    open_mock = Mock(side_effect=lambda *_: source.untyped_storage())
    monkeypatch.setattr(ipc, "publish_cuda_tensors", publish_mock)
    monkeypatch.setattr(ipc, "open_ipc_storage", open_mock)
    # Keep the actual view reconstruction and socket protocol; substitute only
    # the device context because these storage aliases are deliberately on CPU.
    monkeypatch.setattr(ipc.torch.cuda, "device", lambda _: nullcontext())
    return tensors, publish_mock, open_mock


def test_each_attachment_exports_fresh_handles_and_preserves_aliases(
    exports: tuple[dict[str, torch.Tensor], Mock, Mock],
) -> None:
    tensors, publish, opened = exports
    server = ipc.CUDATensorServer(tensors)
    try:
        for count in range(1, 4):
            attached = ipc.request_cuda_tensors(server.address, torch.device("cpu"))
            assert publish.call_count == count
            assert opened.call_count == count, "each shared storage opens once per attachment"
            assert opened.call_args.args[0] == (count,)
            assert (
                attached["observations"].untyped_storage().data_ptr() == attached["alias"].untyped_storage().data_ptr()
            )
            torch.testing.assert_close(attached["observations"], tensors["observations"])
            torch.testing.assert_close(attached["alias"], tensors["alias"])
    finally:
        server.close()


def test_close_removes_endpoint_without_an_extra_export(
    exports: tuple[dict[str, torch.Tensor], Mock, Mock],
) -> None:
    tensors, publish, _ = exports
    server = ipc.CUDATensorServer(tensors)
    address = Path(server.address)
    assert address.exists()
    server.close()
    server.close()
    assert not address.exists()
    publish.assert_not_called()


def test_disconnected_client_releases_unsent_exports_and_service_stays_usable(
    exports: tuple[dict[str, torch.Tensor], Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    tensors, publish, _ = exports
    entered = Event()
    resume = Event()
    released = Event()
    original = publish.side_effect

    def delayed_publish(named: dict[str, torch.Tensor]) -> dict:
        if publish.call_count == 1:
            entered.set()
            assert resume.wait(5), "test did not release the pending export"
        return original(named)

    release = Mock(side_effect=lambda _: released.set())
    publish.side_effect = delayed_publish
    monkeypatch.setattr(ipc, "release_ipc_handle", release)
    server = ipc.CUDATensorServer(tensors)
    try:
        with Client(server.address) as connection:
            connection.send(None)
            assert entered.wait(5), "server did not accept the first client"
        resume.set()
        assert released.wait(5), "disconnected client's exports were not released"
        release.assert_called_once_with((1,))
        attached = ipc.request_cuda_tensors(server.address, torch.device("cpu"))
        torch.testing.assert_close(attached["alias"], tensors["alias"])
        assert publish.call_count == 2
        release.assert_called_once()
    finally:
        resume.set()
        server.close()


def test_partial_attach_failure_releases_only_unopened_references(monkeypatch: pytest.MonkeyPatch) -> None:
    released_by_import: list[tuple[int]] = []

    def open_storage(handle: tuple[int], _: torch.device) -> torch.UntypedStorage:
        if handle == (2,):
            raise RuntimeError("cannot map second storage")
        storage = torch.UntypedStorage(8)
        finalize(storage, released_by_import.append, handle)
        return storage

    release = Mock()
    monkeypatch.setattr(ipc, "open_ipc_storage", open_storage)
    monkeypatch.setattr(ipc, "release_ipc_handle", release)
    payload = {"storages": {1: (1,), 2: (2,), 3: (3,)}, "tensors": {}}
    with pytest.raises(RuntimeError, match="cannot map second storage"):
        ipc.attach_cuda_tensors(payload, torch.device("cpu"))
    gc.collect()
    assert released_by_import == [(1,)], "the successfully opened storage must own its reference"
    assert release.call_args_list == [call((2,)), call((3,))]


def test_export_error_reaches_client_and_service_stays_usable(
    exports: tuple[dict[str, torch.Tensor], Mock, Mock],
) -> None:
    tensors, publish, opened = exports
    original = publish.side_effect

    def fail_first(named: dict[str, torch.Tensor]) -> dict:
        if publish.call_count == 1:
            raise RuntimeError("export unavailable")
        return original(named)

    publish.side_effect = fail_first
    server = ipc.CUDATensorServer(tensors)
    try:
        with pytest.raises(RuntimeError, match="CUDA IPC export failed: export unavailable"):
            ipc.request_cuda_tensors(server.address, torch.device("cpu"))
        opened.assert_not_called()
        attached = ipc.request_cuda_tensors(server.address, torch.device("cpu"))
        torch.testing.assert_close(attached["observations"], tensors["observations"])
        assert publish.call_count == 2
    finally:
        server.close()


def test_partial_publish_failure_releases_already_exported_references(monkeypatch: pytest.MonkeyPatch) -> None:
    tensors = {}
    for number in (1, 2):
        tensor = Mock(spec=torch.Tensor, is_cuda=True, shape=(2,), dtype=torch.float32)
        tensor.storage_offset.return_value = 0
        tensor.stride.return_value = (1,)
        storage = tensor.untyped_storage.return_value
        storage.data_ptr.return_value = number
        storage._share_cuda_.return_value = (number,)
        tensors[str(number)] = tensor
    tensors["2"].untyped_storage.return_value._share_cuda_.side_effect = RuntimeError("cannot export second storage")
    release = Mock()
    monkeypatch.setattr(ipc, "release_ipc_handle", release)
    with pytest.raises(RuntimeError, match="cannot export second storage"):
        ipc.publish_cuda_tensors(tensors)
    release.assert_called_once_with((1,))


def test_info_additions_preserve_existing_exports(exports):
    tensors, publish, _ = exports
    server = ipc.CUDATensorServer(tensors)
    try:
        original = ipc.request_cuda_tensors(server.address, torch.device('cpu'))
        pointer = original['observations'].data_ptr()
        added = tensors['observations'].flatten()[:2]
        server.add_tensors({'info_height': added})
        newer = ipc.request_cuda_tensors(server.address, torch.device('cpu'))
        assert original['observations'].data_ptr() == pointer
        assert newer['observations'].data_ptr() == pointer
        torch.testing.assert_close(newer['info_height'], added)
        with pytest.raises(ValueError, match='Cannot replace'):
            server.add_tensors({'observations': added})
        assert publish.call_count == 2
    finally:
        server.close()


def test_filtered_attachment_exports_only_requested_names(exports):
    tensors, publish, _ = exports
    server = ipc.CUDATensorServer(tensors)
    try:
        attached = ipc.request_cuda_tensors(server.address, torch.device('cpu'), names={'alias'})
        assert set(attached) == {'alias'}
        assert set(publish.call_args.args[0]) == {'alias'}
        torch.testing.assert_close(attached['alias'], tensors['alias'])
        before = publish.call_count
        with pytest.raises(RuntimeError, match='missing'):
            ipc.request_cuda_tensors(server.address, torch.device('cpu'), names={'missing'})
        assert publish.call_count == before  # No tickets exported on invalid requests.
        assert set(ipc.request_cuda_tensors(server.address, torch.device('cpu'))) == set(tensors)
    finally:
        server.close()
