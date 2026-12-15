"""Reporting admission must not mutate replay/policy storage or collective layouts."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dex_scale.lifecycle.info_schema import InfoSchemaMailbox, LearnerInfoSchema, extend_info_schema
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.learner_stop import LearnerStop
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers.tensor_store import TensorStore
from dex_scale.rollouts.episode import counted_info_tensor_specs
from tests.test_task_metrics import _learner


def _specs(name):
    return counted_info_tensor_specs({name: {
        'shape': (), 'dtype': 'float32', 'is_scalar_aggregate': True,
    }})


def _storage(specs, shard=0):
    store = TensorStore('test_info_schema', 2, 4, device='cpu')
    store.create_core_tensors(obs_shape=(3,), action_shape=(2,))
    store._ipc_server = Mock()
    store.publish_info_tensors(store.prepare_info_tensors(specs))
    reader = SharedSlotBuffer.__new__(SharedSlotBuffer)
    reader._info_specs = dict(specs)
    reader._scalar_aggregate_names = {f"info_{name}" for name in specs}
    storage = SimpleNamespace(tensor_store=store, shard_index=shard)
    reader.storage = storage
    return storage, reader


def _session(path, name):
    session = LearnerSession(name, directory=path)
    generation = session.begin()
    session.publish_ready(generation)
    return session, generation


def test_only_additive_scalar_declarations_are_allowed():
    base = _specs('score')
    assert extend_info_schema(base, _specs('height')) == {**base, **_specs('height')}
    with pytest.raises(ValueError, match='existing declaration'):
        extend_info_schema(base, {'score': {**base['score'], 'dtype': 'float64'}})
    for spec in ({'shape': (4,), 'dtype': 'float32', 'is_scalar_aggregate': True},
                 {'shape': (), 'dtype': 'float32', 'is_scalar_aggregate': False}):
        with pytest.raises(ValueError, match='scalar logging fields only'):
            extend_info_schema(base, {'payload': spec})
    with pytest.raises(ValueError, match='missing divisor'):
        extend_info_schema(base, {'bad': {'shape': (), 'dtype': 'float32', 'is_scalar_aggregate': True,
                                        'report_as': {'name': 'Info/bad', 'divide_by': 'absent'}}})
    # JSON round trips do not change the meaning of shapes.
    json_specs = {key: {**value, 'shape': []} for key, value in base.items()}
    assert extend_info_schema(base, json_specs) == base


def test_requests_are_generation_scoped_and_do_not_replace_replay(tmp_path):
    session, generation = _session(tmp_path, 'admit')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        storage, reader = _storage(_specs('score'))
        handler = LearnerInfoSchema(storage, reader, _specs('score'), mailbox)
        before = {k: (v, v.data_ptr()) for k, v in storage.tensor_store.get_all_tensors().items()}
        operation = mailbox.submit(_specs('height'))
        assert mailbox.result(operation) is None
        handler.process(lambda value: [value])
        assert mailbox.result(operation) == handler.specs
        assert mailbox.requests() == {}
        assert set(reader._info_specs) == set(handler.specs)
        for key, (tensor, address) in before.items():
            assert storage.tensor_store.get_all_tensors()[key] is tensor
            assert tensor.data_ptr() == address
        assert handler.pending(session.read().info_revision) == 0
        session.invalidate(generation)
        with pytest.raises(RuntimeError, match='not ready'):
            mailbox.submit(_specs('later'))
        assert mailbox.requests() == {}
    finally:
        session.release_owner()


def test_rejected_proposal_keeps_the_learner_and_valid_admissions(tmp_path):
    session, generation = _session(tmp_path, 'reject')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        base = _specs('score')
        storage, reader = _storage(base)
        handler = LearnerInfoSchema(storage, reader, base, mailbox)
        rejected = mailbox.submit({'score': {**base['score'], 'dtype': 'float64'}})
        accepted = mailbox.submit(_specs('height'))
        handler.process(lambda value: [value])
        with pytest.raises(ValueError, match='existing declaration'):
            mailbox.result(rejected)
        assert mailbox.result(accepted) == handler.specs
        assert handler.specs['score'] == base['score']
        assert session.read().state == 'ready'
    finally:
        session.release_owner()


def _schema_rank(rank, world, directory, rendezvous, fail_phase):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=30))
    stop = None
    try:
        node = rank % 2
        session = LearnerSession(f'node{node}', directory=directory)
        generation = session.read().generation
        mailbox = InfoSchemaMailbox(session, generation)
        base = _specs('score')
        if rank % 2:
            base = dict(reversed(list(base.items())))
        storage, reader = _storage(base, shard=rank // 2)
        handler = LearnerInfoSchema(storage, reader, base, mailbox)
        if fail_phase == 'prepare' and rank == 0:
            storage.tensor_store.prepare_info_tensors = Mock(side_effect=RuntimeError('allocation refused'))
        elif fail_phase == 'commit' and rank == 0:
            storage.tensor_store.publish_info_tensors = Mock(side_effect=RuntimeError('export refused'))
        elif fail_phase == 'receipt' and rank == 1:
            mailbox.finish = Mock(side_effect=OSError('receipt write refused'))
        stop = LearnerStop(session, generation, distributed=True)
        stop.info_schema = handler
        if fail_phase:
            message = {'prepare': 'allocation failed before commit', 'commit': 'commit failed',
                       'receipt': 'receipt publication failed'}[fail_phase]
            with pytest.raises(RuntimeError, match=message):
                stop.requested()
            if fail_phase == 'prepare':
                assert 'info_height' not in storage.tensor_store.extra_tensors
                assert handler.specs == base
        else:
            assert not stop.requested()
            assert 'height' in handler.specs
            values = {f'info_{key}': torch.zeros(2) for key in handler.specs}
            if rank == world - 1:
                values['info_height'][0] = 8
                values['info_height/contributed_rows'][0] = 1
            learner = _learner()
            learner.distributed = True
            result, _ = learner._reduce_episode_metrics(handler.specs, values, rank + 1, (0, 0))
            assert result['Info/height'] == 8
            if rank == 0:
                mailbox.submit(_specs('depth'))
            dist.barrier()
            assert not stop.requested()
            assert 'depth' in handler.specs
            # Steady-state votes do not run a schema collective or inspect files.
            handler.process = Mock(side_effect=AssertionError('unexpected schema update'))
            assert not stop.requested()
        dist.barrier()
    finally:
        if stop is not None:
            stop.close()
        dist.destroy_process_group()


@pytest.mark.parametrize('world,fail_phase', [(2, None), (3, None), (3, 'prepare'), (3, 'commit'), (3, 'receipt')])
def test_cohort_agrees_before_a_sparse_field_is_reported(tmp_path, world, fail_phase):
    sessions = [_session(tmp_path, f'node{node}') for node in range(2)]
    try:
        mailbox = InfoSchemaMailbox(*sessions[1])
        operation = mailbox.submit(_specs('height'))
        mp.spawn(_schema_rank, args=(world, tmp_path, f'file://{tmp_path / "rendezvous"}', fail_phase),
                 nprocs=world, join=True)
        if not fail_phase:
            assert 'height' in mailbox.result(operation)
        else:
            assert mailbox.result(operation) is None
    finally:
        for session, _ in sessions:
            session.release_owner()


def test_pending_schema_is_held_during_learner_resize(tmp_path):
    session, generation = _session(tmp_path, 'held')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        storage, reader = _storage(_specs('score'))
        handler = LearnerInfoSchema(storage, reader, _specs('score'), mailbox)
        handler.acknowledge_hold = Mock()
        handler.hold = 'resize2'
        stop = LearnerStop(session, generation, distributed=False)
        stop.info_schema = handler
        request = mailbox.submit(_specs('height'))
        assert not stop.requested()
        assert not stop.requested()
        handler.acknowledge_hold.assert_called_once_with('resize2', handler.specs)
        assert mailbox.result(request) is None
        assert 'info_height' not in storage.tensor_store.extra_tensors
        handler.hold = None
        assert not stop.requested()
        assert 'height' in mailbox.result(request)
    finally:
        session.release_owner()


def test_whole_horizon_reads_new_info_without_changing_replay_layout(tmp_path):
    import numpy as np

    session, generation = _session(tmp_path, 'horizon')
    try:
        storage, reader = _storage(_specs('score'))
        mailbox = InfoSchemaMailbox(session, generation)
        handler = LearnerInfoSchema(storage, reader, _specs('score'), mailbox)
        mailbox.submit(_specs('height'))
        handler.process(lambda value: [value])
        storage.tensor_store.extra_tensors['info_height'].fill_(9)
        storage.scalar_contributions = lambda *_: 1
        storage.slots_per_shard = 4
        storage.config = SimpleNamespace(timesteps=2, extra_tensors=[])
        storage.is_dict_obs = False
        storage.slot_manager = SimpleNamespace(metadata=SimpleNamespace(
            slot_policy_version=np.zeros(4), slot_times_trained=np.zeros(4),
            slot_transitions_drawn=np.zeros(4)))
        batch = reader._horizon_data(np.array([0, 1]))
        assert batch['info_height'].shape == (2,)
        assert batch['info_height'].tolist() == [9, 9]
        assert batch['observations'].shape == (2, 2, 3)
        assert storage.config.extra_tensors == []
    finally:
        session.release_owner()


def test_collector_keeps_publishing_then_adopts_at_horizon_boundary(tmp_path, monkeypatch):
    from dex_scale.rollouts.base import Rollout
    from dex_scale.rollouts.dex_rl import DexRLRollout

    session, generation = _session(tmp_path, 'collector')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        base = _specs('score')
        storage, reader = _storage(base)
        handler = LearnerInfoSchema(storage, reader, base, mailbox)
        rollout = DexRLRollout.__new__(DexRLRollout)
        rollout.config = {'envs_per_rollout': 4}
        rollout.device = 'cpu'
        rollout._task_metric_sources = rollout._declared_task_metric_sources = ()
        rollout._reward_statistics_store = None
        rollout.info_tensor_specs = base
        rollout.init_scalar_aggregates(base, 2)
        rollout._info_request = (mailbox, mailbox.submit(_specs('height')))
        payloads = []
        rollout.storage = SimpleNamespace(
            config=SimpleNamespace(timesteps=2), attach_info_tensors=Mock(),
            extra_tensor_names=lambda: list(storage.tensor_store.extra_tensors),
            commit_scalar_aggregates=lambda values: payloads.append({key: value.clone() for key, value in values.items()}))

        def collect(agent):
            agent.process_info_tensors_for_buffer({'score': torch.tensor(2.), 'height': torch.tensor(4.)}, 0, {})
            agent.flush_scalar_aggregates_to_buffer()

        monkeypatch.setattr(Rollout, 'collect_rollout', collect)
        rollout.collect_rollout()
        assert 'info_height' not in payloads[0]
        assert payloads[0]['info_score'].sum() == 2
        handler.process(lambda value: [value])
        rollout.collect_rollout()
        assert payloads[1]['info_height'].sum() == 4
        assert payloads[1]['info_height/contributed_rows'].sum() == 1
        rollout.storage.attach_info_tensors.assert_called_once_with(handler.specs)
        assert rollout._info_request is None
    finally:
        session.release_owner()


def test_info_cannot_reclassify_or_zero_a_training_tensor(tmp_path):
    session, generation = _session(tmp_path, 'reserved')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        base = _specs('score')
        storage, reader = _storage(base)
        payload = torch.ones(2, 4)
        storage.tensor_store.extra_tensors['info_height'] = payload
        handler = LearnerInfoSchema(storage, reader, base, mailbox)
        operation = mailbox.submit(_specs('height'))
        handler.process(lambda value: [value])
        with pytest.raises(ValueError, match='collide with training storage'):
            mailbox.result(operation)
        assert 'height' not in reader._info_specs
        assert storage.tensor_store.extra_tensors['info_height'] is payload
        assert torch.all(payload == 1)
    finally:
        session.release_owner()


def test_info_attachment_does_not_hold_the_replay_allocator_lock():
    from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

    storage = SharedGPUStorage.__new__(SharedGPUStorage)
    storage.role = 'writer'
    storage.refresh_membership = Mock()
    storage.metadata = Mock()
    storage.metadata.__enter__ = Mock(side_effect=AssertionError('IPC must not hold allocator lock'))
    storage.metadata.__exit__ = Mock()
    replay = torch.ones(2, 4)
    fields = {'info_height': torch.zeros(2)}
    store = SimpleNamespace(attach_info_tensors=Mock(return_value=fields))
    storage._shard_stores = [store]
    storage.shard_tensors = [{'observations': replay}]
    storage.attach_info_tensors(_specs('height'))
    assert storage.shard_tensors[0]['observations'] is replay
    assert storage.shard_tensors[0]['info_height'] is fields['info_height']


@pytest.mark.parametrize('dtype', ['float16', 'int32'])
def test_admitted_scalar_keeps_its_declared_collector_dtype(dtype):
    from dex_scale.rollouts.base import Rollout

    specs = _specs('value')
    specs['value']['dtype'] = dtype
    specs = extend_info_schema({}, specs)
    rollout = SimpleNamespace(device='cpu')
    Rollout.init_scalar_aggregates(rollout, specs, 2)
    values = rollout.local_scalar_aggregates['value']
    assert values.dtype == getattr(torch, dtype)
    if dtype == 'int32':
        values[0] = 16777217  # The old float32 fallback silently rounded this.
        assert values[0].item() == 16777217


def test_proposal_arriving_during_commit_is_processed_at_next_boundary(tmp_path):
    session, generation = _session(tmp_path, 'late_proposal')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        base = _specs('score')
        storage, reader = _storage(base)
        handler = LearnerInfoSchema(storage, reader, base, mailbox)
        first = mailbox.submit(_specs('height'))
        late = []
        prepare = storage.tensor_store.prepare_info_tensors

        def prepare_with_late_request(specs):
            if not late:
                late.append(mailbox.submit(_specs('depth')))
            return prepare(specs)

        storage.tensor_store.prepare_info_tensors = prepare_with_late_request
        handler.process(lambda value: [value])
        assert 'height' in mailbox.result(first)
        assert mailbox.result(late[0]) is None
        assert 'depth' not in handler.specs
        assert handler.pending(session.read().info_revision) == 1
        handler.process(lambda value: [value])
        assert 'depth' in mailbox.result(late[0])
        assert handler.pending(session.read().info_revision) == 0
    finally:
        session.release_owner()


def test_duplicate_collector_proposals_preserve_existing_aggregate_values(tmp_path):
    session, generation = _session(tmp_path, 'duplicate_proposals')
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        base = _specs('score')
        storage, reader = _storage(base)
        handler = LearnerInfoSchema(storage, reader, base, mailbox)
        first = mailbox.submit(_specs('height'))
        handler.process(lambda value: [value])
        mailbox.result(first)
        values = storage.tensor_store.extra_tensors['info_height']
        values.fill_(7)
        previous = {name: tensor.data_ptr() for name, tensor in storage.tensor_store.get_all_tensors().items()}
        requests = [mailbox.submit(_specs('height')) for _ in range(3)]
        handler.process(lambda value: [value])
        for request in requests:
            assert mailbox.result(request) == handler.specs
        assert mailbox.requests() == {}
        assert storage.tensor_store.extra_tensors['info_height'] is values
        assert values.tolist() == [7, 7]
        assert previous == {name: tensor.data_ptr() for name, tensor in storage.tensor_store.get_all_tensors().items()}
    finally:
        session.release_owner()


def test_unused_schema_mailbox_creates_no_generation_directory(tmp_path: Path) -> None:
    session, generation = _session(tmp_path, "unused")
    try:
        mailbox = InfoSchemaMailbox(session, generation)
        assert mailbox.requests() == {}
        assert not mailbox.directory.exists()
    finally:
        session.release_owner()
