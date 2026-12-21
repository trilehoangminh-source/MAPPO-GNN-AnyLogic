"""Train Ablation C: MAPPO + Tobias base GATv2 (no Edge7) with full-rollout GA512.

Isolated ablation runner that leaves all V17-B source files untouched (preserving
their SHA256 fingerprints). Uses the exact same MAPPO core, V7 PPO stability,
full-rollout gradient accumulation, EventCollector, rewards, seeds, and
curriculum phases as scripts/train.py, changing ONLY the Routing actor from
TrafficRoutingActor (Edge7) to TobiasGraphRoutingActor (base GATv2, 0 edge
features) via install_base_architecture.

Supports reusing a pre-trained dispatch8 snapshot via --joint-dispatch-checkpoint
when initializing joint8 (since dispatch8 uses conventional CollisionFreeRouting
and identical TobiasLinearDispatchActor/V15CentralCritic).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from model_builder import TOBIAS_DISPATCH_MASK_MODE, TOBIAS_JOINT_REWARDS
from stage_policy import PHASES, StagePolicyAdapter, trained_trajectories
from train import (
    PHASE_ORDER,
    _atomic_json,
    _checkpoint,
    _digest,
    _frozen_role_hashes,
    _pick_blueprint,
    _read,
    _verify_lineage,
)
from thesis.mappo.fullrollout_optimizer import enable_fullrollout

VERSION = 'V15_BASE_GATV2_FULLROLLOUT_GA512_ABLATION_V1'
DEFAULT_OUT = ROOT / 'mappo_runs' / 'V15_BASE_GAT_SHORTPATHFIX_V2_SEED43'
MODEL_MODULE = ROOT / 'thesis' / 'mappo' / 'model_architecture.py'
STAGE_MODULE = ROOT / 'scripts' / 'stage_policy.py'
OPTIMIZER_MODULE = ROOT / 'thesis' / 'mappo' / 'fullrollout_optimizer.py'

_EDGE_ONLY_KEYS = ('edge_att_lin', 'edge_msg_lin', 'edge_lin')


def _assert_base_gat_checkpoint(path: Path) -> dict:
    import torch

    data = torch.load(str(path), map_location='cpu', weights_only=True)
    routing_state = data.get('roles', {}).get('routing', {}).get('actor', {})
    edge_keys = [k for k in routing_state if any(tok in k for tok in _EDGE_ONLY_KEYS)]
    if edge_keys:
        raise RuntimeError(
            f'Refusing to load Edge-conditioned checkpoint into base-GAT run: {path} '
            f'(found keys such as {edge_keys[:3]})'
        )
    return data


def build_base_gat_model(
    cfg,
    *,
    model_path,
    fleet_size,
    port,
    device,
    seed,
    max_events,
    sim_seconds=3600,
    checkpoint=None,
    phase='routing8',
):
    """Construct MAPPO with Tobias base GATv2 routing (NO Edge7 features)."""
    if phase not in PHASES or int(fleet_size) != PHASES[phase][0]:
        raise ValueError('Phase/fleet mismatch')
    use_conventional_routing = (phase == 'dispatch8')
    if sim_seconds != 3600 or fleet_size not in (8, 12, 16, 20):
        raise ValueError('Supports 3600s and fleet size 8,12,16,20 only')
    if int(cfg['max_fleetsize']) != 20:
        raise ValueError('Blueprint must have max_fleetsize=20')
    if int(max_events) < 1:
        raise ValueError('max_events must be positive')

    from thesis.envs.matrix import Matrix
    from thesis.mappo.algorithm import MAPPO, MAPPOConfig
    from thesis.mappo.model_architecture import (
        TobiasGraphRoutingActor,
        install_base_architecture,
    )
    from thesis.mappo.ppo_stability import V7Options, enable_v7
    from thesis.mappo.routing_graph import GraphSpec

    os.environ['MAPPO_DISPATCH_MASK_MODE'] = TOBIAS_DISPATCH_MASK_MODE

    env = Matrix(
        model_path=str(Path(model_path).resolve()),
        startport=int(port),
        fleetsize=int(fleet_size),
        fleetsize_upper=None,
        max_fleetsize=20,
        sim_config=dict(TOBIAS_JOINT_REWARDS),
        max_seconds=int(sim_seconds),
        max_steps=int(max_events),
        pseudo_routing=use_conventional_routing,
        pseudo_dispatcher=False,
        routing_agent_death=True,
        death_on_target=False,
        transform_dispatching_partobs=True,
        direction_reward=-0.1,
    )
    try:
        env.reset(seed=int(seed))
        if use_conventional_routing:
            from thesis.envs.behaviors import CollisionFreeRouting, CollisionFreeRoutingHive

            if not isinstance(env.agent_hive, CollisionFreeRoutingHive):
                raise RuntimeError('dispatch8 requires CollisionFreeRoutingHive')
            if any(
                not isinstance(env.agent_behaviors.get(str(i)), CollisionFreeRouting)
                for i in range(int(fleet_size))
            ):
                raise RuntimeError('dispatch8 requires native Tobias router for each AGV')
            if any(str(a).isdigit() and int(a) < 1000 for a in env.agents):
                raise RuntimeError('dispatch8 Routing unexpectedly marked for PPO training')
        elif bool(env.pseudo_routing):
            raise RuntimeError('Learned GAT phase cannot use conventional routing')

        graph = GraphSpec.from_hive(env.agent_hive)
        if cfg.get('graph_fingerprint') and cfg['graph_fingerprint'] != graph.fingerprint:
            raise ValueError('Live AnyLogic graph differs from blueprint')

        obs_space = env.observation_space(env.agent_selection)
        gs = env.get_mappo_state()
        if int(obs_space['agvs'].shape[0]) != 20 or int(gs['agvs'].shape[0]) != 20:
            raise ValueError('Expected 20 padded physical AGV slots across all curriculum stages')
        if int(obs_space['stat'].shape[0]) != int(gs['stat'].shape[0]):
            raise ValueError('Station actor/global state row count mismatch')

        station_slots = int(gs['stat'].shape[0])
        feat = int(gs['agvs'].shape[-1])
        roles = {
            'routing': (obs_space, 5),
            'dispatch_front': (obs_space, station_slots),
            'dispatch_rear': (obs_space, station_slots),
        }

        mcfg = MAPPOConfig(
            gamma=float(cfg['gamma']),
            gae_lambda=float(cfg['gae_lambda']),
            clip_epsilon=float(cfg['clip']),
            actor_lr=float(cfg['lr']),
            critic_lr=float(cfg['lr']),
            epochs=int(cfg['epochs']),
            mini_batches=int(cfg['mini_batches']),
            hidden=32,
            routing_backbone='pooled',
            dispatch_backbone='pooled',
            env_type='matrix',
            two_fleets=True,
        )
        model = MAPPO(roles, feat, mcfg, device=str(device))
        arch = install_base_architecture(model, obs_space, feat, graph)
        if type(model.roles['routing'].actor) is not TobiasGraphRoutingActor:
            raise RuntimeError(
                'Ablation C requires TobiasGraphRoutingActor (base GATv2, no edge features)'
            )
        enable_v7(model, V7Options(**dict(cfg['ppo_v7_options'])))

        if checkpoint is not None:
            ck_path = Path(checkpoint).resolve()
            _assert_base_gat_checkpoint(ck_path)
            model.load(str(ck_path))
            arch['checkpoint_transfer'] = 'v15_base_gat_strict_load_all_states'

        if getattr(model.roles['routing'].actor, '_b3_guide_dist', False):
            raise RuntimeError('Unexpected Dijkstra policy wrapper')
        if type(model).__name__ != 'MAPPO':
            raise RuntimeError('Expected UNGUIDED MAPPO')

        return env, model, graph, dict(
            arch,
            edge_features=[],
            edge_attention_conditioned=False,
            edge_message_conditioned=False,
            traffic_from_actor_observation=False,
            station_slots=station_slots,
            global_feature_dim=feat,
            padded_agv_slots=20,
            sim_seconds=3600,
            guide_strength=0.0,
            native_conventional_routing=use_conventional_routing,
            dispatch_mask_mode=TOBIAS_DISPATCH_MASK_MODE,
            routing_controller=(
                'tobias_collision_free_reservation'
                if use_conventional_routing
                else 'tobias_base_gatv2'
            ),
        )
    except BaseException:
        env.close()
        raise


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=PHASE_ORDER, required=True)
    p.add_argument('--max-episodes', type=int, default=1, help='Max completed EP in THIS phase, beginning from 0')
    p.add_argument('--blueprint', type=Path, default=None)
    p.add_argument('--model', type=Path, default=None, help='AnyLogic RL simulator .zip; overrides blueprint model_file')
    p.add_argument('--output-root', type=Path, default=DEFAULT_OUT)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--port', type=int, default=0, help='Alpyne server port; 0 selects a free port automatically')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--max-events', type=int, default=None)
    p.add_argument('--microbatch-size', dest='max_minibatch', type=int, default=512)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--snapshot-every', type=int, default=10)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--init-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--joint-routing-ep', type=int, default=None, help='For fresh joint8 only: routing8 snapshot episode')
    p.add_argument('--joint-dispatch-ep', type=int, default=None, help='For fresh joint8 only: local dispatch8 snapshot episode')
    p.add_argument(
        '--joint-dispatch-checkpoint',
        type=Path,
        default=None,
        help='For fresh joint8 only: external dispatch8 snapshot .pt to reuse dispatch_front/dispatch_rear strictly',
    )
    p.add_argument(
        '--init-checkpoint',
        type=Path,
        default=None,
        help='Initialize a fresh joint12/joint16/joint20 EP0 from a compatible base-GAT snapshot',
    )
    a = p.parse_args(argv)
    if a.max_episodes < 0 or a.max_minibatch < 1 or a.cpu_threads < 1 or a.snapshot_every < 1 or not 0 <= a.port <= 65535:
        p.error('Invalid episode/minibatch/threads/snapshot/port')
    if a.resume and a.init_only:
        p.error('--resume and --init-only are mutually exclusive')
    if a.init_checkpoint is not None:
        if a.phase not in ('joint12', 'joint16', 'joint20'):
            p.error('--init-checkpoint works only for joint12/joint16/joint20')
        if a.resume:
            p.error('Do not combine --init-checkpoint and --resume')
        if not a.init_checkpoint.is_file():
            p.error('Missing --init-checkpoint file')
    if a.joint_dispatch_ep is not None and a.joint_dispatch_checkpoint is not None:
        p.error('Use either --joint-dispatch-ep or --joint-dispatch-checkpoint, not both')
    has_r = a.joint_routing_ep is not None
    has_d = (a.joint_dispatch_ep is not None) or (a.joint_dispatch_checkpoint is not None)
    if has_r != has_d:
        p.error('Provide BOTH --joint-routing-ep and (--joint-dispatch-ep OR --joint-dispatch-checkpoint)')
    if has_r:
        if a.init_checkpoint is not None:
            p.error('Cannot mix --init-checkpoint and joint8 role-wise sources')
        if a.phase != 'joint8':
            p.error('Role-wise selection is supported for joint8 only')
        if a.resume:
            p.error('On --resume omit --joint-routing-ep/--joint-dispatch-*')
        if a.joint_routing_ep < 1:
            p.error('--joint-routing-ep must be positive')
        if a.joint_dispatch_ep is not None and a.joint_dispatch_ep < 1:
            p.error('--joint-dispatch-ep must be positive')
        if a.joint_dispatch_checkpoint is not None and not a.joint_dispatch_checkpoint.is_file():
            p.error('Missing --joint-dispatch-checkpoint file')
    return a


def preflight(a):
    blueprint = _pick_blueprint(a.blueprint)
    if not blueprint.exists():
        raise FileNotFoundError(blueprint)
    cfg = _read(blueprint)
    keys = (
        'max_fleetsize', 'hidden', 'model_file', 'seed', 'gamma',
        'gae_lambda', 'clip', 'lr', 'epochs', 'mini_batches', 'ppo_v7_options',
    )
    missing = [x for x in keys if x not in cfg]
    if missing:
        raise ValueError('Blueprint missing: ' + repr(missing))
    if int(cfg['max_fleetsize']) != 20:
        raise ValueError('Must reuse blueprint with max_fleetsize=20')
    assert 'reward_part_completed' not in TOBIAS_JOINT_REWARDS
    if a.seed is None:
        a.seed = int(cfg['seed'])
    if a.max_events is None:
        a.max_events = int(cfg.get('max_events', 100000))
    if a.max_events < 1:
        raise ValueError('max-events must be positive')
    if int(cfg['mini_batches']) != 1:
        raise ValueError('Full-rollout requires blueprint mini_batches=1')
    model = Path(a.model or cfg['model_file']).resolve()
    if not model.is_file():
        raise FileNotFoundError('AnyLogic model .zip missing: ' + str(model) + '; use --model PATH')

    fingerprints = {
        'architecture': _digest(MODEL_MODULE),
        'ablation_runner': _digest(Path(__file__).resolve()),
        'staged_policy': _digest(STAGE_MODULE),
        'full_rollout_optimizer': _digest(OPTIMIZER_MODULE),
        'ppo_algorithm': _digest(ROOT / 'thesis' / 'mappo' / 'algorithm.py'),
        'ppo_stability': _digest(ROOT / 'thesis' / 'mappo' / 'ppo_stability.py'),
        'event_collector': _digest(ROOT / 'thesis' / 'mappo' / 'collector.py'),
        'matrix_environment': _digest(ROOT / 'thesis' / 'envs' / 'matrix.py'),
        'behaviors': _digest(ROOT / 'thesis' / 'envs' / 'behaviors.py'),
        'alpyne_bridge': _digest(ROOT / 'thesis' / 'envs' / 'alpyne_bridge.py'),
        'reward_config': hashlib.sha256(json.dumps(TOBIAS_JOINT_REWARDS, sort_keys=True).encode()).hexdigest(),
    }
    p_idx = PHASE_ORDER.index(a.phase)
    out = a.output_root.resolve() / a.phase
    return cfg, blueprint, model, fingerprints, out, p_idx


def _meta(a, cfg, blueprint, model, fingerprints, phaseidx):
    return dict(
        version=VERSION,
        phase=a.phase,
        phase_index=phaseidx,
        fleet_size=PHASES[a.phase][0],
        active_roles=list(PHASES[a.phase][1]),
        sim_seconds=3600,
        base_seed=a.seed,
        max_events=a.max_events,
        device=a.device,
        max_minibatch=a.max_minibatch,
        cpu_threads=a.cpu_threads,
        snapshot_every=a.snapshot_every,
        blueprint_sha256=_digest(blueprint),
        blueprint_file=str(blueprint),
        anylogic_sha256=_digest(model),
        model_file=str(model),
        fingerprints=fingerprints,
        architecture='Tobias base GATv2 2x4/32 (no edge features, no mask) + LinFE/CTDE',
        edge_features=[],
        edge_attention_conditioned=False,
        edge_message_conditioned=False,
        edge_dimension=0,
        stationary_occupancy_is_proxy=False,
        traffic_observation_only=False,
        routing_action_mask_applied=False,
        ppo_update_mode='full_rollout_gradient_accumulation',
        ppo_microbatch_size=a.max_minibatch,
        original_tobias_dispatch='random_when_training_routing',
        dispatch_pretraining_router='Tobias native CollisionFreeRouting (time-window reservation)',
        reward_source='Tobias training_disp_rout.ipynb joint configuration',
        reward_part_completed='not overridden (commented in original notebook)',
        ppo_core='unchanged MAPPO + existing V7 stability optimizer',
        phase_train_episode_index_starts_at=0,
        dispatch_mask_mode='tobias_original_union',
    )


def _joint_snapshot_sources(a, expected, run_root):
    if a.joint_routing_ep is None:
        return None
    result = {}

    r_folder = Path(run_root) / 'routing8'
    r_meta = _read(r_folder / 'experiment.json')
    if r_meta.get('phase') != 'routing8' or int(r_meta.get('fleet_size', -1)) != 8:
        raise RuntimeError('Joint8 routing8 source phase/fleet mismatch')
    _verify_lineage(r_meta, expected)
    r_state = _read(r_folder / 'state.json')
    if int(r_state.get('last_episode', 0)) < a.joint_routing_ep:
        raise RuntimeError(f'routing8 has not completed EP{a.joint_routing_ep}')
    r_snap = (r_folder / f'snapshot_ep_{a.joint_routing_ep:04d}.pt').resolve()
    if not r_snap.is_file():
        raise FileNotFoundError('Missing routing8 snapshot: ' + str(r_snap))
    registered = {str(Path(p).resolve()) for p in r_state.get('snapshots', [])}
    if str(r_snap) not in registered:
        raise RuntimeError('routing8 snapshot not registered in state.json: ' + str(r_snap))
    result['routing8'] = dict(
        episode=a.joint_routing_ep,
        checkpoint=str(r_snap),
        checkpoint_sha256=_digest(r_snap),
    )

    if a.joint_dispatch_ep is not None:
        d_folder = Path(run_root) / 'dispatch8'
        d_meta = _read(d_folder / 'experiment.json')
        if d_meta.get('phase') != 'dispatch8' or int(d_meta.get('fleet_size', -1)) != 8:
            raise RuntimeError('Joint8 dispatch8 source phase/fleet mismatch')
        _verify_lineage(d_meta, expected)
        d_state = _read(d_folder / 'state.json')
        if int(d_state.get('last_episode', 0)) < a.joint_dispatch_ep:
            raise RuntimeError(f'dispatch8 has not completed EP{a.joint_dispatch_ep}')
        d_snap = (d_folder / f'snapshot_ep_{a.joint_dispatch_ep:04d}.pt').resolve()
        if not d_snap.is_file():
            raise FileNotFoundError('Missing dispatch8 snapshot: ' + str(d_snap))
        d_reg = {str(Path(p).resolve()) for p in d_state.get('snapshots', [])}
        if str(d_snap) not in d_reg:
            raise RuntimeError('dispatch8 snapshot not registered in state.json: ' + str(d_snap))
        result['dispatch8'] = dict(
            episode=a.joint_dispatch_ep,
            checkpoint=str(d_snap),
            checkpoint_sha256=_digest(d_snap),
            external_reused=False,
        )
    else:
        d_snap = Path(a.joint_dispatch_checkpoint).resolve()
        result['dispatch8'] = dict(
            episode=None,
            checkpoint=str(d_snap),
            checkpoint_sha256=_digest(d_snap),
            external_reused=True,
        )
    return result


def _load_joint_roles(model, sources):
    import torch

    loaded = {}
    for phase, entry in sources.items():
        checkpoint = Path(entry['checkpoint'])
        if _digest(checkpoint) != entry['checkpoint_sha256']:
            raise RuntimeError('Joint8 source checkpoint changed: ' + str(checkpoint))
        if phase == 'routing8':
            loaded[phase] = _assert_base_gat_checkpoint(checkpoint)
        else:
            loaded[phase] = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
        if set(loaded[phase].get('roles', {})) != set(model.roles):
            raise RuntimeError('Unexpected role set in ' + phase + ' source')

    if loaded['routing8'].get('config') != loaded['dispatch8'].get('config'):
        raise RuntimeError('Routing8 and Dispatch8 PPO configs differ')
    if loaded['routing8'].get('config') != asdict(model.cfg):
        raise RuntimeError('Source PPO config differs from current model MAPPOConfig')

    mapping = {'routing': 'routing8', 'dispatch_front': 'dispatch8', 'dispatch_rear': 'dispatch8'}
    for role_name, phase in mapping.items():
        saved = loaded[phase]['roles'][role_name]
        net = model.roles[role_name]
        net.actor.load_state_dict(saved['actor'], strict=True)
        net.critic.load_state_dict(saved['critic'], strict=True)
        net.actor_optimizer.load_state_dict(saved['actor_optimizer'])
        net.critic_optimizer.load_state_dict(saved['critic_optimizer'])
        net.valuenorm.load_state_dict(saved['valuenorm'])

    print(
        '[ABLATION BASE-GAT JOINT8 ROLE TRANSFER] routing from',
        sources['routing8']['checkpoint'],
        '| dispatch front/rear from',
        sources['dispatch8']['checkpoint'],
        flush=True,
    )


def run(argv=None):
    a = parse_args(argv)
    cfg, blueprint, simulator, fingerprints, out, index = preflight(a)
    expected = _meta(a, cfg, blueprint, simulator, fingerprints, index)
    joint_sources = _joint_snapshot_sources(a, expected, out.parent)
    if a.init_checkpoint is not None:
        src = Path(a.init_checkpoint).resolve()
        expected['init_checkpoint'] = str(src)
        expected['init_checkpoint_sha256'] = _digest(src)

    if a.dry_run:
        print('[ABLATION BASE-GAT DRY RUN OK] version=', VERSION, flush=True)
        print(
            '[ABLATION BASE-GAT DRY RUN OK] phase=', a.phase,
            'fleet=', PHASES[a.phase][0],
            'roles=', PHASES[a.phase][1],
            'sim=3600 seconds',
            flush=True,
        )
        print('[ABLATION BASE-GAT DRY RUN OK] Routing=TobiasGraphRoutingActor (base GATv2, NO Edge7, NO mask)', flush=True)
        print('[ABLATION BASE-GAT DRY RUN OK] AnyLogic ZIP=', simulator, flush=True)
        print('[ABLATION BASE-GAT DRY RUN OK] blueprint=', blueprint, flush=True)
        print('[ABLATION BASE-GAT DRY RUN OK] output=', out, flush=True)
        if joint_sources:
            print('[ABLATION BASE-GAT DRY RUN OK] joint8 role-wise sources:', joint_sources, flush=True)
        if a.init_checkpoint is not None:
            print(
                '[ABLATION BASE-GAT DRY RUN OK]', a.phase, 'EP0 source:',
                expected['init_checkpoint'], 'sha256=', expected['init_checkpoint_sha256'],
                flush=True,
            )
        print('[ABLATION BASE-GAT DRY RUN OK] no environment launched and no output modified', flush=True)
        return

    if a.resume:
        actual = _read(out / 'experiment.json')
        _verify_lineage(actual, expected)
        if actual['phase'] != a.phase or actual['fleet_size'] != PHASES[a.phase][0]:
            raise RuntimeError('Resume stage mismatch')
        state = _read(out / 'state.json')
        ck = _checkpoint(state, out)
        if not (out / 'metrics.jsonl').exists():
            raise FileNotFoundError('Missing metrics.jsonl')
        ids = [
            int(json.loads(s)['episode'])
            for s in (out / 'metrics.jsonl').read_text(encoding='utf8').splitlines()
            if s.strip()
        ]
        if ids != list(range(1, int(state['last_episode']) + 1)):
            raise RuntimeError('Metrics/committed checkpoint mismatch, inspect before resuming')
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Output not empty: ' + str(out) + '; use --resume')
        ck = None
        if a.init_checkpoint is not None:
            ck = Path(a.init_checkpoint).resolve()
        elif index > 0 and a.phase != 'dispatch8' and not joint_sources:
            prev = out.parent / PHASE_ORDER[index - 1]
            previous = _read(prev / 'experiment.json')
            _verify_lineage(previous, expected)
            state_previous = _read(prev / 'state.json')
            if int(state_previous['last_episode']) < 1:
                raise RuntimeError('Previous phase must complete at least one episode')
            ck = _checkpoint(state_previous, prev)
        state = dict(
            last_episode=0,
            checkpoint=None,
            checkpoint_sha256=None,
            run_seconds=0.0,
            snapshots=[],
            source_checkpoint=str(ck) if ck else None,
        )

    import numpy as np
    import torch
    from thesis.mappo.collector import EventCollector
    from thesis.mappo.ppo_stability import audit_rollout_roles
    from thesis.mappo.routing_graph import GraphSpec

    os.environ['MAPPO_MAX_MINIBATCH'] = str(a.max_minibatch)
    os.environ['MAPPO_DISPATCH_MASK_MODE'] = TOBIAS_DISPATCH_MASK_MODE
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(a.cpu_threads)
    torch.set_num_threads(a.cpu_threads)
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available; use --device cpu only for offline smoke')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    logging.getLogger('alpyne').setLevel(logging.ERROR)

    env = None
    try:
        if a.init_checkpoint is not None and _digest(ck) != expected['init_checkpoint_sha256']:
            raise RuntimeError('Initial checkpoint changed after preflight')

        env, model, graph, arch = build_base_gat_model(
            cfg,
            model_path=simulator,
            fleet_size=PHASES[a.phase][0],
            port=a.port,
            device=a.device,
            seed=a.seed,
            max_events=a.max_events,
            sim_seconds=3600,
            checkpoint=ck,
            phase=a.phase,
        )
        try:
            arch.update(enable_fullrollout(model, microbatch_size=a.max_minibatch))
        except Exception:
            env.close()
            env = None
            raise

        if a.init_checkpoint is not None:
            loaded_cfg = torch.load(str(ck), map_location='cpu', weights_only=True).get('config')
            if loaded_cfg != asdict(model.cfg):
                raise RuntimeError('Initial checkpoint MAPPOConfig differs from current configuration')
        if joint_sources:
            _load_joint_roles(model, joint_sources)

        if not a.resume:
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(blueprint, out / 'run_config_blueprint.json')
            initial = out / 'initial_ep_0000.pt'
            model.save(str(initial))
            state['checkpoint'] = str(initial.resolve())
            state['checkpoint_sha256'] = _digest(initial)
            expected['architecture_actual'] = arch
            expected['source_checkpoint'] = str(ck) if ck else None
            expected['source_checkpoint_sha256'] = _digest(ck) if ck else None
            if joint_sources:
                expected['joint_role_sources'] = joint_sources
                state['joint_role_sources'] = joint_sources
            _atomic_json(out / 'experiment.json', expected)
            (out / 'metrics.jsonl').touch(exist_ok=False)
            _atomic_json(out / 'state.json', state)
            print('[ABLATION BASE-GAT INITIALIZED]', a.phase, 'EP0', 'src=', ck, flush=True)
        if a.init_only:
            print('[ABLATION BASE-GAT INIT ONLY] No training conducted', flush=True)
            return

        adapter = StagePolicyAdapter(model, a.phase, a.seed)
        collector = EventCollector(adapter, env, stop_mask_mode='baseline')
        phase_number = index

        while state['last_episode'] < a.max_episodes:
            ep = int(state['last_episode']) + 1
            roll_seed = int(a.seed) + phase_number * 100000 + ep - 1
            random.seed(roll_seed)
            np.random.seed(roll_seed)
            torch.manual_seed(roll_seed)
            adapter.rng = np.random.default_rng(roll_seed)
            t0 = time.monotonic()

            paths, meta = collector.episode(seed=roll_seed, train=True, max_event_steps=a.max_events)
            if meta['end_reason'] == 'max_event_steps':
                raise RuntimeError('Max-events truncated rollout. No PPO update.')
            if GraphSpec.from_hive(env.agent_hive).fingerprint != graph.fingerprint:
                raise RuntimeError('Hive graph changed within training')

            selected = trained_trajectories(paths, a.phase)
            observed = {segment[0]['role'] for segment in selected if segment}
            if not observed.intersection(PHASES[a.phase][1]):
                raise RuntimeError('No trainable transitions collected')

            parity = audit_rollout_roles(model, selected, max_per_role=48)
            if any(isinstance(x, dict) and x.get('passed') is False for x in parity.values()):
                raise RuntimeError('PPO rollout logprob mismatch; refusing update')
            frozen_before = _frozen_role_hashes(model, PHASES[a.phase][1])

            updates = model.train(selected)
            if _frozen_role_hashes(model, PHASES[a.phase][1]) != frozen_before:
                raise RuntimeError('A frozen role changed during PPO; aborting commit')
            if set(updates) - set(PHASES[a.phase][1]):
                raise RuntimeError('Unexpected frozen role optimizer updated')

            slot = out / f'rolling_slot_{ep % 2}.pt'
            tmp = out / f'rolling_slot_{ep % 2}.pt.tmp'
            model.save(str(tmp))
            os.replace(tmp, slot)
            elapsed = time.monotonic() - t0

            row = dict(
                version=VERSION,
                phase=a.phase,
                episode=ep,
                fleet_size=PHASES[a.phase][0],
                sim_seconds=3600,
                environment_seed=roll_seed,
                environment=meta,
                ppo_audit=parity,
                policy_updates=updates,
                architectures=arch,
                train_roles=sorted(PHASES[a.phase][1]),
                non_train_actions=(
                    'random_dispatch'
                    if a.phase == 'routing8'
                    else 'tobias_native_collision_free_routing'
                    if a.phase == 'dispatch8'
                    else 'none'
                ),
                reward='Tobias joint notebook, no shaping',
                gat_dijkstra_guidance=False,
                native_conventional_routing=(a.phase == 'dispatch8'),
                dispatch_mask_mode=TOBIAS_DISPATCH_MASK_MODE,
                elapsed_real_seconds=elapsed,
            )
            with (out / 'metrics.jsonl').open('a', encoding='utf8') as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
                f.flush()
                os.fsync(f.fileno())
            state['last_episode'] = ep
            state['checkpoint'] = str(slot.resolve())
            state['checkpoint_sha256'] = _digest(slot)
            state['run_seconds'] = round(float(state['run_seconds']) + elapsed, 2)
            if ep % a.snapshot_every == 0:
                snapshot = out / f'snapshot_ep_{ep:04d}.pt'
                partial = out / f'snapshot_ep_{ep:04d}.pt.tmp'
                shutil.copy2(slot, partial)
                os.replace(partial, snapshot)
                state['snapshots'].append(str(snapshot.resolve()))
            _atomic_json(out / 'state.json', state)
            stats = meta.get('statistics', {})
            print(
                f'[BASE-GAT {a.phase.upper()} EP{ep}] '
                f'AGV={PHASES[a.phase][0]} JobDone={stats.get("jobDone", 0)} '
                f'Block={stats.get("block", 0)} LiveLock={stats.get("liveLock", 0)} '
                f'TargetReached={stats.get("targetReached", 0)} WrongTarget={stats.get("wrongTarget", 0)} '
                f'Reward={meta.get("delivered_reward", 0.0):.2f} '
                f'Updated={sorted(updates)} Elapsed={elapsed:.1f}s',
                flush=True,
            )
    except KeyboardInterrupt:
        print('[ABLATION BASE-GAT INTERRUPTED] Last committed EP', state['last_episode'], flush=True)
    finally:
        if env is not None:
            env.close()
    print('[ABLATION BASE-GAT DONE]', a.phase, 'committed EP', state['last_episode'], 'output', out, flush=True)


if __name__ == '__main__':
    run()
