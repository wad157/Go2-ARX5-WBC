"""Launch the original RoboHarness V1 Claude Code harness on Go2+ARX5."""

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

MODEL = 'qwen3.8-flash'
OFFICIAL_COMMIT = 'a0936867e0db7d0ef3eabe10688468edaea190d8'
PLUGIN_PATH = 'harness/v1/claude_code'
REPO = Path(__file__).resolve().parents[3]
SETUP_ROOT = REPO / '.local/go2-arx5-v1' / OFFICIAL_COMMIT
DEFAULT_ACTOR = REPO / 'checkpoints/go2-arx5-wbc-2026-12-01/actor.pt'
ISAAC_PYTHON = Path.home() / '.conda/envs/roboharness-evaluator/bin/python'
PICK_TASK = 'Pick up the object on the floor and hold it above the ground.'
TRANSPORT_TASK = (
    'Find the green cylinder on the floor from the starting location. Walk to it, pick it up, '
    'and retract the arm with the cylinder held. Carry it to the blue tray, place it inside, '
    'then use a fresh camera observation to check that it is resting in the tray.'
)


def read_env(path):
    settings = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            normalized = line.strip().removeprefix('export ')
            if not normalized or normalized.startswith('#'):
                continue
            key, found, value = normalized.partition('=')
            if found and key.isidentifier():
                words = shlex.split(value, comments=True)
                if len(words) <= 1:
                    settings[key] = words[0] if words else ''
    return settings | os.environ.copy()


def model_env(settings):
    direct = settings.get('EMBODIED_ANTHROPIC_BASE_URL') or settings.get('ROBOHARNESS_MODEL_URL')
    chat = (settings.get('QWEN_CHAT_COMPLETIONS_URL') or settings.get('QWEN_OPENAI_URL')
            or settings.get('QWEN_OPENAI_BASE_URL'))
    if chat or settings.get('DASHSCOPE_API_KEY'):
        settings.pop('EMBODIED_ANTHROPIC_BASE_URL', None)
        settings['QWEN_OPENAI_URL'] = chat or 'https://dashscope.aliyuncs.com/compatible-mode/v1'
        key = settings.get('QWEN_API_KEY') or settings.get('DASHSCOPE_API_KEY')
        if key:
            settings['QWEN_API_KEY'] = key
    elif direct:
        settings['EMBODIED_ANTHROPIC_BASE_URL'] = direct.rstrip('/').removesuffix('/v1/messages').removesuffix('/v1')
        # The MaaS gateway accepts the API key as x-api-key or as a Bearer
        # token, but rejects a stale ANTHROPIC_AUTH_TOKEN alongside it.  Use
        # the configured API key for both headers so Claude Code cannot send
        # an expired token inherited from another session.
        key = settings.get('ANTHROPIC_API_KEY') or settings.get('ANTHROPIC_AUTH_TOKEN')
        if key:
            settings['ANTHROPIC_API_KEY'] = key
            settings['ANTHROPIC_AUTH_TOKEN'] = key
    else:
        raise RuntimeError('Configure .local/model.env with the Qwen Messages origin or Chat Completions endpoint.')
    settings['QWEN_MODEL'] = MODEL
    return settings


def probe_qwen(env):
    messages = {'model': MODEL, 'max_tokens': 20, 'messages': [{'role': 'user', 'content': 'OK?'}]}
    headers = {'Content-Type': 'application/json'}
    if base := env.get('EMBODIED_ANTHROPIC_BASE_URL'):
        url = base + '/v1/messages'
        headers['anthropic-version'] = '2023-06-01'
        if key := env.get('ANTHROPIC_API_KEY'):
            headers['x-api-key'] = key
        token = env.get('ANTHROPIC_AUTH_TOKEN')
    else:
        base = env['QWEN_OPENAI_URL'].rstrip('/')
        url = base if base.endswith('/chat/completions') else base + ('/chat/completions' if base.endswith('/v1') else '/v1/chat/completions')
        token = env.get('QWEN_API_KEY')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    try:
        with urlopen(Request(url, json.dumps(messages).encode(), headers), timeout=30) as response:
            reported = json.load(response).get('model', '')
    except HTTPError as exc:
        raise RuntimeError(f'The Qwen endpoint returned HTTP {exc.code}.') from None
    except (URLError, OSError) as exc:
        if isinstance(getattr(exc, 'reason', exc), PermissionError):
            raise RuntimeError('This execution environment blocks outbound network access to Qwen.') from None
        raise RuntimeError('Could not reach the configured Qwen endpoint.') from None
    if not reported.lower().startswith(MODEL):
        raise RuntimeError('The endpoint did not report Qwen3.8-Flash.')
    print(f'Qwen endpoint verified: {reported}')


def official_plugin(destination):
    data = subprocess.run(['git', '-C', str(REPO), 'archive', OFFICIAL_COMMIT, PLUGIN_PATH],
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(destination, filter='data')
    return destination / PLUGIN_PATH


def model_call_count(path):
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('type') != 'assistant':
            continue
        message = event.get('message') or {}
        model = str(message.get('model') or '').lower()
        if model.startswith(MODEL):
            count += sum(block.get('type') == 'tool_use' for block in message.get('content', []))
    return count


def _make_scene(args, output, *, record, live):
    if args.backend == 'isaac':
        from .isaac import IsaacScene
        return IsaacScene(args.actor, output, python=args.isaac_python, gpu=args.gpu, gui=args.gui,
                          record=record, live=live)
    from .scene import Scene
    return Scene(args.actor, output, record=record)


def _isaac_preflight(args):
    from sim.go2_arx5.gpu_guard import GpuError, select_gpu

    if os.environ.get('OMNI_KIT_ACCEPT_EULA') != 'YES':
        raise RuntimeError('Set OMNI_KIT_ACCEPT_EULA=YES if you accept the Isaac Sim license.')
    if not shutil.which(args.isaac_python):
        raise RuntimeError(f'Isaac Sim Python is unavailable at {args.isaac_python}.')
    if not args.no_video and shutil.which('ffmpeg') is None:
        raise RuntimeError('The overview recording needs ffmpeg. Use --no-video to run without recording.')
    try:
        select_gpu(args.gpu, min_free_mib=0, allow_busy=True)
    except GpuError as exc:
        raise RuntimeError(f'Isaac Sim GPU preflight failed for GPU {args.gpu}. Check nvidia-smi and GPU device access.') from exc


def _prepare_isaac(args, output):
    from .isaac import ROOM, URDF
    from .isaac_worker import prepare_robot

    output.mkdir(parents=True, exist_ok=False)
    frames = prepare_robot(URDF, output / 'go2_arx5.import.urdf')
    shutil.copyfile(ROOM, output / 'transport_room.usda')
    (output / 'preparation.json').write_text(json.dumps({
        'room': str(ROOM), 'robot': str(URDF), 'actor': str(args.actor.resolve()),
        'urdf_frames': {name: {'parent': parent, 'position_m': xyz.tolist(),
                               'rpy_rad': orientation.as_euler('xyz').tolist()}
                        for name, (parent, xyz, orientation) in frames.items()},
        'isaac_physics_executed': False,
    }, indent=2) + '\n')


def _smoke_isaac(args, output):
    from .tools import ToolSession

    output.mkdir(parents=True, exist_ok=False)
    scene = _make_scene(args, output, record=False, live=True)
    try:
        tools = ToolSession(scene)
        _, head = tools.capture_head_camera()
        _, wrist = tools.capture_wrist_camera()
        stand_support = scene.loaded_feet
        travel = scene.drive(.20, 0., 0.)
        check = {'head_rgbd': head.path.name, 'wrist_rgbd': wrist.path.name,
                 'initial_target_visible': tools.initial_head, 'feet_support_before_motion': stand_support, 'travel': travel,
                 'model_called': False}
        (output / 'smoke.json').write_text(json.dumps(check, indent=2) + '\n')
        if not travel['ok'] or stand_support != 4 or not tools.initial_head:
            raise RuntimeError(f'The Isaac RGB-D, standing or walking check failed. See {output / "smoke.json"}.')
    finally:
        scene.close()


def run(args, env, output):
    from .v1 import Interface, Server
    from .replay import export_video
    from .live import LiveServer

    try:
        server = Server(args.port)
    except PermissionError:
        raise RuntimeError('This execution environment blocks the V1 loopback HTTP server.') from None
    with server:
        output.mkdir(parents=True, exist_ok=False)
        plugin = official_plugin(output / 'official')
        port = server.server_port
        session_id = f't00p{port}i0-go2-{uuid4().hex[:12]}'
        if shutil.which(args.claude_bin) is None:
            raise RuntimeError('Claude Code is required by the original RoboHarness V1 launcher.')
        v1_python = shutil.which(args.v1_python)
        if v1_python is None:
            raise RuntimeError('Could not find the Python process specified by --v1-python.')
        check = subprocess.run([v1_python, '-c', 'import mcp.server.mcpserver, jsonschema'], capture_output=True)
        if check.returncode:
            raise RuntimeError('Install the official V1 MCP dependencies into --v1-python (mcp 2.1.1 and jsonschema).')
        scene = _make_scene(args, output, record=not args.no_video, live=bool(args.live_port))
        server.interface = Interface(scene, session_id)
        live = None
        if args.live_port:
            try:
                live = LiveServer(args.live_port, scene, server.interface)
                live.start()
                print(f'[live] http://127.0.0.1:{args.live_port}/', flush=True)
            except OSError as exc:
                print(f'[live] disabled: {exc}', flush=True)
                live = None
        profile = output / 'go2-tool-profile.json'
        profile.write_text(json.dumps({'schema_version': 'embodied_claude_code.profile.v1',
            'name': 'go2-arx5', 'allow_tools': list(server.interface.names),
            'deny_tools': [], 'fixed_arguments': {}}, indent=2) + '\n')
        env.update({
            'BEHAVIOR_SESSION_ID': session_id, 'BEHAVIOR_PROFILE': str(profile),
            'BEHAVIOR_EVAL_OWNER_PORT': str(port), 'ROBOHARNESS_HTTP_PORT': str(port), 'ROBOHARNESS_TASK_ID': '0',
            'BEHAVIOR_RECORD_ROOT': str(output / 'trajectory'), 'BEHAVIOR_RECORD': '1',
            'EMBODIED_CLAUDE_PYTHON': v1_python, 'EMBODIED_PLUGIN_ROOT': str(plugin),
            'CLAUDE_CONFIG_DIR': str(output / 'claude-home'), 'XDG_RUNTIME_DIR': str(output / 'runtime'),
            'PYTHONPATH': str(plugin / 'src'),
        })
        # Ordinary local evaluation owns this fresh session and profile.
        for key in ('ROBOHARNESS_PROTOCOL', 'CLAUDE_PLUGIN_DATA', 'CLAUDE_PLUGIN_ROOT'):
            env.pop(key, None)
        Path(env['XDG_RUNTIME_DIR']).mkdir(mode=0o700)
        events = output / 'claude_stream.jsonl'
        code = 2
        try:
            command = [v1_python, '-m', 'embodied_claude_code.launcher', '--port', str(server.server_port),
                       '--qwen-model', MODEL, '--claude-bin', args.claude_bin, '--', '--print',
                       '--output-format', 'stream-json', '--verbose', '--max-turns', str(args.max_turns),
                       args.task]
            with events.open('w') as stream, (output / 'launcher.log').open('w') as diagnostics:
                process = subprocess.Popen(command, cwd=output, env=env, stdout=stream, stderr=diagnostics)
                try:
                    while process.poll() is None and not scene.failed:
                        server.handle_request()
                    code = process.poll() if process.poll() is not None else 2
                finally:
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
        finally:
            model_calls = model_call_count(events)
            tools = server.interface.tools
            success = tools.success
            (output / 'outcome.json').write_text(json.dumps({
                'harness': 'RoboHarness official V1', 'official_commit': OFFICIAL_COMMIT,
                'physics_backend': args.backend,
                'model': MODEL, 'model_tool_calls': model_calls,
                'physical_pickup_verified': tools.picked, 'physical_task_verified': success,
                'transport': tools.metrics if args.backend == 'isaac' else None,
                'zero_shot_passed': model_calls > 0 and success and code == 0,
                'launcher_exit_code': code,
            }, indent=2) + '\n')
            if live is not None:
                live.stop()
            try:
                if args.backend == 'mujoco':
                    export_video(scene)
            finally:
                scene.close()
        return 0 if model_calls > 0 and success and code == 0 else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, default=DEFAULT_ACTOR)
    parser.add_argument('--model-env', type=Path, default=REPO / '.local/model.env')
    parser.add_argument('--task')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--backend', choices=('mujoco', 'isaac'), default='mujoco')
    parser.add_argument('--isaac-python', default=os.environ.get('GO2_ISAAC_PYTHON', str(ISAAC_PYTHON)))
    parser.add_argument('--gpu', type=int, default=0, help='Isaac Sim GPU index.')
    parser.add_argument('--gui', action='store_true', help='Show the Isaac Sim window.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--probe', action='store_true')
    modes.add_argument('--setup-v1', action='store_true', help='Install the pinned official V1 plugin environment.')
    modes.add_argument('--prepare-isaac', action='store_true', help='Validate and stage the room and full robot assets.')
    modes.add_argument('--smoke-isaac', action='store_true', help='Test Isaac stand, walk and RGB-D without the model.')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--live-port', type=int, default=8798,
                        help='Read-only live viewer port; 0 disables it.')
    parser.add_argument('--claude-bin', default=os.environ.get('CLAUDE_BIN', 'claude'))
    default_v1_python = SETUP_ROOT / PLUGIN_PATH / '.venv/bin/python'
    parser.add_argument('--v1-python', default=os.environ.get('EMBODIED_CLAUDE_PYTHON')
                        or (str(default_v1_python) if default_v1_python.is_file() else 'python3'))
    parser.add_argument('--max-turns', type=int)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    try:
        if args.setup_v1:
            plugin = official_plugin(SETUP_ROOT)
            subprocess.run(['/bin/sh', str(plugin / 'scripts/bootstrap')], check=True)
            return 0
        if args.prepare_isaac or args.smoke_isaac:
            args.backend = 'isaac'
        args.task = args.task or (TRANSPORT_TASK if args.backend == 'isaac' else PICK_TASK)
        args.max_turns = args.max_turns or (48 if args.backend == 'isaac' else 24)
        if args.probe:
            probe_qwen(model_env(read_env(args.model_env)))
            return 0
        if not args.actor.is_file():
            raise RuntimeError(f'Actor checkpoint is missing: {args.actor}.')
        prefix = ('isaac_assets' if args.prepare_isaac else 'isaac_smoke' if args.smoke_isaac
                  else 'v1_qwen_isaac' if args.backend == 'isaac' else 'v1_qwen')
        stamp = datetime.now(timezone.utc).strftime(f'{prefix}_%Y-%m-%d_%H-%M-%S')
        output = (args.output or REPO / 'sim/go2_arx5/output/roboharness_wbc' / stamp).resolve()
        print(output, flush=True)
        if args.prepare_isaac:
            _prepare_isaac(args, output)
            return 0
        if args.backend == 'isaac':
            _isaac_preflight(args)
        if args.smoke_isaac:
            _smoke_isaac(args, output)
            return 0
        env = model_env(read_env(args.model_env))
        probe_qwen(env)
        return run(args, env, output)
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(str(exc), flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
