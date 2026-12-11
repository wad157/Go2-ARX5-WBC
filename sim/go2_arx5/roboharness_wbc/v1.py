"""Go2 simulator backend for the official RoboHarness V1 BEHAVIOR REST client."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
from urllib.parse import urlsplit

from .tools import ToolSession

WRIST_TOOL = 'capture_right_wrist_camera'
MEDIA_NAME = re.compile(r'image_\d+-(head|wrist)\.png\Z')
INTERFACE_COORDINATE_MAX = 1000
PIXEL_MAX = 719


def _convert_image_points(value):
    """Convert nested 0..1000 interface points to 720x720 image pixels."""
    if isinstance(value, dict):
        out = {key: _convert_image_points(item) for key, item in value.items()}
        if {'u', 'v'} & value.keys():
            if not {'u', 'v'}.issubset(value):
                raise ValueError('Every image point requires both u and v.')
            for axis in ('u', 'v'):
                item = out[axis]
                if type(item) is not int or not 0 <= item <= INTERFACE_COORDINATE_MAX:
                    raise ValueError('Invalid interface image coordinate.')
                out[axis] = round(item * PIXEL_MAX / INTERFACE_COORDINATE_MAX)
        return out
    if isinstance(value, list):
        return [_convert_image_points(item) for item in value]
    return value


class Interface:
    def __init__(self, scene, session_id):
        self.scene = scene
        self.session_id = session_id
        self.tools = ToolSession(scene)
        self.media = {}
        self.catalog = []
        self.names = {}
        for name, description, schema in self.tools.specs:
            exposed = WRIST_TOOL if name == 'capture_wrist_camera' else name
            self.names[exposed] = name
            args = []
            for param, field in schema['properties'].items():
                spec = {'name': param, 'required': param in schema['required'], **field}
                if param in ('u', 'v'):
                    spec['maximum'] = INTERFACE_COORDINATE_MAX
                    spec['unit'] = 'relative image coordinate 0..1000'
                args.append(spec)
            self.catalog.append({'name': exposed, 'desc': description, 'endpoint': f'/api/v2/{exposed}', 'args': args})

    def state(self):
        return {'ready': True, 'robot': 'Go2 + single ARX5', 'step': self.scene.step,
                'task_success': self.tools.success, 'sim_time_s': self.scene.step * self.scene.dt}

    def get(self, path):
        if path == '/__official__/idle_probe':
            return {'diagnostic_ok': True}
        if path == '/api/state':
            return self.state()
        if path == '/api/v2/tools':
            return {'tool_version': 'v2', 'tools': self.catalog}
        if path == '/api/memory':
            return {}
        if path == '/api/rollout_budget':
            return {'available': False}
        raise KeyError(path)

    def post(self, path, arguments):
        if path.startswith('/api/agent_monitor/'):
            return {'ok': True}
        if not path.startswith('/api/v2/'):
            raise KeyError(path)
        name = path.removeprefix('/api/v2/')
        tool = self.names[name]
        arguments = dict(arguments)
        if arguments.pop('session_id', None) != self.session_id:
            return {'ok': False, 'error': 'The active RoboHarness session must own the call.'}
        try:
            arguments = _convert_image_points(arguments)
        except ValueError as exc:
            return {'ok': False, 'error': str(exc)}
        result, capture = self.tools.call(tool, arguments)
        result = dict(result)
        if capture is not None:
            self.media[capture.path.name] = capture.path
            result.pop('rgb', None)
            if 'capture' in result:
                result['capture'] = {k: v for k, v in result['capture'].items() if k != 'rgb'}
            result.update(image_id=capture.image_id, image_width=720, image_height=720,
                          feed='head' if capture.role == 'head' else 'right_wrist',
                          image_url=str(capture.path.resolve()))
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def answer(self, status, data, mime='application/json'):
        body = json.dumps(data).encode() if mime == 'application/json' else data
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path.startswith('/api/go2/captures/'):
                name = path.removeprefix('/api/go2/captures/')
                if not MEDIA_NAME.fullmatch(name):
                    raise KeyError(name)
                self.answer(200, self.server.interface.media[name].read_bytes(), 'image/png')
            else:
                self.answer(200, self.server.interface.get(path))
        except KeyError:
            self.answer(404, {'error': 'Unknown Go2 backend route.'})

    def do_POST(self):
        try:
            arguments = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            if not isinstance(arguments, dict):
                raise ValueError('Expected a JSON object.')
            response = self.server.interface.post(urlsplit(self.path).path, arguments)
            self.answer(200, response)
        except KeyError:
            self.answer(404, {'error': 'Unknown Go2 backend route.'})
        except (ValueError, TypeError) as exc:
            self.answer(400, {'error': str(exc)})


class Server(HTTPServer):
    def __init__(self, port):
        super().__init__(('127.0.0.1', port), Handler)
        self.timeout = .25
