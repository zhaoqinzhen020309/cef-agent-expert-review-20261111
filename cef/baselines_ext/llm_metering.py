"""One streaming DeepSeek transport for every baseline."""

import ast
from dataclasses import asdict, dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Lock, Thread
import time
from uuid import uuid4

from openai import DefaultHttpxClient, OpenAI

from cef.billing import token_usage
from .persistence import Jsonl, encoded, read, save

MODEL = 'deepseek-flash'
ENDPOINT = 'https://api.deepseek.com'
TIMEOUT = 1800.0
FENCE = chr(96) * 3
CODE_FENCE = re.compile(
    rf'^[ \t]*(?:{FENCE}|~~~)(?:python|py|\{{language\}})?[ \t]*\n(.*?)^[ \t]*(?:{FENCE}|~~~)[ \t]*$',
    re.M | re.S)
CODE_TAG = re.compile(r'<CODE>\s*(.*?)\s*</CODE>', re.S | re.I)


def request_options():
    return dict(model=MODEL, extra_body={'thinking': {'type': 'enabled'}}, reasoning_effort='high',
                max_tokens=65536, stream=True, stream_options={'include_usage': True}, timeout=TIMEOUT)


def merge_messages(messages):
    merged = []
    for item in messages:
        msg = {key: item[key] for key in ('role', 'content', 'reasoning_content') if key in item}
        if not isinstance(msg.get('content'), str) or msg.get('role') not in ('system', 'user', 'assistant'):
            raise ValueError('only text system, user and assistant messages are supported')
        if merged and merged[-1]['role'] == msg['role']:
            merged[-1]['content'] += '\n\n' + msg['content']
            if msg.get('reasoning_content'):
                merged[-1]['reasoning_content'] = (
                    merged[-1].get('reasoning_content', '') + '\n\n' + msg['reasoning_content']).strip()
        else:
            merged.append(msg)
    return merged


def extract_module(text):
    text = text.strip()
    snippets = CODE_FENCE.findall(text) or [re.sub(r'</?(?:IMPROVED_VARIABLE|CODE)>', '', text).strip()]
    modules = []
    for snippet in snippets:
        try:
            tree = ast.parse(snippet)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == 'solve' for node in tree.body):
            candidate = snippet.rstrip() + '\n'
            if candidate not in modules:
                modules.append(candidate)
    if len(modules) != 1:
        raise ValueError('expected exactly one Python module with def solve')
    return modules[0]


def python_fence(code):
    return f'{FENCE}python\n{code.rstrip()}\n{FENCE}'


def repair_code_fences(text):
    def repair(match):
        body = match[1]
        try:
            code = extract_module(body)
        except ValueError:
            return match[0]
        return '<CODE>\n' + python_fence(code) + '\n</CODE>'
    text = CODE_TAG.sub(repair, text)
    return text.replace(FENCE + '{language}', FENCE + 'python')


@dataclass
class Reply:
    text: str
    reasoning: str
    finish_reason: str | None
    usage: dict
    provider_id: str | None


class LlmLedger:
    def __init__(self, root, *, client=None, env_file=None):
        self.log = Jsonl(root / 'llm_calls.jsonl')
        self.cache = root / 'llm_responses'
        self.client = client
        self.env_file = env_file if env_file is not None else Path.cwd() / '.env'
        self.client_lock = Lock()

    def _client(self):
        with self.client_lock:
            if self.client is None:
                from dotenv import dotenv_values

                key = dotenv_values(self.env_file, interpolate=False).get('apikey')
                if not key:
                    raise ValueError('run-root .env must supply apikey')
                self.client = OpenAI(api_key=key, base_url=ENDPOINT, max_retries=0, timeout=TIMEOUT,
                                     http_client=DefaultHttpxClient(trust_env=False))
            return self.client

    def close(self):
        if self.client is not None:
            self.client.close()

    def _attempt(self, messages, scope, attempt, cache_path=None):
        request_id = uuid4().hex
        identity = dict(request_id=request_id, model=MODEL, endpoint=ENDPOINT, scope=scope,
                        attempt=attempt, timestamp=time.time(),
                        prompt_sha256=hashlib.sha256(encoded(messages).encode()).hexdigest())
        saved = read(cache_path) if cache_path is not None else None
        if saved is not None:
            reply = Reply(**saved)
            self.log.append(dict(identity, event='completed', local_cache_hit=True,
                                 usage=token_usage(None), original_usage=token_usage(reply.usage),
                                 finish_reason=reply.finish_reason, provider_id=reply.provider_id))
            return reply
        self.log.append(dict(identity, event='started'))
        parts, reasoning, usage, provider_id, finish = [], [], {}, None, None
        try:
            with self._client().chat.completions.create(messages=messages, **request_options()) as stream:
                for chunk in stream:
                    provider_id = getattr(chunk, 'id', None) or provider_id
                    if chunk.usage is not None:
                        usage = chunk.usage.model_dump()
                    for choice in chunk.choices:
                        parts.append(choice.delta.content or '')
                        reasoning.append(getattr(choice.delta, 'reasoning_content', None) or '')
                        finish = choice.finish_reason or finish
            if finish is None:
                raise ValueError('incomplete upstream completion stream')
        except Exception as exc:
            self.log.append(dict(identity, event='failed', local_cache_hit=False, usage=token_usage(usage),
                                 error_type=type(exc).__name__, provider_id=provider_id))
            raise
        reply = Reply(''.join(parts), ''.join(reasoning), finish, usage, provider_id)
        self.log.append(dict(identity, event='completed', local_cache_hit=False,
                             usage=token_usage(usage), finish_reason=finish, provider_id=provider_id))
        if cache_path is not None:
            save(cache_path, asdict(reply))
        return reply

    def complete(self, messages, *, scope, replay=False):
        messages = merge_messages(messages)

        def attempt(number):
            key = hashlib.sha256(encoded([scope, number, messages]).encode()).hexdigest()
            return self._attempt(messages, scope, number, self.cache / (key + '.json') if replay else None)

        reply = attempt(1)
        if reply.finish_reason == 'length' and len(reply.text.strip()) < 120:
            messages = merge_messages([*messages, {'role': 'user',
                'content': 'Keep your reasoning brief and provide the complete requested answer.'}])
            reply = attempt(2)
        return reply

    def ask(self, prompt, *, scope, system=None, replay=False):
        messages = [] if system is None else [dict(role='system', content=system)]
        return self.complete([*messages, dict(role='user', content=prompt)], scope=scope, replay=replay).text


class MeteredLoopbackProxy:
    def __init__(self, llm_ledger):
        self.ledger = llm_ledger

    def __enter__(self):
        ledger = self.ledger

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, status, value, *, stream=False):
                body = value if stream else encoded(value).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path != '/v1/chat/completions':
                    self.reply(404, {'error': {'message': 'unknown route'}})
                    return
                try:
                    payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    messages = payload['messages']
                    user = messages[-1]['content']
                    prefixes = {'# Program to Analyze': 'program_summary',
                                '# Individual Program Summaries': 'global_insights',
                                '# Global Insights': 'recommendations'}
                    phase = next((label for start, label in prefixes.items() if user.startswith(start)), 'proposal')
                    reply = ledger.complete(messages, scope='shinka/' + phase)
                except (IndexError, KeyError, ValueError, TypeError):
                    self.reply(400, {'error': {'message': 'invalid request or incomplete response'}})
                    return
                except Exception as exc:
                    status = getattr(exc, 'status_code', 502)
                    self.reply(status, {'error': {'message': f'upstream request failed: {type(exc).__name__}'}})
                    return
                message = dict(role='assistant', content=repair_code_fences(reply.text),
                               reasoning_content=reply.reasoning)
                response = dict(id=reply.provider_id or 'chatcmpl-' + uuid4().hex,
                                created=int(time.time()), model=MODEL, usage=reply.usage or None)
                if payload.get('stream'):
                    chunk = dict(response, object='chat.completion.chunk',
                                 choices=[dict(index=0, delta=message, finish_reason=reply.finish_reason)])
                    body = ('data: ' + encoded(chunk) + '\n\ndata: [DONE]\n\n').encode()
                    self.reply(200, body, stream=True)
                else:
                    response.update(object='chat.completion',
                                    choices=[dict(index=0, message=message, finish_reason=reply.finish_reason)])
                    self.reply(200, response)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = f'http://127.0.0.1:{self.server.server_port}/v1'
        self.model = f'local/{MODEL}@{self.endpoint}'
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
