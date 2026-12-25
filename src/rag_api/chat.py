"""Opt-in, bearer-authenticated RAG endpoint with local cost safeguards."""
import hmac
import json
import os
import threading
import time
from collections import deque
from flask import Blueprint, jsonify, request

chat_bp = Blueprint('chat', __name__)
MAX_BODY = 8192
MAX_MESSAGE = 1500
REQUESTS_PER_MINUTE = 6
WINDOW_SECONDS = 60
_agent = None
_lock = threading.Lock()
_in_flight = threading.BoundedSemaphore(1)
_recent = deque()


def chat_enabled():
    # Disabled by default, including on hosted deployments. Never embed the
    # operator token in the page or use the provider API key as client token.
    return (os.getenv('RAG_CHAT_ENABLED', '').lower() == 'true'
            and 32 <= len(os.getenv('RAG_CHAT_TOKEN', '')) <= 128
            and bool(os.getenv('ANTHROPIC_API_KEY')))


def get_agent():
    global _agent
    if _agent is None:
        from rag.agent import RAGAgent
        _agent = RAGAgent()
    return _agent


def _authorized():
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer ') or len(auth) > 512:
        return False
    supplied = auth[7:].encode('utf-8')
    expected = os.environ['RAG_CHAT_TOKEN'].encode('utf-8')
    return hmac.compare_digest(supplied, expected)


def _allow():
    # Process-local, global limit: prevents spoofing an IP to evade this limit,
    # but does NOT enforce a shared distributed or durable spending quota.
    now = time.monotonic()
    with _lock:
        while _recent and now - _recent[0] >= WINDOW_SECONDS:
            _recent.popleft()
        if len(_recent) >= REQUESTS_PER_MINUTE:
            return False
        _recent.append(now)
        return True


@chat_bp.route('/api/chat', methods=['POST'])
def chat():
    if not chat_enabled():
        return jsonify(error='Research chat is disabled.'), 503
    if not _authorized():
        return jsonify(error='Valid research chat access token required.'), 401
    if not request.is_json:
        return jsonify(error='Expected application/json.'), 415
    if request.content_length is not None and request.content_length > MAX_BODY:
        return jsonify(error='Request is too large.'), 413
    try:
        raw = request.stream.read(MAX_BODY + 1)
        if len(raw) > MAX_BODY:
            return jsonify(error='Request is too large.'), 413
        body = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        return jsonify(error='Invalid JSON.'), 400
    if not isinstance(body, dict) or not isinstance(body.get('message'), str):
        return jsonify(error='message must be a string.'), 400
    message = body['message'].strip()
    if not message or len(message) > MAX_MESSAGE:
        return jsonify(error=f'message must contain 1–{MAX_MESSAGE} characters.'), 400
    if not _in_flight.acquire(blocking=False):
        return jsonify(error='Research chat is busy.'), 429
    try:
        if not _allow():
            response = jsonify(error='Research chat rate limit reached.')
            response.headers['Retry-After'] = str(WINDOW_SECONDS)
            return response, 429
        return jsonify(get_agent().ask(message))
    except FileNotFoundError:
        return jsonify(error='Research index unavailable. Ask the operator to rebuild it.'), 503
    except Exception:
        # Do not echo provider exceptions, paths, secrets, or indexed content.
        return jsonify(error='Research chat is temporarily unavailable.'), 503
    finally:
        _in_flight.release()
