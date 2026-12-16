import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from .config import settings

@dataclass
class Session:
    url: str
    title: str
    store: object
    host: str
    prefix: str
    visited: set = field(default_factory=set)
    candidates: dict = field(default_factory=dict)   # url -> (anchor text, score)
    history: list = field(default_factory=list)

class SessionStore:
    """In-memory. Swap for Redis later by keeping this interface."""

    def __init__(self):
        self._d: OrderedDict[str, Session] = OrderedDict()

    def create(self, s: Session) -> str:
        sid = uuid.uuid4().hex
        self._d[sid] = s
        while len(self._d) > settings.max_sessions:
            self._d.popitem(last=False)
        return sid
    
    def latest(self):
        return next(reversed(self._d.values()), None)

    def get(self, sid: str) -> Session | None:
        return self._d.get(sid)


sessions = SessionStore()