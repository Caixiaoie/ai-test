from collections import OrderedDict
from time import monotonic


class Cache:
    """Access is serialized by the service lock, including batch reads."""
    def __init__(self, capacity=512, ttl=60, clock=monotonic):
        self.rows = OrderedDict()
        self.capacity, self.ttl, self.clock = capacity, ttl, clock

    def get(self, key):
        value = self.rows.pop(key, None)
        if value and self.clock() < value[0]:
            self.rows[key] = value
            return value[1]
        return None

    def put(self, key, value):
        self.rows[key] = (self.clock()+self.ttl, value)
        self.rows.move_to_end(key)
        while len(self.rows) > self.capacity:
            self.rows.popitem(last=False)

    def clear(self):
        self.rows.clear()
