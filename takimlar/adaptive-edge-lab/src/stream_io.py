"""Bounded, ordered CPU-only video stages. TIDL stays on the calling thread."""
from queue import Queue, Empty, Full
from threading import Event, Thread

_END = object()

class Prefetch:
    """Prefetch an ordered iterable; propagate errors and cancel on early exit."""
    def __init__(self, iterable, depth=2):
        self.iterable = iterable
        self.queue = Queue(maxsize=depth)
        self.stop = Event()
        self.error = None
        self.thread = Thread(target=self._run, name='gemstone-decode-preprocess', daemon=True)
        self.thread.start()
    def _put(self, value):
        while not self.stop.is_set():
            try:
                self.queue.put(value, timeout=.1)
                return True
            except Full:
                pass
        return False
    def _run(self):
        try:
            for packet in self.iterable:
                if self.stop.is_set() or not self._put(packet):
                    break
        except BaseException as exc:
            self.error = exc
        finally:
            self._put(_END)
    def __iter__(self): return self
    def __next__(self):
        item = self.queue.get()
        if item is _END:
            if self.error is not None:
                raise RuntimeError('DECODE/PREPROCESS_WORKER_FAILED') from self.error
            raise StopIteration
        return item
    def close(self):
        self.stop.set()
        self.thread.join()

class AsyncSink:
    """Single ordered output worker. finish() includes full encoder drain."""
    def __init__(self, consume, depth=2):
        self.consume = consume
        self.queue = Queue(maxsize=depth)
        self.stop = Event()
        self.error = None
        self.thread = Thread(target=self._run, name='gemstone-video-encode', daemon=True)
        self.thread.start()
    def _check(self):
        if self.error is not None:
            raise RuntimeError('ENCODE_WORKER_FAILED') from self.error
    def _run(self):
        try:
            while not self.stop.is_set():
                try: item = self.queue.get(timeout=.1)
                except Empty: continue
                if item is _END: return
                self.consume(*item)
        except BaseException as exc:
            self.error = exc
    def _put(self, item):
        while True:
            self._check()
            if not self.thread.is_alive():
                self._check()
                raise RuntimeError('ENCODE_WORKER_STOPPED')
            try:
                self.queue.put(item, timeout=.1)
                return
            except Full:
                pass
    def submit(self, *item): self._put(item)
    def finish(self):
        self._put(_END)
        self.thread.join()
        self._check()
    def abort(self):
        self.stop.set()
        self.thread.join()
