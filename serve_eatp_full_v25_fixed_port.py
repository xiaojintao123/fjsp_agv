"""Restore the existing v25 monitor URL without changing frozen experiment code."""
import os
import time

import run_eatp_full_v25 as monitor


if __name__ == '__main__':
    server = monitor.ThreadingHTTPServer(('127.0.0.1', 42013), monitor.Handler)
    monitor.c.atomic(monitor.c.STAGE / 'live_server.json', dict(
        pid=os.getpid(), url='http://127.0.0.1:42013/', restored_at=time.time(),
        launcher=__file__, experiment_protocol_changed=False))
    server.serve_forever()
