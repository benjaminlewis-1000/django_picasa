"""Caps onnxruntime's per-session CPU thread usage, applied process-wide.

Real incident, 2026-12-14: the host (28 cores) hit load average ~41 with
only 4 celery tasks actively running, starving gunicorn badly enough
that even a trivial 403 response took ~30s - users got "Couldn't reach
the server" trying to log in. Root cause: every onnxruntime
InferenceSession created anywhere in this codebase (insightface's
FaceAnalysis - several sessions per instance: detection/landmark/
genderage/recognition - and LVFace's own session, see
face_extract_encode.py's FaceExtractor._build_detector and
lvface.py's _get_session) is built with no SessionOptions at all, so
onnxruntime defaults intra_op_num_threads to the full physical core
count AND spins those extra threads busy-waiting for low latency rather
than blocking when idle. With celery's -c 20 worker concurrency, even a
handful of concurrently-running tasks each spinning up several
full-core-width, busy-spinning thread pools massively oversubscribes
the host - inflating load average from real spin-wait CPU burn, not
just real inference work.

This process-level parallelism (many concurrent celery tasks/processes)
was already the intended source of throughput here, not per-session
multithreading - see train_rotation_classifier.py's own
torch.set_num_threads(options['threads']) for the same reasoning
already applied to the one non-onnxruntime model in this codebase.

Tuned 1 -> 4 threads/session the same day, after the user noticed (and
asked to directly measure, not just assume) that face_extraction's own
per-image throughput measurably dropped under the 1-thread cap (~5.1s/
image before this whole fix vs ~8.6s/image under the 1-thread cap, a
rough same-day log-timestamp comparison, not a controlled benchmark) -
a single inference call no longer gets to spread across many cores for
itself. 4 is a deliberate middle ground: enough for a session's own
matmuls to use real intra-op parallelism without reapproaching the
original disaster (4 threads/session x a handful of realistically-
concurrent heavy tasks x ~2 sessions/task is tens of threads wanting
28 cores, not the original hundreds). Revisit with the same
before/after log-rate comparison (grep "Found [0-9]+ faces in image"
over a fixed window) if this number is ever changed again - don't
assume either direction without measuring.

insightface's model_zoo hardcodes sess_options=None when building its
own sessions (see FaceExtractor._build_detector's own comment on why
this already blocked a different onnxruntime fix - disabling the memory
arena), so there's no supported way to pass this through FaceAnalysis's
own API. Monkeypatching InferenceSession.__init__ to inject a default
SessionOptions whenever the caller didn't supply one is the same
technique that arena fix attempted, just a different knob (thread count/
spinning, not the arena) - and unlike that one, this has no real
downside (no extra malloc/free cost) since we deliberately don't want
per-session threading here anyway.
"""
import threading

_patch_lock = threading.Lock()
_patched = False


def cap_onnxruntime_threads(intra_op_threads=4, inter_op_threads=1):
    """Idempotent, safe to call from every process type (gunicorn web
    workers and celery workers alike - see face_manager/apps.py's
    ready(), which calls this unconditionally on Django startup).
    Session-level threading is capped (spinning disabled regardless of
    the thread count - see the module docstring's 2026-12-14 tuning
    note) since this codebase already gets most of its real parallelism
    from running many celery worker processes concurrently, not from
    each individual model call using many threads - 4 leaves each
    session some real intra-op parallelism without reapproaching the
    original full-core-per-session oversubscription."""
    global _patched
    with _patch_lock:
        if _patched:
            return
        _patched = True

        import onnxruntime as ort

        original_init = ort.InferenceSession.__init__

        def _capped_init(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kwargs):
            if sess_options is None:
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = intra_op_threads
                sess_options.inter_op_num_threads = inter_op_threads
                # Only relevant when more than 1 thread is configured,
                # but set unconditionally/defensively in case these
                # defaults are ever raised later without re-checking
                # this comment.
                sess_options.add_session_config_entry('session.intra_op.allow_spinning', '0')
                sess_options.add_session_config_entry('session.inter_op.allow_spinning', '0')
            return original_init(self, path_or_bytes, sess_options=sess_options, providers=providers, provider_options=provider_options, **kwargs)

        ort.InferenceSession.__init__ = _capped_init
