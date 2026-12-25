"""Stand-ins for heavy imports that load the real module on first use.

Why (audit P7, 2026-12-19): the web workers call a few small helpers in
face_manager/video_face_pipeline.py (ffprobe_info, extract_frame_near_timestamp,
build_vf_filter) for video face_source requests, but that module imported
torch, torchvision, sklearn, insightface and scipy at the top -- about 700 MB
loaded into a web worker by its first video face request. With these
stand-ins, those libraries load only when code that uses them runs (in
celery), and the functions' source stays exactly as it was, which matters:
video_face_data's pinned compute-code fingerprint hashes that source.

    torch = LazyModule('torch')                             # import torch
    bops = LazyModule('torchvision.ops.boxes')              # import ... as bops
    insightface = LazyModule('insightface', 'insightface.app.common')
    FaceAnalysis = LazyAttr('insightface.app', 'FaceAnalysis')   # from ... import

Attribute access and calls go to the real object. Only use these for names
that code calls or reads attributes from; isinstance() checks and
mock.patch.object() on the stand-in itself won't behave like the real thing.
"""
import importlib


class LazyModule:
    def __init__(self, name, *also_import):
        self._lazy_name = name
        self._lazy_also = also_import
        self._lazy_module = None

    def _lazy_load(self):
        if self._lazy_module is None:
            for extra in self._lazy_also:
                importlib.import_module(extra)
            self._lazy_module = importlib.import_module(self._lazy_name)
        return self._lazy_module

    def __getattr__(self, attr):
        return getattr(self._lazy_load(), attr)

    def __repr__(self):
        state = 'loaded' if self._lazy_module is not None else 'not loaded'
        return f'<LazyModule {self._lazy_name} ({state})>'


class LazyAttr:
    def __init__(self, module, attr):
        self._lazy_module_name = module
        self._lazy_attr = attr
        self._lazy_value = None

    def _lazy_load(self):
        if self._lazy_value is None:
            self._lazy_value = getattr(importlib.import_module(self._lazy_module_name), self._lazy_attr)
        return self._lazy_value

    def __call__(self, *args, **kwargs):
        return self._lazy_load()(*args, **kwargs)

    def __getattr__(self, attr):
        return getattr(self._lazy_load(), attr)

    def __repr__(self):
        return f'<LazyAttr {self._lazy_module_name}.{self._lazy_attr}>'
