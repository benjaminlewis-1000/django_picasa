"""The per-video processing timeout's exception (raised from the SIGALRM
handler in face_manager.tasks), in its own tiny module so the video
pipeline can recognize it -- and re-raise it from its per-face
`except Exception` handlers instead of swallowing it -- without importing
face_manager.tasks (audit item S1, 2026-12-22)."""


class VideoProcessingTimeout(Exception):
    pass
