"""Point Numba at a writable cache so librosa can import in restricted environments."""
import os
import tempfile

os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.mkdtemp(prefix="numba_cache_"))
