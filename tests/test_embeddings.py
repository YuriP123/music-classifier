"""Tests for the pure helpers in src/embeddings.py. Needs torch, so run with .venv-embed:
    .venv-embed/bin/python -m pytest tests/test_embeddings.py
In the main .venv these tests are skipped.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
emb = pytest.importorskip("src.embeddings")


# pool()

def test_pool_concatenates_cls_dist_and_patch_mean():
    # one track, 4 tokens, 3 dims: token 0 = CLS, token 1 = DIST, tokens 2-3 = patches
    hidden = torch.tensor([[[1.0, 2.0, 3.0],
                            [4.0, 5.0, 6.0],
                            [0.0, 0.0, 0.0],
                            [2.0, 4.0, 6.0]]])
    out = emb.pool(hidden)
    assert out.shape == (1, 9)
    assert out[0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0, 3.0]


def test_pool_keeps_batch_rows_separate():
    hidden = torch.stack([torch.zeros(5, 768), torch.ones(5, 768)])
    out = emb.pool(hidden)
    assert out.shape == (2, emb.EMBED_DIM)
    assert (out[0] == 0).all() and (out[1] == 1).all()


# collate()

def test_collate_drops_failures_and_keeps_ids_aligned_with_mels():
    batch = [
        (10, torch.full((2, 3), 10.0), ""),
        (11, None, "LibsndfileError"),
        (12, torch.full((2, 3), 12.0), ""),
    ]
    ids, mels, failed = emb.collate(batch)
    assert ids == [10, 12]
    assert mels.shape == (2, 2, 3)
    assert mels[0, 0, 0] == 10.0 and mels[1, 0, 0] == 12.0  # row i belongs to ids[i]
    assert failed == [(11, "LibsndfileError")]


def test_collate_all_failed_returns_no_mels():
    ids, mels, failed = emb.collate([(1, None, "a"), (2, None, "b")])
    assert ids == [] and mels is None
    assert failed == [(1, "a"), (2, "b")]


# check_arrays()

def _arrays(n):
    return {k: np.zeros((n, w), dtype=np.float32) for k, w in emb.ARRAY_WIDTHS.items()}


def test_check_arrays_accepts_correct_shapes():
    emb.check_arrays(_arrays(3), 3, "test")


def test_check_arrays_rejects_wrong_width():
    arrays = _arrays(3)
    arrays["styles"] = np.zeros((3, 518), dtype=np.float32)
    with pytest.raises(RuntimeError, match="styles"):
        emb.check_arrays(arrays, 3, "test")


def test_check_arrays_rejects_row_count_mismatch():
    with pytest.raises(RuntimeError, match="shape"):
        emb.check_arrays(_arrays(2), 3, "test")


def test_check_arrays_rejects_nan():
    arrays = _arrays(2)
    arrays["l12"][1, 5] = np.nan
    with pytest.raises(RuntimeError, match="NaN"):
        emb.check_arrays(arrays, 2, "test")


# check_complete()

def test_check_complete_accepts_partition_in_order():
    emb.check_complete(np.array([5, 3, 9, 1]), np.array([5, 9, 1]), np.array([3]))


@pytest.mark.parametrize("ids, failed", [
    ([5, 3, 9], []),          # track 1 lost
    ([5, 3, 9, 1], [3]),      # track 3 counted twice
    ([5, 3, 9, 1, 1], []),    # duplicate embedding
    ([5, 3, 9, 1, 7], []),    # unknown track
])
def test_check_complete_rejects_lost_or_duplicated(ids, failed):
    with pytest.raises(RuntimeError, match="exactly once"):
        emb.check_complete(np.array([5, 3, 9, 1]), np.array(ids), np.array(failed, dtype=int))


def test_check_complete_rejects_reordered_ids():
    with pytest.raises(RuntimeError, match="order"):
        emb.check_complete(np.array([5, 3, 9, 1]), np.array([3, 5, 9, 1]), np.array([], dtype=int))


# shard glob

def test_shard_glob_ignores_tmp_files(tmp_path):
    for name in ("shard_00000.npz", "shard_00001.npz", "shard_00002.tmp.npz", "shard_1.npz"):
        (tmp_path / name).touch()
    assert sorted(p.name for p in tmp_path.glob(emb.SHARD_GLOB)) == ["shard_00000.npz", "shard_00001.npz"]
