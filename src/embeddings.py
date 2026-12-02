"""Extract MAEST-30s-519 embeddings and style scores for the FMA tracks.
Runs in the separate embedding environment, not the main .venv:
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import AUDIO_DIR, DATASET_CSV, IDS_PATH, OUTPUTS_DIR

MODEL_REPO = "mtg-upf/discogs-maest-30s-pw-129e-519l"
MODEL_REVISION = "6c35f32a350f74351870937d5ae0bae1d898d1df"  # pinned: same commit as src/maest_preprocess.py
SAMPLE_RATE = 16000
DURATION = 30.0
LAYERS = (7, 12)  # hidden_states[0] is the patch embedding; hidden_states[i] is the output of block i
SHARD_SIZE = 500
EMBED_DIM = 3 * 768  # pool(): CLS + DIST + mean of patch tokens
N_STYLES = 519
ARRAY_WIDTHS = {**{f"l{layer}": EMBED_DIM for layer in LAYERS}, "styles": N_STYLES}

EMBED_DIR = OUTPUTS_DIR / "embeddings" / "maest"
SHARD_DIR = EMBED_DIR / "shards"
SHARD_GLOB = "shard_[0-9][0-9][0-9][0-9][0-9].npz"  # exact: must not match shard_XXXXX.tmp.npz


def audio_path(track_id: int) -> Path:
    """Same layout as src.utils.get_audio_path, duplicated so this env doesn't need the main deps."""
    tid = f"{track_id:06d}"
    return AUDIO_DIR / tid[:3] / f"{tid}.mp3"


class ClipDataset(Dataset):
    """Decodes one clip and turns it into MAEST's normalised mel-spectrogram (1876 frames x 96 bands)."""

    def __init__(self, track_ids: np.ndarray):
        self.track_ids = [int(t) for t in track_ids]
        self._extractor = None  # created lazily, once per DataLoader worker

    def __len__(self) -> int:
        return len(self.track_ids)

    def __getitem__(self, i: int):
        import librosa

        from src.maest_preprocess import MAESTFeatureExtractor

        if self._extractor is None:
            self._extractor = MAESTFeatureExtractor()
        tid = self.track_ids[i]
        try:
            y, _ = librosa.load(audio_path(tid), sr=SAMPLE_RATE, mono=True, duration=DURATION)
            if len(y) < SAMPLE_RATE:
                raise ValueError(f"clip shorter than 1 s ({len(y)} samples)")
            mel = self._extractor(y, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_values"][0]
            return tid, torch.from_numpy(np.asarray(mel, dtype=np.float32)), ""
        except Exception as e:  # a few FMA files don't decode; record and skip them
            return tid, None, repr(e)


def collate(batch):
    ok = [(tid, mel) for tid, mel, err in batch if mel is not None]
    failed = [(tid, err) for tid, mel, err in batch if mel is None]
    ids = [tid for tid, _ in ok]
    mels = torch.stack([mel for _, mel in ok]) if ok else None
    return ids, mels, failed


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(device: torch.device):
    from transformers import ASTForAudioClassification

    loaded = ASTForAudioClassification.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, output_loading_info=True
    )
    model, info = cast(tuple[ASTForAudioClassification, dict[str, Any]], loaded)
    bad = {k: v for k, v in info.items() if v}
    if bad:
        raise RuntimeError(f"MAEST weights did not load cleanly: {bad}")
    model.eval()
    torch.nn.Module.to(model, device)  # in place; called via nn.Module because transformers' typing of .to is wrong
    return model


def style_labels(id2label) -> list[str]:
    """The 519 style names in output order, e.g. 'Electronic---Techno'."""
    names = {int(k): str(v) for k, v in (id2label or {}).items()}
    return [names[i] for i in range(len(names))]


def pool(hidden: torch.Tensor) -> torch.Tensor:
    """(batch, tokens, 768) -> (batch, 2304): CLS, DIST and the mean of the patch tokens."""
    return torch.cat([hidden[:, 0], hidden[:, 1], hidden[:, 2:].mean(dim=1)], dim=1)


@torch.inference_mode()
def embed_batch(model, mels: torch.Tensor, device: torch.device) -> dict[str, np.ndarray]:
    out = model(mels.to(device), output_hidden_states=True)
    result = {f"l{layer}": pool(out.hidden_states[layer]) for layer in LAYERS}
    result["styles"] = torch.sigmoid(out.logits) #519
    return {k: v.float().cpu().numpy() for k, v in result.items()}


def check_arrays(arrays: dict[str, np.ndarray], n_rows: int, where: str) -> None:
    """Every array has one row per track and the expected width, with no NaN or inf."""
    for k, width in ARRAY_WIDTHS.items():
        a = arrays[k]
        if a.shape != (n_rows, width):
            raise RuntimeError(f"{where}: {k} has shape {a.shape}, expected ({n_rows}, {width})")
        if not np.isfinite(a).all():
            raise RuntimeError(f"{where}: {k} contains NaN or inf")


def check_complete(track_ids: np.ndarray, ids: np.ndarray, failed_ids: np.ndarray) -> None:
    """Every track is either embedded or failed, exactly once, and embedded ids keep track_ids order."""
    if len(np.unique(track_ids)) != len(track_ids):
        raise RuntimeError("track_ids contains duplicates")
    both = np.concatenate([ids, failed_ids])
    if len(both) != len(track_ids) or not np.array_equal(np.sort(both), np.sort(track_ids)):
        raise RuntimeError(
            f"{len(ids)} embedded + {len(failed_ids)} failed does not cover the {len(track_ids)} tracks exactly once"
        )
    if not np.array_equal(ids, track_ids[~np.isin(track_ids, failed_ids)]):
        raise RuntimeError("embedded ids are not in the same order as track_ids")


def run(track_ids: np.ndarray, model, device: torch.device, batch_size: int, workers: int):
    """Yields (ids, arrays, failures) per batch, plus the time spent inside the model."""
    loader = DataLoader(
        ClipDataset(track_ids),
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=collate,
        persistent_workers=False,
    )
    for ids, mels, failed in loader:
        if mels is None:
            yield ids, None, failed, 0.0
            continue
        start = time.perf_counter()
        arrays = embed_batch(model, mels, device)
        if device.type == "mps":
            torch.mps.synchronize()
        yield ids, arrays, failed, time.perf_counter() - start


def save_npz_atomic(path: Path, **arrays) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def extract_all(batch_size: int, workers: int, device_name: str, max_shards: int | None = None) -> None:
    track_ids = np.load(IDS_PATH)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device(device_name)
    model = load_model(device)
    n_shards = (len(track_ids) + SHARD_SIZE - 1) // SHARD_SIZE
    print(f"{len(track_ids):,} tracks, {n_shards} shards of {SHARD_SIZE}, device={device}")

    done_this_run = 0
    for s in range(n_shards):
        path = SHARD_DIR / f"shard_{s:05d}.npz"
        if path.exists():
            continue  # resume: finished shards are skipped
        if max_shards is not None and done_this_run >= max_shards:
            break
        done_this_run += 1
        shard_ids = track_ids[s * SHARD_SIZE : (s + 1) * SHARD_SIZE]
        start = time.perf_counter()
        ids, parts, failures = [], {k: [] for k in ("l7", "l12", "styles")}, []
        for batch_ids, arrays, failed, _ in run(shard_ids, model, device, batch_size, workers):
            failures.extend(failed)
            if arrays is None:
                continue
            check_arrays(arrays, len(batch_ids), f"shard {s}")
            ids.extend(batch_ids)
            for k in parts:
                parts[k].append(arrays[k])
        shard = {
            k: np.concatenate(v) if v else np.empty((0, ARRAY_WIDTHS[k]), dtype=np.float32)
            for k, v in parts.items()
        }
        ids_arr = np.asarray(ids, dtype=np.int32)
        failed_arr = np.asarray([t for t, _ in failures], dtype=np.int32)
        check_arrays(shard, len(ids_arr), f"shard {s}")
        check_complete(shard_ids, ids_arr, failed_arr)
        save_npz_atomic(
            path,
            ids=ids_arr,
            failed_ids=failed_arr,
            failed_errors=np.asarray([e for _, e in failures], dtype=str),
            **shard,
        )
        rate = len(shard_ids) / (time.perf_counter() - start)
        left = (n_shards - s - 1) * SHARD_SIZE / rate / 3600
        print(f"shard {s + 1}/{n_shards}: {rate:.2f} tracks/s, {len(failures)} failed, ~{left:.1f} h left")


def merge() -> None:
    track_ids = np.load(IDS_PATH)
    n_shards = (len(track_ids) + SHARD_SIZE - 1) // SHARD_SIZE
    expected = [SHARD_DIR / f"shard_{s:05d}.npz" for s in range(n_shards)]
    shards = sorted(SHARD_DIR.glob(SHARD_GLOB))
    if shards != expected:
        missing = sorted({p.name for p in expected} - {p.name for p in shards})
        extra = sorted({p.name for p in shards} - {p.name for p in expected})
        raise RuntimeError(f"shards don't match: missing {missing[:5]}, unexpected {extra[:5]}; finish extraction first")
    loaded = [np.load(p) for p in shards]

    # Validate everything before writing anything, so a bad shard can't leave half-updated outputs.
    # An all-failed shard has no rows to check (shards written before the shape fix stored those as shape (0,)).
    for p, d in zip(shards, loaded):
        if len(d["ids"]):
            check_arrays({k: d[k] for k in ARRAY_WIDTHS}, len(d["ids"]), p.name)
    ids = np.concatenate([d["ids"] for d in loaded])
    failed_ids = np.concatenate([d["failed_ids"] for d in loaded])
    check_complete(track_ids, ids, failed_ids)
    arrays = {k: np.concatenate([d[k] for d in loaded if len(d["ids"])]) for k in ARRAY_WIDTHS}
    check_arrays(arrays, len(ids), "merged")

    np.save(EMBED_DIR / "maest_ids.npy", ids)
    for k, a in arrays.items():
        np.save(EMBED_DIR / f"maest_{k}.npy", a)

    pd.DataFrame({
        "track_id": failed_ids,
        "error": np.concatenate([d["failed_errors"] for d in loaded]),
    }).to_csv(EMBED_DIR / "maest_failed.csv", index=False)

    from transformers import AutoConfig
    labels = style_labels(AutoConfig.from_pretrained(MODEL_REPO, revision=MODEL_REVISION).id2label)
    (EMBED_DIR / "maest_style_labels.json").write_text(json.dumps(labels))
    print(f"merged {len(shards)} shards into {EMBED_DIR}")


def pilot(batch_size: int, workers: int, device_name: str, seed: int = 42) -> None:
    """20 tracks across genres: measures throughput and prints the top styles to sanity-check preprocessing."""
    meta = pd.read_csv(DATASET_CSV, usecols=["track_id", "genre"])
    plan = {"Rock": 4, "Electronic": 4, "Hip-Hop": 4, "Folk": 2, "Classical": 2, "Jazz": 2, "Pop": 2}
    picked = pd.concat(
        [meta[meta["genre"] == g].sample(n, random_state=seed) for g, n in plan.items()]
    ).reset_index(drop=True)
    genre_of = dict(zip(picked["track_id"], picked["genre"]))

    device = pick_device(device_name)
    model = load_model(device)
    labels = style_labels(model.config.id2label)

    warm = torch.from_numpy(np.zeros((1, 1876, 96), dtype=np.float32))
    embed_batch(model, warm, device)  # first call compiles kernels; keep it out of the timing

    rows, model_seconds = [], 0.0
    start = time.perf_counter()
    for ids, arrays, failed, secs in run(np.asarray(picked["track_id"]), model, device, batch_size, workers):
        model_seconds += secs
        for tid, err in failed:
            rows.append({"track_id": tid, "genre": genre_of[tid], "top_styles": f"FAILED: {err}"})
        if arrays is None:
            continue
        check_arrays(arrays, len(ids), "pilot")
        for tid, scores in zip(ids, arrays["styles"]):
            top = np.argsort(scores)[::-1][:3]
            rows.append({
                "track_id": tid,
                "genre": genre_of[tid],
                "top_styles": ", ".join(f"{labels[int(i)]} ({scores[i]:.2f})" for i in top),
            })
    wall = time.perf_counter() - start

    report = pd.DataFrame(rows).sort_values(["genre", "track_id"])
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(EMBED_DIR / "pilot.csv", index=False)
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(report.to_string(index=False))

    n = len(picked)
    total = len(np.load(IDS_PATH))
    print(f"\ndevice={device} batch_size={batch_size} workers={workers}")
    print(f"wall: {wall / n:.2f} s/track | model only: {model_seconds / n:.2f} s/track")
    print(f"projected full run ({total:,} tracks): ~{wall / n * total / 3600:.1f} h")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="20-track timing and sanity check")
    mode.add_argument("--merge", action="store_true", help="combine finished shards into final arrays")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4, help="parallel audio-decoding processes")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    parser.add_argument("--max-shards", type=int, default=None, help="stop after this many new shards")
    args = parser.parse_args()

    if args.merge:
        merge()
    elif args.pilot:
        pilot(args.batch_size, args.workers, args.device)
    else:
        extract_all(args.batch_size, args.workers, args.device, args.max_shards)


if __name__ == "__main__":
    main()
