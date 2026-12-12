"""Приём и декодирование кадров: фото, список фото, папка PNG, видео, USB/RTSP-поток."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np

from backend.app.schemas import FramePacket


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """Чтение изображения с поддержкой кириллицы и пробелов в пути на Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, image: np.ndarray) -> bool:
    """Сохранение изображения с поддержкой кириллицы в пути на Windows."""
    out_path = Path(path)
    ext = out_path.suffix or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(out_path))
    return True


def _natural_sort_key(path: Path):
    """Естественная сортировка файлов по числам/таймстампам в имени (frame_2 < frame_10)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


class FrameSource:
    """Единый источник кадров: 1 фото, список фото, папка PNG (с таймстампом), видео или камера."""

    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

    @classmethod
    def iter_sources(cls, sources: List[str], max_frames: int = 0) -> Iterator[FramePacket]:
        """Обрабатывает последовательность из одного или нескольких путей (файлы, папки, видео)."""
        if len(sources) == 1:
            yield from cls.iter_frames(sources[0], max_frames=max_frames)
            return

        paths = [Path(s) for s in sources]
        if all(p.is_file() and p.suffix.lower() in cls.IMAGE_EXTS for p in paths):
            paths.sort(key=_natural_sort_key)

        global_idx = 0
        for item in paths:
            for pkt in cls.iter_frames(str(item)):
                if max_frames and global_idx >= max_frames:
                    return
                m = re.search(r"(\d+)", item.stem)
                ts_ms = (
                    int(m.group(1))
                    if (item.is_file() and m and pkt.timestamp_ms == 0)
                    else (pkt.timestamp_ms if pkt.timestamp_ms else global_idx * 40)
                )
                yield FramePacket(global_idx, ts_ms, pkt.image, pkt.source_name)
                global_idx += 1

    @classmethod
    def iter_frames(cls, source: str, max_frames: int = 0) -> Iterator[FramePacket]:
        if source.isdigit() or source.startswith(("rtsp://", "http://", "https://")):
            cap_src = int(source) if source.isdigit() else source
            yield from cls._iter_capture(cap_src, source_label=source, is_live=True, max_frames=max_frames)
            return

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Источник не найден: {source}")

        if path.is_dir():
            files = sorted(
                (p for p in path.iterdir() if p.suffix.lower() in cls.IMAGE_EXTS),
                key=_natural_sort_key,
            )
            for idx, fpath in enumerate(files):
                if max_frames and idx >= max_frames:
                    break
                img = imread_unicode(fpath)
                if img is None:
                    continue
                m = re.search(r"(\d+)", fpath.stem)
                ts_ms = int(m.group(1)) if m else idx * 40
                yield FramePacket(idx, ts_ms, img, fpath.name)
            return

        ext = path.suffix.lower()
        if ext in cls.IMAGE_EXTS:
            img = imread_unicode(path)
            if img is None:
                raise ValueError(f"Не удалось прочитать изображение: {source}")
            yield FramePacket(0, 0, img, path.name)
        elif ext in cls.VIDEO_EXTS:
            yield from cls._iter_capture(str(path), source_label=path.name, is_live=False, max_frames=max_frames)
        else:
            raise ValueError(f"Неподдерживаемый формат источника: {source}")

    @staticmethod
    def _iter_capture(cap_src, source_label: str, is_live: bool, max_frames: int) -> Iterator[FramePacket]:
        cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видеопоток: {source_label}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        t0 = time.monotonic()
        idx = 0
        try:
            while True:
                if max_frames and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = int((time.monotonic() - t0) * 1000) if is_live else int(round((idx / fps) * 1000))
                yield FramePacket(idx, ts_ms, frame, source_label)
                idx += 1
        finally:
            cap.release()
