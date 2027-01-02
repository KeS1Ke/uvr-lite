"""Desktop audio pairing and shared output naming."""
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .audio_io import scan_audio_files
from .native import directory_names, pair_indices, split_name


@dataclass
class StemPair:
    """一组可合成的人声 + 伴奏。"""

    vocals: Path
    instrumental: Path


@dataclass
class PairResult:
    """配对结果：成对音轨、缺另一半的音轨、命名不属于分离产物的文件。"""

    pairs: list[StemPair] = field(default_factory=list)
    unmatched: list[Path] = field(default_factory=list)
    ignored: list[Path] = field(default_factory=list)


def split_stem(path: Path) -> tuple[str, str] | None:
    """拆出 (base, kind)；kind ∈ {"vocals", "instrumental"}，不匹配返回 None。

    只看文件名主干（不含扩展名），因此 `song-vocals.flac` 与
    `song-instrumental.wav` 扩展名不同也能配对。
    """
    return split_name(Path(path).stem)


def separation_output_paths(out_dir: Path, stem: str,
                            outputs: list[tuple[str, str]]) -> list[Path]:
    base, = directory_names(out_dir, stem)
    return [out_dir / f"{base}-{kind}.{codec}" for kind, codec in outputs]


def pair_stems(paths: Iterable[Path]) -> PairResult:
    files = sorted(map(Path, paths), key=lambda p: p.name.lower())
    result = PairResult()
    for a, b in pair_indices(files):
        if a == len(files):
            result.ignored.append(files[b])
        elif b == len(files):
            result.unmatched.append(files[a])
        else:
            result.pairs.append(StemPair(files[a], files[b]))

    def by_name(p: Path) -> tuple[str, str]:
        return (str(p.parent).lower(), p.name.lower())

    result.pairs.sort(key=lambda pr: by_name(pr.vocals))
    result.unmatched.sort(key=by_name)
    result.ignored.sort(key=by_name)
    return result


def find_stem_pairs(folder: Path) -> PairResult:
    """扫描文件夹顶层音频并配对（非递归，与 UI 选择文件夹同一条路）。"""
    return pair_stems(scan_audio_files(folder))
