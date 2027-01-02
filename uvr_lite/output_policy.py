"""分离与合成共用的写出格式策略，不依赖模型或 torch。"""

from dataclasses import dataclass, field

# UI 下拉框与引擎共用的输出格式列表（全部由 libsndfile 1.2+ 原生写出，无需外部 ffmpeg）
OUTPUT_FORMATS: tuple[str, ...] = ("auto", "flac", "wav", "mp3", "ogg", "opus", "aiff")
# 支持位深（16/24 bit PCM）选择的无损格式
PCM_FORMATS: frozenset[str] = frozenset({"auto", "flac", "wav", "aiff"})
# Opus 规范允许的采样率
OPUS_SAMPLE_RATES: frozenset[int] = frozenset({8000, 12000, 16000, 24000, 48000})
# MPEG-1/2/2.5 Layer III（MP3）规范允许的采样率
MP3_SAMPLE_RATES: frozenset[int] = frozenset({
    8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000,
})


@dataclass(frozen=True)
class OutputSpec:
    """单轨写出参数（由 resolve_output 统一派生，避免 engine/mix 各自硬编码）。"""

    ext: str
    sf_format: str
    subtype: str
    sample_rate: int
    sf_kwargs: dict[str, object] = field(default_factory=dict)
    warning: str | None = None


def resolve_output(
    fmt: str,
    pcm: str,
    peak: float,
    sample_rate: int = 44100,
    channels: int = 2,
) -> OutputSpec:
    """解析目标格式、libsndfile 编码参数与写出采样率。"""
    key = (fmt or "auto").strip().lower()
    if key not in OUTPUT_FORMATS:
        supported = ", ".join(OUTPUT_FORMATS)
        raise ValueError(f"不支持的输出格式: {fmt}（可用: {supported}）")

    if key == "mp3":
        if channels > 2:
            raise ValueError(f"MP3 格式最多支持 2 声道，当前音频为 {channels} 声道")
        out_sr = (
            sample_rate if sample_rate in MP3_SAMPLE_RATES
            else (48000 if sample_rate > 48000 else 44100)
        )
        # libsndfile MP3：CONSTANT + compression_level=0.0 对应 320 kbps CBR
        return OutputSpec(
            ext="mp3",
            sf_format="MP3",
            subtype="MPEG_LAYER_III",
            sample_rate=out_sr,
            sf_kwargs={"bitrate_mode": "CONSTANT", "compression_level": 0.0},
        )
    if key == "ogg":
        # libsndfile OGG Vorbis：compression_level=0.2 约 300 kbps 高音质
        return OutputSpec(
            ext="ogg",
            sf_format="OGG",
            subtype="VORBIS",
            sample_rate=sample_rate,
            sf_kwargs={"compression_level": 0.2},
        )
    if key == "opus":
        out_sr = sample_rate if sample_rate in OPUS_SAMPLE_RATES else 48000
        return OutputSpec(
            ext="opus",
            sf_format="OGG",
            subtype="OPUS",
            sample_rate=out_sr,
            sf_kwargs={"compression_level": 0.5},
        )

    if peak > 1.0:
        if key == "aiff":
            warning = (
                f"峰值 {peak:.3f} 超过 0 dBFS，整数 PCM 会削波，本次改为 32-bit float AIFF"
            )
            return OutputSpec("aiff", "AIFF", "FLOAT", sample_rate, warning=warning)
        if key == "flac":
            warning = (
                f"峰值 {peak:.3f} 超过 0 dBFS，FLAC 无法保存超过 0 dBFS 的采样，"
                "整数 PCM 会削波，本次改为 32-bit float WAV"
            )
        else:
            warning = (
                f"峰值 {peak:.3f} 超过 0 dBFS，整数 PCM 会削波，本次改为 32-bit float WAV"
            )
        return OutputSpec("wav", "WAV", "FLOAT", sample_rate, warning=warning)

    if key in {"flac", "auto"}:
        return OutputSpec("flac", "FLAC", pcm, sample_rate)
    if key == "aiff":
        return OutputSpec("aiff", "AIFF", pcm, sample_rate)
    return OutputSpec("wav", "WAV", pcm, sample_rate)
