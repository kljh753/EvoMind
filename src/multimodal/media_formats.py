"""媒体格式校验、音轨提取与视觉输入准备。"""

import base64
import io
import wave

MAX_SECONDS = 60
TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


def check_media(data):
    try:
        from PIL import Image
        import av
    except ImportError as exc:
        raise ValueError("请先安装 EvoMind media 可选依赖。") from exc
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in TYPES or max(image.size) > 8192 or image.width * image.height > 25_000_000 or image.is_animated:
                raise ValueError("接受最多 2500 万像素的静态 PNG、JPEG 或 WebP。")
            image.load()
            return TYPES[image.format], None
    except Image.UnidentifiedImageError:
        pass
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("图片内容不完整或尺寸过大。") from exc
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(data)) as audio:
                seconds = audio.getnframes() / audio.getframerate()
                if (audio.getsampwidth() == 2 and audio.getnchannels() in (1, 2)
                        and audio.getframerate() in (8000,16000,22050,24000,32000,44100,48000)
                        and 0 < seconds <= MAX_SECONDS
                        and len(audio.readframes(audio.getnframes())) == audio.getnframes() * audio.getnchannels() * 2):
                    return "audio/wav", seconds
        except (EOFError, wave.Error):
            pass
        raise ValueError("WAV 需为最长 60 秒的完整 16 位单声道或立体声 PCM。")
    if data[4:8] == b"ftyp" and data[8:12] in (b"isom",b"mp41",b"mp42",b"avc1",b"iso5",b"iso6"):
        try:
            with av.open(io.BytesIO(data), format="mp4") as video:
                seconds = (video.duration or 0) / av.time_base
                track = next(iter(video.streams.video), None)
                if (track and track.codec_context.name == "h264" and 0 < seconds <= MAX_SECONDS
                        and 0 < track.width * track.height <= 1920 * 1080
                        and all(a.codec_context.name == "aac" for a in video.streams.audio)
                        and next(video.decode(track), None) is not None):
                    return "video/mp4", seconds
        except av.FFmpegError:
            pass
        raise ValueError("MP4 需为最长 60 秒、最多 1080p 的 H.264 视频，音轨可用 AAC。")
    raise ValueError("无法识别附件。支持静态 PNG/JPEG/WebP、PCM WAV 和 H.264 MP4。")


def speech_wav(data, mime):
    if mime == "audio/wav":
        return data
    if mime != "video/mp4":
        raise ValueError("图片没有可转录的音轨。")
    import av
    chunks = []
    with av.open(io.BytesIO(data), format="mp4") as video:
        track = next(iter(video.streams.audio), None)
        if not track:
            raise ValueError("视频没有音轨。")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in video.decode(track):
            chunks.extend(bytes(f.planes[0])[:f.samples*2] for f in resampler.resample(frame))
            if sum(map(len,chunks)) > 16000 * 2 * MAX_SECONDS:
                raise ValueError("解码后的音轨超过 60 秒。")
        chunks.extend(bytes(f.planes[0])[:f.samples*2] for f in resampler.resample(None))
    pcm = b"".join(chunks)
    if not 0 < len(pcm) <= 16000 * 2 * MAX_SECONDS:
        raise ValueError("音轨为空或超过 60 秒。")
    output = io.BytesIO()
    with wave.open(output,"wb") as wav:
        wav.setparams((1,2,16000,0,"NONE","not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()


def image_part(data, mime):
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": "high"}}


def stills(data):
    import av
    result = []
    with av.open(io.BytesIO(data), format="mp4") as video:
        stream = video.streams.video[0]
        for fraction in (0.1, 0.5, 0.9):
            time = video.duration * fraction
            video.seek(int(time))
            for frame in video.decode(stream):
                if frame.time is None or frame.time + 0.1 < time / av.time_base:
                    continue
                image = frame.to_image()
                image.thumbnail((768, 768))
                target = io.BytesIO()
                image.save(target, format="JPEG")
                result.extend([{"type": "text", "text": f"视频采样帧，{frame.time:.2f} 秒"}, image_part(target.getvalue(), "image/jpeg")])
                break
    return result
