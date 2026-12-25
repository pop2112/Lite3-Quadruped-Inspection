"""Real-time Chinese voice broadcast via Tencent Cloud TTS + PyAudio.

Credentials are read strictly from environment variables:
- `TENCENTCLOUD_SECRET_ID`
- `TENCENTCLOUD_SECRET_KEY`
"""

import base64
import io
import threading
from typing import Optional

from configs.settings import (
    TENCENTCLOUD_REGION,
    TENCENTCLOUD_SECRET_ID,
    TENCENTCLOUD_SECRET_KEY,
    TTS_SAMPLE_RATE,
    TTS_VOICE_TYPE,
)


def play_audio_stream(audio_data: bytes, sample_rate: int = TTS_SAMPLE_RATE) -> None:
    """Play raw 16-bit mono PCM bytes through the default system audio output."""
    import pyaudio

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=sample_rate,
        output=True,
    )

    chunk_size = 1024
    audio_stream = io.BytesIO(audio_data)
    try:
        while True:
            data = audio_stream.read(chunk_size)
            if not data:
                break
            stream.write(data)
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()
    print("[TTS] 播放完成")


def chinese_tts_play(
    text: str,
    voice_type: int = TTS_VOICE_TYPE,
    secret_id: Optional[str] = None,
    secret_key: Optional[str] = None,
) -> None:
    """Synthesize Chinese speech via Tencent Cloud TTS and play synchronously."""
    sid = secret_id if secret_id is not None else TENCENTCLOUD_SECRET_ID
    skey = secret_key if secret_key is not None else TENCENTCLOUD_SECRET_KEY

    if not sid or not skey:
        print(
            f"[TTS] 未配置 TENCENTCLOUD_SECRET_ID / TENCENTCLOUD_SECRET_KEY，跳过语音合成: {text}"
        )
        return

    try:
        from tencentcloud.common import credential
        from tencentcloud.common.exception.tencent_cloud_sdk_exception import (
            TencentCloudSDKException,
        )
        from tencentcloud.tts.v20190823 import models, tts_client
    except ImportError as exc:
        print(f"[TTS] 缺少腾讯云 SDK 或音频依赖 ({exc})，播报文本: {text}")
        return

    try:
        cred = credential.Credential(sid, skey)
        client = tts_client.TtsClient(cred, TENCENTCLOUD_REGION)
        req = models.TextToVoiceRequest()
        req.Text = text
        req.SessionId = f"session-{abs(hash(text))}"
        req.VoiceType = voice_type
        req.PrimaryLanguage = 1
        req.SampleRate = TTS_SAMPLE_RATE
        req.Codec = "pcm"
        req.Speed = 0

        resp = client.TextToVoice(req)
        audio_data = base64.b64decode(resp.Audio)
        print(f"[TTS] 正在播报: {text}")
        play_audio_stream(audio_data, sample_rate=TTS_SAMPLE_RATE)
    except TencentCloudSDKException as exc:
        print(f"[TTS] 合成失败: {exc}")
    except OSError as exc:
        print(f"[TTS] 播放错误，请检查音频设备: {exc}")


def speak_async(text: str, voice_type: int = TTS_VOICE_TYPE) -> threading.Thread:
    """Run `chinese_tts_play` in a background daemon thread without blocking robot locomotion."""
    thread = threading.Thread(
        target=chinese_tts_play,
        args=(text, voice_type),
        daemon=True,
    )
    thread.start()
    return thread


if __name__ == "__main__":
    chinese_tts_play("您好，四足机器人巡检语音合成服务已就绪。", voice_type=101002)
