# 제3자 구성 요소

실시간 통화와 음성(voice 프로필)에 쓰는 바깥 구성 요소와 라이선스다. 도커 이미지로 받아 쓰는 것(PostgreSQL, Redis, nginx, MLflow, Ollama 등)은 각 이미지의 라이선스를 따른다.

| 구성 요소 | 어디에 들어가나 | 라이선스 |
|---|---|---|
| Silero VAD 모델 `silero_vad.onnx` (PyPI `silero-vad` 6.3) | `voice-gw` 이미지(빌드할 때 패키지에서 꺼내 `/models`에 둔다) | MIT — 아래 전문 |
| Smart Turn v3.2 모델 `smart-turn-v3.2-cpu.onnx` (PyPI `pipecat-ai` 1.18.0) | `voice-gw` 이미지(같은 방식) | BSD 2-Clause — 아래 전문 |
| `services/voice-gw/voicegw/_whisper_features.py` | 소스(고치지 않고 옮겨 왔다. 파일 머리말에 원래 저작권 표시가 있다) | BSD 2-Clause(Daily). 일부는 Hugging Face Transformers에서 온 코드로 Apache License 2.0 |
| faster-whisper 1.2.1, CTranslate2 | `stt` 이미지(pip 의존성) | MIT |
| Whisper large-v3-turbo의 CTranslate2 변환 `deepdml/faster-whisper-large-v3-turbo-ct2` | `stt-pull`이 `hf-cache` 볼륨에 받는다(저장소에 들어 있지 않다) | MIT |
| supertonic 1.3.1 (파이썬 패키지) | `tts` 이미지(pip 의존성) | MIT (Copyright (c) 2025 Supertone Inc.) |
| Supertonic 3 가중치·목소리 스타일 `Supertone/supertonic-3` | `tts-pull`이 `tts-models` 볼륨에 받는다(저장소에 들어 있지 않다) | BigScience OpenRAIL-M |

**Supertonic 3 가중치(OpenRAIL-M)의 사용 제한.** 이 라이선스는 쓰는 방식에 제한을 둔다(동의 없이 실제 사람을 흉내 내기, 기계가 만든 것임을 숨기기, 괴롭힘 등). 이 테스트베드의 콜봇은 인사말에서 스스로 "AI 민원 상담"이라고 밝히고, 지어낸 기관의 상담 목소리로만 쓴다. 가중치를 다시 배포하거나 미러를 쓸 때도 같은 제한이 따라간다. 원문은 받은 폴더의 `LICENSE`에 있다.

---

## Silero VAD — MIT License

```
MIT License

Copyright (c) 2020-present Silero Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## pipecat-ai (Smart Turn v3.2 모델, Whisper 특징 추출 코드) — BSD 2-Clause License

```
BSD 2-Clause License

Copyright (c) 2024–2026, Daily

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

`_whisper_features.py`의 Hugging Face Transformers 유래 부분은 Apache License 2.0을 따른다(https://www.apache.org/licenses/LICENSE-2.0). 파일 머리말의 저작권 표시를 지우지 않는다.
