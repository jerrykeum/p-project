// 마이크 소리를 16kHz 16비트 PCM 20ms(320샘플) 조각으로 바꿔 메인 스레드로 넘긴다.
// AudioContext가 16kHz가 아니면(브라우저가 지원하지 않을 때) 선형 보간으로 낮춘다.
class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.target = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.step = sampleRate / this.target;      // 입력 몇 샘플이 출력 한 샘플인가
    this.pos = 0;                              // 다음 출력 샘플의 입력 위치(소수)
    this.prev = 0;                             // 앞 블록의 마지막 입력 샘플
    this.frame = new Float32Array(320);
    this.n = 0;
  }

  push(v) {
    this.frame[this.n++] = v;
    if (this.n === this.frame.length) {
      const pcm = new Int16Array(this.frame.length);
      let sum = 0;
      for (let i = 0; i < pcm.length; i++) {
        const s = Math.max(-1, Math.min(1, this.frame[i]));
        pcm[i] = s < 0 ? s * 32768 : s * 32767;
        sum += s * s;
      }
      this.port.postMessage({ pcm: pcm.buffer, rms: Math.sqrt(sum / pcm.length) }, [pcm.buffer]);
      this.n = 0;
    }
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    if (this.step === 1) {
      for (let i = 0; i < ch.length; i++) this.push(ch[i]);
      return true;
    }
    // 선형 보간: 입력 인덱스 -1은 앞 블록의 마지막 샘플
    while (this.pos < ch.length - 1) {
      const i = Math.floor(this.pos);
      const f = this.pos - i;
      const a = i < 0 ? this.prev : ch[i];
      const b = ch[i + 1];
      this.push(a + (b - a) * f);
      this.pos += this.step;
    }
    this.pos -= ch.length;
    this.prev = ch[ch.length - 1];
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
