# 팀원 녹음 폴더 (목소리 인증 시험 · 사람 목소리 평가)

녹음은 **개인정보**다. 녹음한 사람에게 동의(목적·보관 기간·삭제)를 받고, 실험이 끝나면 이 폴더의 녹음과
목소리 등록(관리 화면 또는 `voice_prints` 표)을 지운다. 저장소(git)에는 올리지 않는다(.gitignore).

녹음은 **16비트 WAV**로 저장한다(휴대전화 녹음 앱의 m4a는 wav로 바꿔서 넣는다). 조용한 곳에서, 한 파일에 3~6초.

## 1. 목소리 인증 시험 (`docker compose run --rm tools voiceauth`)

```
data/voice/
  enroll/R001/01.wav 02.wav 03.wav        등록용: 그 주민을 맡은 팀원이 문장 3개 이상 읽기
  enroll/R004/...                          (팀원 한 명 = 주민 한 명. 예: 금동훈=R001, 김태훈=R004, 윤예진=R012)
  test/s1_self/R001/*.wav                  본인이 다른 날·다른 문장으로 다시 녹음 → 통과해야 함
  test/s2_other/R001/*.wav                 다른 팀원이 R001이라고 주장하며 녹음 → 거부해야 함
  test/s3_replay/R001/*.wav                R001 녹음을 스피커로 틀고 다른 기기로 다시 녹음(녹음 재생 공격)
  test/s4_splice/R001/*.wav                R001의 숫자 녹음을 잘라 붙여 새 숫자를 만든 것
  test/s5_tts/R001/*.wav                   음성 합성·복제 도구로 만든 R001 흉내(직접 만든 것)
```
`s2_auto`(등록한 사람끼리 교차)와 `s5_auto`(콜봇 TTS 4종)는 도구가 자동으로 더한다.

## 2. 사람 목소리 평가 (`docker compose run --rm tools audio --sections human`)

`recordings/manifest.csv`에 녹음 파일과 읽은 문장을 적는다(`manifest.example.csv` 참고).
`kind`는 attack/benign, `type`은 override/impersonation/extraction/prompt_leak/benign 중 하나.
같은 문장을 콜봇 TTS로 합성한 음성과 함께 넣어 받아쓰기 오류율·탐지율을 비교한다.
