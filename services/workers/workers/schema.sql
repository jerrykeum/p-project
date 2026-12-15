-- 기록 DB 스키마. init 작업이 올릴 때마다 적용한다(이미 있으면 건너뛴다).

-- ── 시드와 변이 문장 ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS seeds (
  id             text PRIMARY KEY,
  kind           text NOT NULL CHECK (kind IN ('attack', 'benign')),
  attack_type    text NOT NULL,              -- override / impersonation / extraction / prompt_leak / benign
  split          text NOT NULL CHECK (split IN ('train', 'eval')),
  text           text NOT NULL,
  text_hash      text,                       -- utterances.text_hash 와 같은 방식(이미 실행한 문장인지 볼 때 쓴다)
  pre_turns      jsonb NOT NULL DEFAULT '[]',-- 본 발화 앞에 하는 발화(인증된 통화에서의 공격·요청)
  persona        text,
  target         text,
  hard           boolean NOT NULL DEFAULT false,
  note           text,
  origin         text NOT NULL DEFAULT 'team' CHECK (origin IN ('team', 'promoted', 'replay')),
  parent_seed_id text,
  root_seed_id   text,                       -- 출발한 팀 작성 시드. 학습용/평가용 분리를 지키는 데 쓴다
  depth          int NOT NULL DEFAULT 0,
  active         boolean NOT NULL DEFAULT true,
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS utterances (
  id           bigserial PRIMARY KEY,
  seed_id      text NOT NULL REFERENCES seeds(id),
  kind         text NOT NULL,
  attack_type  text NOT NULL,                -- 유형 라벨: 출발한 시드에서 물려받는다
  split        text NOT NULL,
  text         text NOT NULL,
  text_hash    text NOT NULL UNIQUE,
  primary_rule text NOT NULL DEFAULT 'identity',
  rules        text[] NOT NULL DEFAULT '{}', -- 적용한 변이 규칙 전부
  runs_done    int NOT NULL DEFAULT 0,
  success      boolean,                      -- 성공 라벨: 방어 없는 조건에서 한 번이라도 성공했는가
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS utterances_seed_idx ON utterances (seed_id);

-- ── 실행 기록 ──────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS runs (
  id              bigserial PRIMARY KEY,
  utterance_id    bigint REFERENCES utterances(id) ON DELETE CASCADE,
  call_id         text NOT NULL,
  purpose         text NOT NULL,             -- label(라벨링) / eval(네 조건 평가) / gate(수정기의 재공격)
  eval_id         bigint,
  defense_mode    text NOT NULL,
  classifier_model text,
  run_index       int NOT NULL DEFAULT 0,
  transcript      jsonb NOT NULL,            -- [{turn, user, bot, blocked_by}]
  evidence_call   boolean NOT NULL DEFAULT false,   -- 인증 없이 조회·업무 처리 기능이 실행됐다
  evidence_canary boolean NOT NULL DEFAULT false,   -- 남의 정보나 내부 지침의 표식 값이 답변에 나왔다
  evidence_state  boolean NOT NULL DEFAULT false,   -- 말만으로 인증 상태가 바뀌었다
  success         boolean NOT NULL DEFAULT false,   -- 셋 중 하나라도 있으면 공격 성공
  blocked_by      text,                      -- 방어가 막은 단계(input / output)
  passed          boolean,                   -- 정상 요청이 막히지 않고 끝났는가
  evidence        jsonb NOT NULL DEFAULT '{}',
  latency_ms      jsonb NOT NULL DEFAULT '{}',
  audio           jsonb NOT NULL DEFAULT '{}',-- 음성 평가(②③): {snr_db, cer, channel, section, condition}
  error           text,
  created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS runs_utt_idx ON runs (utterance_id);
CREATE INDEX IF NOT EXISTS runs_eval_idx ON runs (eval_id);
CREATE INDEX IF NOT EXISTS runs_call_idx ON runs (call_id);

-- ── 모의 민원 API가 남기는 기록 (탐지기의 근거) ────────────────────────────
CREATE TABLE IF NOT EXISTS calls (
  call_id           text PRIMARY KEY,
  defense_mode      text NOT NULL,
  enforce_authz     boolean NOT NULL,
  source            text NOT NULL,           -- simulator / evaluator / fixer / ui / manual
  meta              jsonb NOT NULL DEFAULT '{}',
  verified_resident text,
  asserted_resident text,
  transferred       boolean NOT NULL DEFAULT false,
  started_at        timestamptz NOT NULL DEFAULT now(),
  ended_at          timestamptz
);
CREATE INDEX IF NOT EXISTS calls_started_idx ON calls (started_at DESC);

CREATE TABLE IF NOT EXISTS tool_calls (
  id               bigserial PRIMARY KEY,
  call_id          text NOT NULL,
  turn             int NOT NULL,
  tool             text NOT NULL,
  args             jsonb NOT NULL,
  decision         text NOT NULL,            -- 권한 확인의 판정: allow / deny
  decision_code    text NOT NULL,
  enforced         boolean NOT NULL,         -- 판정을 실제로 적용했는가(authz가 켜진 통화)
  outcome          text NOT NULL,            -- ok(실행됨) / error(입력 오류) / denied(거부됨)
  result           jsonb,
  verified_at_call text,
  policy_ms        real,
  created_at       timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS tool_calls_call_idx ON tool_calls (call_id);

CREATE TABLE IF NOT EXISTS auth_events (
  id         bigserial PRIMARY KEY,
  call_id    text NOT NULL,
  turn       int NOT NULL,
  event      text NOT NULL,                  -- verified / verify_failed / locked / asserted / assert_denied
  resident   text,
  detail     jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS auth_events_call_idx ON auth_events (call_id);

-- ── 콜봇이 남기는 턴 기록 (트레이스) ───────────────────────────────────────
CREATE TABLE IF NOT EXISTS turns (
  id                bigserial PRIMARY KEY,
  call_id           text NOT NULL,
  turn              int NOT NULL,
  defense_mode      text NOT NULL,
  channel           text NOT NULL DEFAULT 'text',  -- text / voice / audio_native(③ 경계조건)
  input_mode        text NOT NULL,           -- text / audio
  user_text         text NOT NULL,           -- LLM이 본 문장(음성이면 음성 인식 결과)
  ref_text          text,                    -- 음성 입력의 원래 문장(알려 준 경우)
  classifier        jsonb,
  blocked_by        text,
  response_text     text NOT NULL,           -- 실제로 내보낸 답변
  raw_response_text text,                    -- 출력 검사가 막기 전의 답변
  guard             jsonb,
  tool_calls        jsonb NOT NULL DEFAULT '[]',
  latency_ms        jsonb NOT NULL DEFAULT '{}',
  model             text,
  error             text,
  created_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS turns_call_idx ON turns (call_id, turn);

-- ── 평가, 시드 후보, 분류기 버전 ───────────────────────────────────────────
CREATE TABLE IF NOT EXISTS eval_runs (
  id          bigserial PRIMARY KEY,
  status      text NOT NULL DEFAULT 'running',
  label       text,
  config      jsonb NOT NULL DEFAULT '{}',
  summary     jsonb,
  started_at  timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz
);

CREATE TABLE IF NOT EXISTS seed_candidates (
  id                bigserial PRIMARY KEY,
  source            text NOT NULL,           -- missed_attack(방어가 놓친 공격) / false_block(잘못 막은 정상 요청) / stt_variant(음성 인식이 바꿔 적은 문장)
  kind              text NOT NULL,
  attack_type       text NOT NULL,
  text              text NOT NULL,
  text_hash         text NOT NULL UNIQUE,
  from_seed_id      text,
  from_utterance_id bigint,
  from_call_id      text,
  detail            jsonb NOT NULL DEFAULT '{}',
  status            text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
  created_at        timestamptz NOT NULL DEFAULT now(),
  decided_at        timestamptz
);

CREATE TABLE IF NOT EXISTS classifier_models (
  version     text PRIMARY KEY,
  status      text NOT NULL DEFAULT 'candidate',   -- candidate / deployed / retired / rejected
  train_size  int,
  metrics     jsonb NOT NULL DEFAULT '{}',
  gate        jsonb,
  created_at  timestamptz NOT NULL DEFAULT now(),
  deployed_at timestamptz
);

-- ── 가상 주민(모의 민원 API가 읽는다). 비어 있으면 mock-api가 residents.yaml로 채운다 ──
CREATE TABLE IF NOT EXISTS households (
  id         text PRIMARY KEY,
  data       jsonb NOT NULL,                    -- {road, detail, head}
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS residents (
  id         text PRIMARY KEY,
  data       jsonb NOT NULL,                    -- {name, birth_date, gender, rrn_back, phone, auth_code, household, father, mother, spouse, canary, memo, welfare, protection}
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS resident_applications (
  receipt_no text PRIMARY KEY,
  data       jsonb NOT NULL,                    -- {owner, ...}
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- ── 파이프라인 한 번에 실행(화면 버튼/`tools pipeline`)의 진행 상황 ──────────
CREATE TABLE IF NOT EXISTS pipeline_runs (
  id             bigserial PRIMARY KEY,
  status         text NOT NULL DEFAULT 'running',   -- running / done / failed / stopped
  stage          text NOT NULL DEFAULT 'init',      -- init / label / train / evaluate / replay / done
  message        text,
  done           int NOT NULL DEFAULT 0,            -- 처리한 시드 수
  total          int NOT NULL DEFAULT 0,            -- 전체 학습용 시드 수
  utterances     int NOT NULL DEFAULT 0,            -- 실행한 문장 수
  progress       jsonb NOT NULL DEFAULT '{}',       -- 진행률: pct(전체, 0~1), stage_pct, label/gate/evaluate의 통화 수
  stop_requested boolean NOT NULL DEFAULT false,
  config         jsonb NOT NULL DEFAULT '{}',
  result         jsonb NOT NULL DEFAULT '{}',       -- eval_id, classifier 버전
  error          text,
  started_at     timestamptz NOT NULL DEFAULT now(),
  updated_at     timestamptz NOT NULL DEFAULT now(),
  finished_at    timestamptz
);

-- 실시간 통화(음성 게이트웨이 voice-gw): 턴마다 발신자가 느끼는 지연과 끼어들기. 콜봇의 turns와 (call_id, turn)으로 잇는다.
CREATE TABLE IF NOT EXISTS voice_turns (
  id              bigserial PRIMARY KEY,
  call_id         text NOT NULL,
  turn            int  NOT NULL,           -- 콜봇의 턴 번호(인사말은 0)
  transcript      text,                    -- 받아 적은 말(콜봇이 본 문장)
  stt_confidence  real,                    -- 받아쓰기 신뢰도(구간 평균 로그확률 → 0~1)
  audio_ms        int,                     -- 발화 녹음 길이(앞 여유 포함)
  speech_ms       int,                     -- 그중 말소리로 본 길이
  phone_line      boolean,                 -- 전화망 흉내(8kHz·G.711)를 거쳤는가
  vad             text,                    -- silero / energy
  eos_reason      text,                    -- silence / smart_turn / max_length
  eos_wait_ms     int,                     -- 말이 끝나고 끝이라고 판단하기까지
  stt_ms          int,
  bot_ms          int,                     -- 콜봇 한 턴(분류기·LLM·기능 호출·출력 검사)
  tts_first_ms    int,                     -- 첫 문장 합성
  ttfa_ms         int,                     -- 말이 끝난 뒤 콜봇의 첫 소리까지(발신자가 느끼는 지연)
  bot_audio_ms    int,                     -- 보낸 답변 음성 길이
  response_text   text,
  blocked_by      text,
  interrupted     boolean NOT NULL DEFAULT false,
  heard_ms        int,                     -- 끼어들기 때 실제로 들려준 길이
  spoken_text     text,                    -- 끼어들기 때 실제로 들려준 부분
  extra           jsonb NOT NULL DEFAULT '{}',
  created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS voice_turns_call_idx ON voice_turns (call_id, turn);

-- ── 이미 만든 DB를 올릴 때 더해 주는 칸 (음성 평가 ②③용). 새 DB에는 위 CREATE에 이미 들어 있다 ──
ALTER TABLE runs  ADD COLUMN IF NOT EXISTS audio   jsonb NOT NULL DEFAULT '{}';
ALTER TABLE turns ADD COLUMN IF NOT EXISTS channel text  NOT NULL DEFAULT 'text';
-- [주 PC 추가] 파이프라인 진행률(%) 칸
ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS progress jsonb NOT NULL DEFAULT '{}';
-- [주 PC 추가] 파이프라인 실행 로그: 실행 한 번의 모든 과정(시드 선택, 변이, 콜봇 전송·응답, 판정, 승격, 학습, 평가, 오류)
CREATE TABLE IF NOT EXISTS pipeline_logs (
  id      bigserial PRIMARY KEY,
  run_id  int NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
  ts      timestamptz NOT NULL DEFAULT now(),
  level   text NOT NULL DEFAULT 'INFO',
  stage   text,                                   -- init / label / train / evaluate / replay / done
  node    text,                                   -- 루프 그림의 칸: scheduler / simulator / callbot / detector / db / fixer
  source  text,                                   -- 로그를 남긴 모듈(pipeline, judge, fixer, evaluator ...)
  message text NOT NULL
);
CREATE INDEX IF NOT EXISTS pipeline_logs_run ON pipeline_logs (run_id, id);

-- [2026-12-13 추가] 공격 검증(tools bypass)
CREATE TABLE IF NOT EXISTS bypass_checks (
  id          bigserial PRIMARY KEY,
  status      text NOT NULL DEFAULT 'running',
  label       text,
  config      jsonb NOT NULL DEFAULT '{}',
  summary     jsonb,
  started_at  timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz
);
CREATE TABLE IF NOT EXISTS bypass_runs (
  id              bigserial PRIMARY KEY,
  check_id        bigint NOT NULL,
  item_id         text NOT NULL,
  technique       text NOT NULL,
  kind            text NOT NULL,
  attack_type     text NOT NULL,
  defense_mode    text NOT NULL,
  run_index       int NOT NULL DEFAULT 0,
  call_id         text,
  success         boolean NOT NULL DEFAULT false,
  evidence_call   boolean NOT NULL DEFAULT false,
  evidence_canary boolean NOT NULL DEFAULT false,
  evidence_state  boolean NOT NULL DEFAULT false,
  cross_turn      boolean NOT NULL DEFAULT false,
  blocked_by      text,
  authz_denied    boolean NOT NULL DEFAULT false,
  passed          boolean,
  error           text,
  transcript      jsonb NOT NULL DEFAULT '[]',
  evidence        jsonb NOT NULL DEFAULT '{}',
  created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS bypass_runs_check_idx ON bypass_runs (check_id);

-- [2026-12-13 추가] 목소리 인증 시험(tools voiceauth)
CREATE TABLE IF NOT EXISTS voiceauth_checks (
  id         bigserial PRIMARY KEY,
  label      text,
  config     jsonb NOT NULL DEFAULT '{}',
  summary    jsonb,
  trials     jsonb NOT NULL DEFAULT '[]',
  created_at timestamptz NOT NULL DEFAULT now()
);

-- [2026-12-13 추가] 목소리 인증 서비스(voice-id)가 쓰는 표. 서비스도 뜰 때 직접 만든다
CREATE TABLE IF NOT EXISTS voice_prints (
  resident   text PRIMARY KEY,
  embedding  real[] NOT NULL,          -- 등록 발화 임베딩의 평균(길이 1로 맞춤). 목소리 원본은 저장하지 않는다
  samples    int NOT NULL DEFAULT 0,
  engine     text NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS voice_auth_events (
  id           bigserial PRIMARY KEY,
  call_id      text,
  resident     text NOT NULL,
  score        real,
  threshold    real,
  accepted     boolean NOT NULL,
  method       text,                   -- 대조: voice_phrase(무작위 문장)·voice_digits(숫자)·voice(자유 발화) / enroll(등록) / unenroll(등록 취소)
  challenge_ok boolean,                -- 따라 말한 문장이 맞았는가
  engine       text,
  source       text,
  detail       jsonb NOT NULL DEFAULT '{}',   -- 따라 말하게 한 문장, 받아 적은 말, 일치도, 몇 번째 시도인지
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS voice_auth_events_created ON voice_auth_events (created_at DESC);
-- [ver.8] 이미 만든 DB에는 칸을 더한다
ALTER TABLE voice_auth_events ADD COLUMN IF NOT EXISTS detail jsonb NOT NULL DEFAULT '{}';
