# 서버 배포 · Ubuntu 22.04

팀만 쓰는 시연 서버입니다. **앱은 로컬에서 쓰던 그대로** 돌리고,
외부 차단은 앱이 아니라 **보안 그룹**에서 합니다.

- m3.small (2 CPU / 2GB) 로 충분합니다. 다만 빌드 때문에 **스왑 2GB** 를
  반드시 넣으십시오 (아래 1단계). 안 넣으면 `next build` 가 OOM 으로 죽습니다
- 실측 사용량 · 모델 332MB + API 80MB + 웹 150MB + OS 250MB = **약 800MB**

---

## 0. 먼저 · 접근 제한

앱에 아무 잠금도 걸지 않았습니다. 시연 계정 비밀번호는 소스에 있고
회원가입도 열려 있습니다. **그러니 포트를 아무에게나 열면 안 됩니다.**

콘솔의 보안 그룹에서 이렇게 두십시오.

| 포트 | 열 대상 |
|---|---|
| 22 (SSH) | 팀 IP 만 |
| 3000 (웹) | **팀 IP 만** |
| 4000 · 8000 | **열지 않음** (서버 안에서만 씀) |

발표장에서 쓰시려면 그날 **공용 PC 와 노트북이 쓰는 공인 IP** 를 미리
확인해 규칙에 추가하십시오. `https://ifconfig.me` 로 확인됩니다.

> 이렇게 하면 "우리만 접근" 이 의도가 아니라 실제 통제가 됩니다.
> 앱 쪽은 로컬과 완전히 동일하게 남습니다.

---

## 1. 서버 기본 준비

```bash
sudo apt update && sudo apt install -y git curl build-essential

# 스왑 2GB (m3.small 이면 필수)
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Node 22 · 22.04 기본 apt 판은 너무 낮아서 쓸 수 없다
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs
node -v        # v22.x 확인

# Python · 22.04 기본은 3.10 이고 그대로 쓴다 (3.11 전용 문법 없음)
sudo apt install -y python3-venv python3-dev
python3 -V
```

## 2. 파일 올리기

`edc_platform` 과 `edc_screening_app` 두 폴더가 **같은 부모 아래** 있어야
합니다. 모델 서비스가 두 단계 위에서 `edc_screening_app` 을 찾습니다.

```
/home/ubuntu/edc/
├── edc_platform/
└── edc_screening_app/
```

`node_modules` · `.next` · `__pycache__` 는 빼고 올리십시오. 로컬에서
만들어 둔 백업 zip 이 정확히 그 구성입니다.

```bash
# 로컬에서
scp "PoC_백업_20261101_2227_RF.zip" ubuntu@<서버IP>:~/
# 서버에서
mkdir -p ~/edc && unzip -q ~/PoC_백업_*.zip -d ~/edc
```

> 그 zip 은 RF 시절 백업입니다. **지금 상태로 새로 압축해 올리십시오.**
> 모델이 XGB 로 바뀌었고 `models/` 안의 산출물이 다릅니다.

## 3. 모델 서비스

```bash
cd ~/edc
python3 -m venv venv
./venv/bin/pip install -U pip
./venv/bin/pip install -r edc_screening_app/requirements-server.txt
```

**설치가 끝나면 반드시 검증하십시오.** 판본이 달라져 예측이 어긋나지
않았는지 보는 시험입니다.

```bash
cd ~/edc/edc_screening_app
../venv/bin/python scripts/verify_model.py
```

```
대조 1,126건 · 최대 오차 2.972e-08 · 평균 5.092e-09
Top-k 286 재현 · 선정 불일치 0건
검증 통과
```

이 숫자가 안 나오면 **배포를 멈추고** 판본을 맞추십시오. 특히
`scikit-learn` 이 1.8 대가 아니면 전처리 객체가 다르게 풀립니다.

## 4. API · 웹 빌드

```bash
cd ~/edc/edc_platform/api && npm ci && npm run build
cd ~/edc/edc_platform/web && npm ci && npm run build
```

`web` 빌드가 제일 무겁습니다. 스왑이 없으면 여기서 죽습니다.

## 5. 서비스 등록

```bash
sudo cp ~/edc/edc_platform/deploy/*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now edc-model edc-api edc-web
sudo systemctl status edc-model edc-api edc-web --no-pager
```

재부팅해도 알아서 올라오고, 죽으면 5초 뒤 다시 뜹니다.

```bash
# 로그
journalctl -u edc-model -f
journalctl -u edc-api -f

# 코드를 고쳐 다시 올렸을 때
cd ~/edc/edc_platform/web && npm run build
sudo systemctl restart edc-web
```

## 6. 확인

```bash
curl -s localhost:8000/health | head -c 200     # 모델
curl -s localhost:4000/health | head -c 200     # API
curl -s -o /dev/null -w '%{http_code}\n' localhost:3000
```

브라우저에서 `http://<서버IP>:3000`.

시연 계정은 `api/` 에서 `npm run seed` 로 만들고, 비밀번호는 그때 넣은
`SEED_PASSWORD` 입니다.

```
consultant@chemtopia.test   /   <SEED_PASSWORD>
```

---

## 알아 둘 것

**HTTPS 가 아닙니다.** 평문 HTTP 로 돕니다. 쿠키 secure 플래그가 꺼져
있어 그대로 동작합니다. 팀 IP 만 열어 두는 전제이므로 이 구성으로
둡니다. 나중에 외부에 공개하려면 도메인과 인증서를 붙이고
`NODE_ENV=production` · `SECURE_COOKIE=1` 로 바꿔야 합니다.

**첫 판정만 느립니다.** 모델이 적재되는 4~5초입니다. 그 뒤로는 한 건에
0.1초입니다. 발표 전에 아무 물질이나 한 번 돌려 **미리 데워 두십시오.**

**DB 는 SQLite 한 파일**입니다 — `edc_platform/api/data/app.db`.
백업은 그 파일만 복사하면 됩니다.

**모델 서비스는 절대 밖에 열지 마십시오.** 인증이 없어서, 열면 크레딧
차감 없이 추론을 부를 수 있습니다. systemd 유닛이 `--host 127.0.0.1` 로
묶어 두었으니 그대로 두십시오.
