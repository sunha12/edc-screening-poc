# -*- coding: utf-8 -*-
"""EPA ER·AR 참조표를 **CTX API 에서** 만든다.

전에는 받아 둔 문헌 등급 파일(EDSP ER/AR literature reference set)을 그대로
썼다. 지금은 EPA CompTox(CTX) API 로 직접 받는다 — 출처가 남의 손을 거친
파일이 아니라 기관의 API 다.

왜 어세이 쪽에서 받는가
    물질 하나의 생물활성을 통째로 받으면 23.7MB 가 온다 (비스페놀 A 기준).
    7,039건에 그 짓을 할 수 없다. 반대로 **어세이 하나를 받으면 그 어세이에서
    측정된 모든 물질**이 한 번에 온다. ER·AR 어세이는 79개뿐이므로 79번만
    받으면 참조표가 완성된다.

무엇을 ER·AR 로 보는가
    어세이 사전의 `gene[].officialSymbol` 이 ESR1·ESR2·AR 인 것만 쓴다.
    이름으로 거르면 `APR_HepG2_MitoMass_1hr` 같은 것이 섞인다 — 설명문에
    estrogen 이 한 번 나온다는 이유로 걸린다.

판정값
    `hitc` 가 활성 여부다. invitrodb v4 부터 0~1 연속값이라 0.5 를 넘으면
    활성으로 센다. 같은 물질·같은 어세이가 여러 줄로 오면(시료가 여럿)
    가장 높은 값을 쓴다 — 한 번이라도 활성이면 활성으로 본다.

출력 · models/epa_er_ar.json
    {source, note, builtAt, assays, substances, byDtxsid, byCas}
    substances[i] = {dtxsid, casrn, name,
                     er: {tested, active}, ar: {tested, active},
                     activeAssays: [어세이 이름 …]}

사용 · python scripts/build_epa_reference.py [--out 경로] [--cache 폴더]
       키는 edc_platform/model/.env 의 CTX_API_KEY 를 읽는다.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
APP = HERE.parent                       # edc_screening_app
ROOT = APP.parent                       # 캡스톤
ENV = ROOT / "edc_platform" / "model" / ".env"
OUT = APP / "models" / "epa_er_ar.json"

BASE = "https://comptox.epa.gov/ctx-api"
#: 이 세 유전자만 ER·AR 로 본다.
GENES = {"ESR1": "er", "ESR2": "er", "AR": "ar"}
#: invitrodb v4 의 hitc 는 연속값이다.
HIT = 0.5


def read_key() -> str:
    """키가 없으면 **정상 종료**한다.

    월 1회 타이머가 이 스크립트를 돌린다. 키를 아직 넣지 않았을 때
    0 이 아닌 값으로 끝내면 systemd 가 실패로 기록하고 경보가 쌓인다.
    키가 없는 것은 고장이 아니라 「아직 등록 안 됨」이므로, 기존 참조표를
    그대로 두고 조용히 끝낸다.
    """
    k = ""
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            if line.startswith("CTX_API_KEY="):
                k = line.split("=", 1)[1].strip()
                break
    if not k:
        print("CTX_API_KEY 가 없습니다. 기존 참조표를 그대로 둡니다.")
        raise SystemExit(0)
    return k


def get(path: str, key: str, timeout: int = 300) -> object:
    req = urllib.request.Request(
        BASE + path,
        headers={"x-api-key": key, "accept": "application/json",
                 "User-Agent": "EDC-Screening/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read().decode("utf-8"))


def er_ar_assays(key: str, cache: pathlib.Path | None,
                 source: str = "") -> dict[int, tuple[str, str]]:
    """aeid → (er|ar, 어세이 이름).

    `source` 를 주면 그 실험실 것만 쓴다. 기본값은 TOX21 이다 — 학습
    라벨이 Tox21 이라 같은 축에서 비교되고, 작용제·길항제가 나뉘어 있어
    화면에 그대로 옮길 수 있다. 전부 받으려면 `--source ""` 로 둔다.
    """
    raw = None
    if cache:
        f = cache / "assays.json"
        if f.exists():
            raw = json.loads(f.read_bytes().decode("utf-8"))
    if raw is None:
        print("어세이 사전 받는 중 …", flush=True)
        raw = get("/bioactivity/assay/", key)
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "assays.json").write_text(
                json.dumps(raw), encoding="utf-8")
    out: dict[int, tuple[str, str]] = {}
    for a in raw:
        for g in (a.get("gene") or []):
            if not isinstance(g, dict):
                continue
            sym = (g.get("officialSymbol") or "").upper()
            if source and not (a.get("assaySourceName") or "").upper().startswith(source):
                break
            if sym in GENES:
                out[a["aeid"]] = (GENES[sym],
                                  a.get("assayComponentEndpointName") or str(a["aeid"]))
                break
    return out


def fetch_assay(aeid: int, key: str, cache: pathlib.Path | None
                ) -> tuple[dict[str, float] | None, dict[str, tuple[str, str]]]:
    """어세이 하나의 결과를 {dtxsid: hitc} 와 {dtxsid: (cas, 이름)} 로 줄인다.

    **받아 둔 것이 있으면 다시 받지 않는다.** 응답이 20MB 를 넘고 한 건에
    2~3분이 걸려, 중간에 끊기면 처음부터 다시 받는 것이 큰 손해다. 실제로
    한 번 `IncompleteRead` 로 끊겨 7분을 날렸다.

    끊김은 종류를 가리지 않고 다시 시도한다 — `IncompleteRead` 는
    `URLError` 가 아니라 `HTTPException` 이라 좁게 잡으면 빠져나간다.
    """
    f = (cache / f"aeid_{aeid}.json") if cache else None
    if f is not None and f.exists():
        try:
            d = json.loads(f.read_bytes().decode("utf-8"))
            return ({k: float(v[0]) for k, v in d.items()},
                    {k: (v[1], v[2]) for k, v in d.items()})
        except Exception:  # noqa: BLE001 — 깨졌으면 다시 받는다
            pass

    rows = None
    for attempt in (1, 2, 3, 4):
        try:
            rows = get(f"/bioactivity/data/search/by-aeid/{aeid}", key)
            break
        except Exception as e:  # noqa: BLE001 — 망 문제는 종류를 안 가린다
            if attempt == 4:
                print(f"    받기 실패 · {type(e).__name__}", flush=True)
                return None, {}
            wait = 10 * attempt
            print(f"    {type(e).__name__} · {wait}초 뒤 다시 ({attempt}/3)",
                  flush=True)
            time.sleep(wait)

    best: dict[str, float] = {}
    meta: dict[str, tuple[str, str]] = {}
    for r in rows or []:
        d = r.get("dtxsid")
        h = r.get("hitc")
        if not d or h is None:
            continue
        try:
            h = float(h)
        except (TypeError, ValueError):
            continue
        # 같은 물질이 여러 시료로 오면 가장 높은 값을 쓴다.
        if h > best.get(d, -1.0):
            best[d] = h
        meta.setdefault(d, (r.get("casn") or "", r.get("chnm") or ""))
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(
            {k: [best[k], meta[k][0], meta[k][1]] for k in best}),
            encoding="utf-8")
    return best, meta


def add_inchikeys(subs: list[dict], key: str, cache: pathlib.Path | None) -> int:
    """DTXSID 를 묶음 조회해 구조를 받고, InChIKey 를 붙인다.

    **왜 필요한가.** 어세이 응답에는 DTXSID 와 CAS 만 있다. 우리 분자에는
    CAS 가 없는 것이 많아 CAS 로만 맞추면 상당수를 놓친다. 구조에서 만든
    InChIKey 앞 14자(골격)로 맞추면 표기 차이에 걸리지 않는다.

    조회는 **한 번에 200개씩** 묶어 보낸다. 8,947건이 45번이면 끝나고
    응답도 작다. 물질마다 상세를 부르면 2.4KB × 8,947 이라 훨씬 느리다.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    f = (cache / "dtx_smiles.json") if cache else None
    smi: dict[str, str] = {}
    if f is not None and f.exists():
        try:
            smi = json.loads(f.read_bytes().decode("utf-8"))
        except Exception:  # noqa: BLE001
            smi = {}

    todo = [x["dtxsid"] for x in subs if x["dtxsid"] not in smi]
    for i in range(0, len(todo), 200):
        chunk = todo[i:i + 200]
        for attempt in (1, 2, 3):
            try:
                req = urllib.request.Request(
                    BASE + "/chemical/search/equal/",
                    data=chr(10).join(chunk).encode(), method="POST",
                    headers={"x-api-key": key, "accept": "application/json",
                             "content-type": "text/plain",
                             "User-Agent": "EDC-Screening/1.0"})
                with urllib.request.urlopen(req, timeout=120) as fh:
                    rows = json.loads(fh.read().decode("utf-8"))
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 3:
                    print(f"    구조 조회 실패 · {type(e).__name__}", flush=True)
                    rows = []
                else:
                    time.sleep(5 * attempt)
        for r in rows or []:
            d = r.get("dtxsid")
            if d:
                smi[d] = r.get("smiles") or ""
        print(f"    구조 {min(i + 200, len(todo)):>6}/{len(todo)}", flush=True)
        if f is not None:
            f.write_text(json.dumps(smi), encoding="utf-8")

    n = 0
    for x in subs:
        sm = smi.get(x["dtxsid"]) or ""
        mol = Chem.MolFromSmiles(sm) if sm else None
        if mol is None:
            x["inchikey"] = ""
            continue
        try:
            x["inchikey"] = Chem.MolToInchiKey(mol)
            n += 1
        except Exception:  # noqa: BLE001
            x["inchikey"] = ""
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default="")
    ap.add_argument("--limit", type=int, default=0, help="어세이 몇 개만 (시험용)")
    ap.add_argument("--source", default="TOX21",
                    help='실험실 이름 앞글자. 빈 값이면 전부 (기본 TOX21)')
    args = ap.parse_args()

    key = read_key()
    cache = pathlib.Path(args.cache) if args.cache else None
    assays = er_ar_assays(key, cache, args.source.strip().upper())
    aeids = sorted(assays)
    if args.limit:
        aeids = aeids[:args.limit]
    n_er = sum(1 for v in assays.values() if v[0] == "er")
    print(f"ER·AR 어세이 {len(assays)}개 (ER {n_er} · AR {len(assays) - n_er})"
          f" · 이번에 받을 것 {len(aeids)}개", flush=True)

    #: dtxsid → 모은 값
    sub: dict[str, dict] = {}
    t0 = time.time()
    for i, aeid in enumerate(aeids, 1):
        kind, name = assays[aeid]
        best, meta = fetch_assay(aeid, key, cache)
        if best is None:
            print(f"  [{i}/{len(aeids)}] aeid {aeid} 건너뜀 (받지 못함)", flush=True)
            continue
        for d, h in best.items():
            c, nm = meta.get(d, ("", ""))
            s_ = sub.setdefault(d, {
                "dtxsid": d, "casrn": c, "name": nm,
                "er": {"tested": 0, "active": 0},
                "ar": {"tested": 0, "active": 0},
                "activeAssays": [],
            })
            if not s_["casrn"]:
                s_["casrn"] = c
            if not s_["name"]:
                s_["name"] = nm
            s_[kind]["tested"] += 1
            if h > HIT:
                s_[kind]["active"] += 1
                s_["activeAssays"].append(name)
        el = time.time() - t0
        print(f"  [{i}/{len(aeids)}] {name[:44]:46} {kind.upper():2} "
              f"물질 {len(best):>5} · 누적 {len(sub):>6} · {el / 60:.1f}분",
              flush=True)

    rows_out = sorted(sub.values(), key=lambda x: x["dtxsid"])
    for s in rows_out:
        s["activeAssays"] = sorted(set(s["activeAssays"]))
    print(f"{chr(10)}구조를 받아 InChIKey 를 붙이는 중 ({len(rows_out):,}건)", flush=True)
    n_key = add_inchikeys(rows_out, key, cache)
    print(f"  InChIKey {n_key:,}건", flush=True)
    data = {
        "source": ("EPA CompTox (CTX) API · bioactivity/data by-aeid"
                   + (f" · {args.source.strip().upper()}" if args.source.strip() else "")),
        "note": ("ER·AR 어세이에서 측정된 ToxCast·Tox21 결과. 유전자"
                 " ESR1·ESR2·AR 기준으로 어세이를 고르고, hitc > 0.5 를"
                 " 활성으로 센다. 문헌 종합 등급이 아니라 시험 결과다."),
        "builtAt": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "assays": {
            "total": len(assays),
            "er": n_er, "ar": len(assays) - n_er,
            "names": [assays[a][1] for a in aeids],
        },
        "substances": rows_out,
        "byDtxsid": {s["dtxsid"]: i for i, s in enumerate(rows_out)},
        "byCas": {s["casrn"]: i for i, s in enumerate(rows_out) if s["casrn"]},
        # 앞 14자(골격)로 맞춘다. 뒤쪽은 입체·염 표기라 같은 물질인데
        # 표기만 다른 건을 놓친다 — ECHA 참조표와 같은 기준이다.
        "byInchiKey14": {s["inchikey"][:14]: i for i, s in enumerate(rows_out)
                         if s.get("inchikey")},
    }
    out = pathlib.Path(args.out)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)
    act = sum(1 for s in rows_out if s["er"]["active"] or s["ar"]["active"])
    print(f"\n저장 · {out}  ({out.stat().st_size / 1e6:.1f}MB)")
    print(f"  물질 {len(rows_out):,}건 · ER·AR 어느 하나라도 활성 {act:,}건")
    print(f"  InChIKey 붙은 건 {sum(1 for s in rows_out if s.get('inchikey')):,}건")
    print(f"  걸린 시간 {(time.time() - t0) / 60:.1f}분")


if __name__ == "__main__":
    main()
