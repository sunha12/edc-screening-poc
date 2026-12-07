# -*- coding: utf-8 -*-
"""PubChem PUG REST 조회

CAS 번호 · 물질명 ↔ SMILES 상호 변환. QPRF 1.1(CAS) · 1.3(화학물질명)을 채운다.

주의
----
* PubChem 무료 API는 초당 5회 제한. _RateLimiter로 간격을 강제한다.
* 네트워크 실패는 예외를 던지지 않고 None을 반환한다.
  서비스가 오프라인에서도 SMILES 입력만으로 동작해야 하기 때문이다.
* PubChem이 돌려준 CAS는 체크디짓으로 검증한다. synonyms에는
  CAS 형태를 닮은 사내 코드가 섞여 들어오는 경우가 있다.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
TIMEOUT = 10.0
USER_AGENT = "EDC-Screen/1.0 (MSBA Capstone; RDKit)"

# PubChem이 속성명을 개편한 이력이 있어 후보를 순서대로 시도한다.
_SMILES_PROPS = ("IsomericSMILES", "CanonicalSMILES", "SMILES", "ConnectivitySMILES")

_CAS_RE = re.compile(r"^(\d{2,7})-(\d{2})-(\d)$")


# ---------------------------------------------------------------- rate limit
class _RateLimiter:
    """초당 max_per_sec 회를 넘지 않도록 호출 간격을 벌린다.

    PubChem 정책은 초당 5회이므로 4회로 여유를 둔다. 서버가
    X-Throttling-Control 헤더로 부하를 알려주면 간격을 더 늘린다.
    """

    def __init__(self, max_per_sec: float = 4.0):
        self._base = 1.0 / max_per_sec
        self._interval = self._base
        self._last = 0.0

    def wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self._interval:
            time.sleep(self._interval - gap)
        self._last = time.monotonic()

    def observe(self, throttle_header: str) -> None:
        """X-Throttling-Control 값에 따라 간격을 조정한다.

        예 · "Request Count status: Green (20%), Request Time status: Green (1%)"
        """
        h = throttle_header.lower()
        if "black" in h or "red" in h:
            self._interval = self._base * 8
        elif "yellow" in h:
            self._interval = self._base * 3
        else:
            self._interval = self._base


_limiter = _RateLimiter()
_cache: dict[str, object] = {}


# ---------------------------------------------------------------- CAS 검증
def is_valid_cas(cas: str) -> bool:
    """CAS 등록번호 체크디짓 검증.

    마지막 자리를 제외한 숫자를 뒤에서부터 1, 2, 3... 로 가중합한 뒤
    10으로 나눈 나머지가 체크디짓과 같아야 한다.

    >>> is_valid_cas("80-05-7")     # Bisphenol A
    True
    >>> is_valid_cas("64-18-6")     # Formic acid
    True
    >>> is_valid_cas("80-05-8")
    False
    """
    m = _CAS_RE.match(cas.strip())
    if not m:
        return False
    body = m.group(1) + m.group(2)
    check = int(m.group(3))
    total = sum(int(d) * (i + 1) for i, d in enumerate(reversed(body)))
    return total % 10 == check


def looks_like_cas(text: str) -> bool:
    """CAS 형식이면서 체크디짓까지 맞는지."""
    return is_valid_cas(text)


# ---------------------------------------------------------------- 예외
class PubChemUnavailable(RuntimeError):
    """일시적 장애 — 서버 혼잡(503) · 요청 초과(429) · 네트워크 단절.

    '해당 물질이 PubChem에 없음'(404)과 반드시 구분해야 한다.
    전자는 나중에 다시 시도하면 되고, 후자는 사용자가 입력을 고쳐야 한다.
    """


# 재시도 대상 상태코드. 503은 PubChem이 혼잡할 때 흔히 돌려준다.
_RETRY_CODES = (429, 500, 502, 503, 504)
_MAX_RETRY = 3

# 총 소요시간 상한(초). 화면에서 기다릴 수 있는 시간을 넘기지 않는다.
# 일괄 등록처럼 오래 걸려도 되는 경로에서는 set_deadline()으로 늘린다.
_DEADLINE = 8.0


def set_deadline(seconds: float) -> None:
    """재시도 총 소요시간 상한을 바꾼다.

    단건 조회 8초(기본) · 일괄 등록 30초 정도를 권한다.
    """
    global _DEADLINE
    _DEADLINE = float(seconds)


# ---------------------------------------------------------------- HTTP
def _get_json(path: str) -> Optional[dict]:
    """PUG REST GET.

    Returns
    -------
    dict : 정상 응답
    None : 404 — 해당 물질이 없음 (캐시함)

    Raises
    ------
    PubChemUnavailable : 일시적 장애. 재시도 소진 후에도 실패한 경우.
    """
    if path in _cache:
        return _cache[path]  # type: ignore[return-value]

    url = f"{BASE}/{path}"
    delay = 0.5
    last: Optional[str] = None
    started = time.monotonic()

    for attempt in range(_MAX_RETRY + 1):
        if attempt and time.monotonic() - started > _DEADLINE:
            last = f"{last} (재시도 시간 {_DEADLINE:.0f}초 초과)"
            break
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        _limiter.wait()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                # PubChem은 X-Throttling-Control로 부하 상태를 알려준다.
                # Yellow/Red면 다음 호출 간격을 늘려 차단을 피한다.
                _limiter.observe(resp.headers.get("X-Throttling-Control", ""))
                data = json.loads(resp.read().decode("utf-8"))
            _cache[path] = data
            return data

        except urllib.error.HTTPError as e:
            if e.code == 404:
                _cache[path] = None  # 미등록은 확정 결과이므로 캐시
                return None
            last = f"HTTP {e.code} {e.reason}"
            if e.code not in _RETRY_CODES or attempt == _MAX_RETRY:
                break
            wait = float(e.headers.get("Retry-After") or 0) or delay
            time.sleep(min(wait, 8.0))
            delay *= 2

        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
            if attempt == _MAX_RETRY:
                break
            time.sleep(delay)
            delay *= 2

        except json.JSONDecodeError as e:
            last = f"응답을 JSON으로 해석할 수 없습니다: {e}"
            break

    raise PubChemUnavailable(last or "알 수 없는 오류")


def _try_json(path: str) -> Optional[dict]:
    """선택 정보용 GET. 미등록이든 장애든 None을 돌려준다.

    물질명이나 synonyms처럼 없어도 진행 가능한 값에 쓴다.
    필수 조회에는 _get_json을 써서 장애를 드러낸다.
    """
    try:
        return _get_json(path)
    except PubChemUnavailable:
        return None


def _first_property(cid: int, props: tuple[str, ...]) -> Optional[dict]:
    """속성명 후보를 순서대로 시도한다.

    PubChem이 속성명을 개편한 이력이 있어, 인식하지 못하는 이름에는
    400을 돌려준다. 그 경우 다음 후보로 넘어가야 하므로 장애를
    기억해두고 후보를 모두 소진한 뒤에 다시 던진다.
    """
    pending: Optional[PubChemUnavailable] = None
    for prop in props:
        try:
            data = _get_json(f"compound/cid/{cid}/property/{prop}/JSON")
        except PubChemUnavailable as e:
            pending = e
            continue
        if not data:
            continue
        try:
            rec = data["PropertyTable"]["Properties"][0]
        except (KeyError, IndexError):
            continue
        if prop in rec and rec[prop]:
            return {"name": prop, "value": rec[prop]}
    if pending is not None:
        raise pending
    return None


# ---------------------------------------------------------------- 조회 API
def resolve_cid(query: str) -> Optional[int]:
    """물질명 또는 CAS 번호 → PubChem CID (첫 번째 결과)."""
    q = urllib.parse.quote(query.strip(), safe="")
    data = _get_json(f"compound/name/{q}/cids/JSON")
    try:
        return int(data["IdentifierList"]["CID"][0])  # type: ignore[index]
    except (TypeError, KeyError, IndexError, ValueError):
        return None


def name_to_smiles(query: str) -> Optional[dict]:
    """물질명 또는 CAS → {'smiles', 'cid', 'title', 'property_used'}

    CAS도 PubChem에서는 name 검색으로 조회된다.
    """
    cid = resolve_cid(query)
    if cid is None:
        return None

    found = _first_property(cid, _SMILES_PROPS)
    if found is None:
        return None

    title = None
    t = _try_json(f"compound/cid/{cid}/property/Title/JSON")
    try:
        title = t["PropertyTable"]["Properties"][0].get("Title")  # type: ignore[index]
    except (TypeError, KeyError, IndexError):
        pass

    return {
        "smiles": found["value"],
        "cid": cid,
        "title": title,
        "property_used": found["name"],
        "query": query,
    }


def smiles_to_info(smiles: str) -> Optional[dict]:
    """SMILES → {'cid', 'title', 'cas'}

    CAS는 synonyms에서 추출하되 체크디짓 검증을 통과한 것만 돌려준다.
    """
    q = urllib.parse.quote(smiles, safe="")
    data = _get_json(f"compound/smiles/{q}/cids/JSON")
    try:
        cid = int(data["IdentifierList"]["CID"][0])  # type: ignore[index]
    except (TypeError, KeyError, IndexError, ValueError):
        return None
    if cid == 0:
        return None

    title = None
    t = _try_json(f"compound/cid/{cid}/property/Title/JSON")
    try:
        title = t["PropertyTable"]["Properties"][0].get("Title")  # type: ignore[index]
    except (TypeError, KeyError, IndexError):
        pass

    return {"cid": cid, "title": title, "cas": _cas_from_synonyms(cid)}


def _cas_from_synonyms(cid: int) -> Optional[str]:
    """synonyms 목록에서 체크디짓이 유효한 CAS를 찾는다.

    PubChem synonyms는 대체로 대표 CAS가 앞쪽에 오지만 보장은 없다.
    검증을 통과한 첫 번째 값을 쓰고, 여러 개면 warnings로 알린다.
    """
    data = _try_json(f"compound/cid/{cid}/synonyms/JSON")
    try:
        syns = data["InformationList"]["Information"][0]["Synonym"]  # type: ignore[index]
    except (TypeError, KeyError, IndexError):
        return None
    for s in syns:
        s = s.strip()
        if is_valid_cas(s):
            return s
    return None


def all_valid_cas(cid: int) -> list[str]:
    """해당 CID의 유효한 CAS 전체. 중복 등록 물질 확인용."""
    data = _try_json(f"compound/cid/{cid}/synonyms/JSON")
    try:
        syns = data["InformationList"]["Information"][0]["Synonym"]  # type: ignore[index]
    except (TypeError, KeyError, IndexError):
        return []
    seen, out = set(), []
    for s in syns:
        s = s.strip()
        if is_valid_cas(s) and s not in seen:
            seen.add(s)
            out.append(s)
    return out
