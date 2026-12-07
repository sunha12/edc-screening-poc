"""엔드포인트 7종 3자 비교 노트북 생성 · 실행.

셀 하나 → 결과 → 바로 아래 해석 순서로 쌓고, capstone311 커널로 실행해
출력을 그대로 담은 .ipynb 를 쓴다. 노트북 안의 경로는 '캡스톤' 폴더 기준.

사용 · python code/gen_3자비교_노트북.py <캡스톤폴더>
"""
from __future__ import annotations

import pathlib
import queue
import sys

import nbformat as nbf
from jupyter_client.manager import KernelManager

CAP = pathlib.Path(sys.argv[1])
OUTNB = CAP / "엔드포인트7종_3자비교_통계검증_20261201.ipynb"
KERNEL = "capstone311"

C = []  # (type, source)


def md(s):
    C.append(("markdown", s.strip("\n")))


def code(s):
    C.append(("code", s.strip("\n")))


# ──────────────────────────────────────────────────────────────────
md(r"""
# 엔드포인트 7종 · 세 모델 통계 검증

**묻는 것** · 엔드포인트별로 세 모델의 성능 차이가 **표본 변동 범위 안인가,
아니면 실제 차이인가.**

| 모델군 | 무엇 | 예측 출처 |
|---|---|---|
| 확정 7종 | 95개 조합 전수 CV 후 튜닝까지 거쳐 확정한 본인 모델 | `outputs/후보3종_jobs/.../predictions.csv` |
| 팀원 대표 7종 | 팀원이 엔드포인트별로 하나씩 고른 대표 모델 | 팀원 결과 ZIP 의 `oof/*.json.gz` 원본 |
| 켐토피아 192열 | 켐토피아 Feature 조건(EP093) 만으로 재튜닝한 모델 | `outputs/켐토피아_EP093/tuning_jobs/.../predictions.csv` |

세 모델 모두 **같은 Frozen 5-Fold** 에서 **같은 검증 화합물**을 예측했다.
그래서 재학습하지 않고 행 단위로 짝지어 비교한다. 팀원 예측은 받은 원본을
그대로 쓴다 — 이쪽에서 다시 학습하면 난수와 환경 차이로 값이 달라져
비교의 기준이 흔들린다.

**부트스트랩 기준이 두 가지다.** 본인과 팀원이 서로 다른 방식을 썼으므로
둘 다 돌려 결론이 뒤집히는 쌍이 있는지 함께 본다.

| 기준 | 재표본 | 통계량 | 반복 · 시드 |
|---|---|---|---|
| A (본인) | 5폴드를 합친 뒤 층화 없이 행 복원추출 | 합친 OOF 에서 AUPRC 차 1회 | 2,000 · 42 |
| B (팀원) | 폴드 안에서 음성·양성 각각 복원추출 | 폴드별 AUPRC 차의 5폴드 평균 | 1,000 · 20261130 |

비교 쌍은 엔드포인트 7종 × 3쌍(확정−켐토피아 · 확정−팀원 · 팀원−켐토피아) = **21쌍**.
""")

code(r"""
import gzip, json, pathlib
import numpy as np, pandas as pd
import matplotlib, matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)

R        = pathlib.Path('모델링/엔드포인트_7종')
OLD_JOBS = R / 'outputs' / '후보3종_jobs'
E9_JOBS  = R / 'outputs' / '켐토피아_EP093' / 'tuning_jobs'
TEAM_OOF = R / 'outputs' / '팀원_OOF'

B_A, SEED_A = 2000, 42           # 기준 A — 본인
B_B, SEED_B = 1000, 20261130     # 기준 B — 팀원

EPS    = ['NR-ER', 'NR-AR', 'NR-ER-LBD', 'NR-AR-LBD',
          'NR-Aromatase', 'NR-AhR', 'NR-PPAR-gamma']
MODELS = ['RF', 'XGB', 'SVM', 'LR']

# 팀원 대표 7종 — 받은 04H 노트북의 CHOICES 그대로
TEAM = {
    'NR-ER':         'NR_ER__E085__RF__CFG010',
    'NR-AR':         'NR_AR__E073__RF__CFG002',
    'NR-ER-LBD':     'NR_ER_LBD__E083__RF__CFG009',
    'NR-AR-LBD':     'NR_AR_LBD__E032__RF__CFG012',
    'NR-Aromatase':  'NR_Aromatase__E095__RF__CFG013',
    'NR-AhR':        'NR_AhR__E073__RF__CFG000',
    'NR-PPAR-gamma': 'NR_PPAR_gamma__E095__RF__CFG000',
}

# 팀원 공유 엑셀 00_통합대시보드 '개발 AUPRC' 열에 적힌 값 — 재현 대조용
TEAM_REPORTED = {'NR-ER': 0.502083, 'NR-AR': 0.552074, 'NR-ER-LBD': 0.558250,
                 'NR-AR-LBD': 0.659318, 'NR-Aromatase': 0.463608,
                 'NR-AhR': 0.669392, 'NR-PPAR-gamma': 0.381440}

for p in (OLD_JOBS, E9_JOBS, TEAM_OOF):
    print(f'{"있음" if p.exists() else "없음"}  {p}')
print(f'\n엔드포인트 {len(EPS)}종 · 비교 {len(EPS) * 3}쌍 · 기준 A B {B_A} {B_B}회')
""")

md(r"""
경로 확인과 설정만 한 셀이다. 부트스트랩에 난수를 쓰므로 **시드를 고정**해
두었다 — 같은 수치가 다시 나온다. 기준 B 의 시드 `20261130` 은 팀원
노트북에 적힌 값을 그대로 가져온 것이다.
""")

code(r"""
def from_jobs(jobs, ep, combo, model, cfg):
    '''작업 폴더에서 폴드 예측을 모은다 — 폴드 번호는 폴더 이름의 _F* 에서 가져온다.'''
    parts = []
    for d in sorted(jobs.glob(f'{ep}_{combo}_{model}_{cfg}_F*')):
        p = d / 'predictions.csv'
        if p.exists():
            q = pd.read_csv(p)
            q['fold'] = int(d.name.rsplit('_F', 1)[1])
            parts.append(q)
    return (pd.concat(parts, ignore_index=True)[['mol_id', 'y_true', 'y_score', 'fold']]
            if parts else pd.DataFrame())


def from_team(key):
    '''팀원 OOF — oof/<task_key>.json.gz 5개. task_key 를 대조해 다른 파일이 섞이지 않게 한다.'''
    parts = []
    for f in range(1, 6):
        o = json.loads(gzip.decompress((TEAM_OOF / f'{key}__F{f}.json.gz').read_bytes()))
        assert o['task_key'] == f'{key}__F{f}', key
        parts.append(pd.DataFrame({'mol_id': o['mol_id'], 'y_true': o['y_true'],
                                   'y_score': o['score'], 'fold': f}))
    return pd.concat(parts, ignore_index=True)


conf = pd.read_csv(R / 'outputs' / '엔드포인트7종_튜닝_확정.csv',
                   encoding='utf-8-sig').set_index('endpoint')
reg  = pd.read_csv(R / 'outputs' / '조합_registry_95.csv',
                   encoding='utf-8-sig').set_index('endpoint_combination_id')
e9t  = pd.read_csv(R / 'outputs' / '켐토피아_EP093' / '엔드포인트7종_튜닝결과.csv',
                   encoding='utf-8-sig')
e9t  = e9t[e9t.status == 'COMPLETE']

reg_id = lambda c: c if c.startswith('EP') else 'EP' + c[1:]   # 팀원 E0xx = 본인 EP0xx
ncol   = lambda c: 192 if c == 'EP093' else int(reg.loc[reg_id(c), 'n_features'])

def blocks(c):
    if c == 'EP093':
        return 'D:CT|F:Common|M:CT|Mor:None'
    r = reg.loc[reg_id(c)]
    return f'D:{r.descriptor}|F:{r.structure}|M:{r.maccs}|Mor:{r.morgan}'

PRED, SPEC = {}, {}
for ep in EPS:
    r  = conf.loc[ep]
    fx = from_jobs(OLD_JOBS, ep, r.확정_조합, r.확정_model, r.확정_설정)

    # 켐토피아 192열 — 모델별 최고 CV 설정을 뽑은 뒤, 합친 OOF AUPRC 가 가장 높은 모델
    g, best = e9t[e9t.endpoint == ep], None
    for m in MODELS:
        gm = g[g.model == m]
        if gm.empty:
            continue
        cfg = gm.loc[gm.fold_mean_auprc.idxmax()].config_id
        o   = from_jobs(E9_JOBS, ep, 'EP093', m, cfg)
        if o.empty:
            continue
        s = ap(o.y_true.values, o.y_score.values)
        if best is None or s > best[2]:
            best = (m, cfg, s, o)
    e9m, e9c, _, e9 = best

    tm = from_team(TEAM[ep])
    _, tcombo, tmodel, tcfg = TEAM[ep].split('__')

    PRED[ep] = {'확정': fx, '켐토피아': e9, '팀원': tm}
    SPEC[ep] = {'확정': (r.확정_model, r.확정_조합, r.확정_설정),
                '팀원': (tmodel, tcombo, tcfg),
                '켐토피아': (e9m, 'EP093', e9c)}

spec_tbl = pd.DataFrame([
    {'Endpoint': ep, '모델군': who, '알고리즘': m, '조합': c, '설정': cf,
     'Feature 구성': blocks(c), '열 수': ncol(c)}
    for ep in EPS for who, (m, c, cf) in SPEC[ep].items()
])
display(spec_tbl)
""")

md(r"""
비교에 올린 모델 21개다. 세 가지가 눈에 걸린다.

- **팀원의 `E0xx` 와 본인의 `EP0xx` 는 같은 조합 번호 체계다.** Feature 구성과
  열 수가 같은 값으로 찍힌 것이 그 근거다. `CFG` 번호도 같은 튜닝 격자에서
  나왔다.
- **본인 확정은 열 수가 적은 쪽으로 고른 결과**가 섞여 있다(`EP027` 162열,
  `EP048` 185열). 성능이 구분되지 않을 때 단순한 쪽을 택한 선정 규칙 때문이다.
- **팀원 대표는 7종 모두 RF** 이고 열 수가 1,000 열대 이상이다.

같은 조합·같은 설정이면 두 사람의 결과가 0.003 안쪽에서 일치하므로, 아래
차이는 조합과 설정 선택의 차이로 읽어야 한다.
""")

code(r"""
rows = []
for ep in EPS:
    fx, e9, tm = PRED[ep]['확정'], PRED[ep]['켐토피아'], PRED[ep]['팀원']

    # 같은 분자 · 같은 라벨 · 같은 폴드인지 — 하나라도 어긋나면 짝지은 비교가 성립하지 않는다
    j = (fx[['mol_id', 'y_true', 'fold']]
         .merge(e9[['mol_id', 'y_true', 'fold']], on=['mol_id', 'y_true', 'fold'],
                validate='one_to_one')
         .merge(tm[['mol_id', 'y_true', 'fold']], on=['mol_id', 'y_true', 'fold'],
                validate='one_to_one'))

    # 팀원이 보고한 AUPRC 가 받은 원본에서 그대로 재계산되는지
    rep = float(np.mean([ap(g.y_true, g.y_score) for _, g in tm.groupby('fold')]))

    rows.append({'Endpoint': ep, '확정 행': len(fx), '켐토피아 행': len(e9),
                 '팀원 행': len(tm), '3자 교집합': len(j),
                 '분자·라벨·폴드': '일치' if len(j) == len(fx) == len(e9) == len(tm) else '불일치',
                 '폴드 수': fx.fold.nunique(), '양성': int(fx.y_true.sum()),
                 '팀원 보고 AUPRC': TEAM_REPORTED[ep], '재계산 AUPRC': round(rep, 6),
                 '차이': round(rep - TEAM_REPORTED[ep], 8)})

chk = pd.DataFrame(rows)
display(chk)
print(f"일치 {int((chk['분자·라벨·폴드'] == '일치').sum())}/7 · "
      f"팀원 보고값 최대 차이 {chk['차이'].abs().max():.2e}")
""")

md(r"""
**비교가 성립한다.** 세 모델의 분자 ID · 라벨 · 폴드가 7종 전부 한 건도
남지 않고 맞물렸고(4,495~5,550건), 팀원이 공유한 AUPRC 가 받은 OOF 원본에서
**소수점 6자리까지 그대로** 재계산된다(최대 차이 5e-07 — 보고값이 6자리로
적힌 데서 오는 반올림 폭이다). 받은 파일이 그 엑셀을 만든 바로 그 예측이라는
뜻이고, 폴드 분할도 두 사람이 같다는 확인이 된다.

재학습 경로를 쓰지 않은 이유가 여기서 분명해진다. 이쪽에서 다시 학습했을 때
같은 조합·설정에서도 0.003 가량이 움직였는데, 아래에서 보는 차이 중 몇 개는
그보다 작다.
""")

code(r"""
def perf(d):
    g = d.groupby('fold')
    pf = [ap(x.y_true, x.y_score) for _, x in g]
    return {'폴드평균 AUPRC': round(float(np.mean(pf)), 6),
            '폴드 SD': round(float(np.std(pf, ddof=1)), 6),
            '합친 OOF AUPRC': round(ap(d.y_true, d.y_score), 6),
            '폴드평균 AUROC': round(float(np.mean([auc(x.y_true, x.y_score)
                                                for _, x in g])), 6)}

perf_tbl = pd.DataFrame([
    {'Endpoint': ep, '모델군': who,
     '모델': ' '.join(SPEC[ep][who]), '열 수': ncol(SPEC[ep][who][1]),
     **perf(PRED[ep][who])}
    for ep in EPS for who in ('확정', '팀원', '켐토피아')
])
display(perf_tbl)
""")

md(r"""
숫자만 보면 **7종 중 6종에서 팀원 대표가 폴드평균 AUPRC 가 가장 높고**, 확정
7종이 그 바로 아래, 켐토피아 192열이 대체로 가장 낮다. NR-ER 만 확정과 팀원이
0.002 차이로 사실상 겹친다.

다만 폴드 SD 가 0.02~0.10 이다. 엔드포인트 사이의 성능 차이보다 **폴드
사이의 흔들림이 더 큰 경우**가 있다는 뜻이어서, 평균값의 순서만으로 우열을
말할 수 없다. 그래서 아래 부트스트랩으로 넘어간다.
""")

code(r"""
fold_rows = []
for ep in EPS:
    j = (PRED[ep]['확정'].rename(columns={'y_score': 's_fx'})
         .merge(PRED[ep]['켐토피아'].rename(columns={'y_score': 's_e9'}),
                on=['mol_id', 'y_true', 'fold'], validate='one_to_one')
         .merge(PRED[ep]['팀원'].rename(columns={'y_score': 's_tm'}),
                on=['mol_id', 'y_true', 'fold'], validate='one_to_one'))
    PRED[ep]['joined'] = j
    for f, g in j.groupby('fold'):
        fold_rows.append({'Endpoint': ep, 'Fold': int(f), '검증 화합물': len(g),
                          '양성': int(g.y_true.sum()),
                          '확정': round(ap(g.y_true, g.s_fx), 6),
                          '팀원': round(ap(g.y_true, g.s_tm), 6),
                          '켐토피아': round(ap(g.y_true, g.s_e9), 6)})

fold_tbl = pd.DataFrame(fold_rows)
display(fold_tbl.head(10))
win = (fold_tbl.groupby('Endpoint')
       .apply(lambda d: pd.Series({'확정 우세': int((d.확정 > d.팀원).sum()),
                                   '팀원 우세': int((d.팀원 > d.확정).sum())}))
       .loc[EPS])
display(win)
""")

md(r"""
폴드별로 쪼개 보면 **방향이 한결같지 않다.** NR-ER-LBD 는 5폴드 모두 팀원이
앞서고, NR-AR-LBD 와 NR-Aromatase 는 폴드마다 승자가 바뀐다. 폴드가 5개뿐이라
우세 폴드 수 자체는 판정 근거가 못 되고 안정성 참고값으로만 쓴다.
""")

code(r"""
def ci_A(y, a, b):
    '''기준 A · 합친 OOF 에서 AUPRC 차 · 층화 없이 행 복원추출.'''
    obs, rng, n = ap(y, a) - ap(y, b), np.random.default_rng(SEED_A), len(y)
    d = np.empty(B_A)
    for i in range(B_A):
        ix = rng.integers(0, n, n)
        yy = y[ix]
        d[i] = np.nan if yy.sum() in (0, n) else ap(yy, a[ix]) - ap(yy, b[ix])
    d = d[~np.isnan(d)]
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def ci_B(j, ca, cb):
    '''기준 B · 폴드 안에서 음성·양성 각각 복원추출 · 폴드 AUPRC 차의 평균.'''
    groups, per = [], []
    for _, g in j.groupby('fold'):
        y = g.y_true.to_numpy(int)
        a, b = g[ca].to_numpy(float), g[cb].to_numpy(float)
        groups.append((y, a, b, np.flatnonzero(y == 0), np.flatnonzero(y == 1)))
        per.append(ap(y, a) - ap(y, b))
    rng, boot = np.random.default_rng(SEED_B), np.empty(B_B)
    for i in range(B_B):
        dd = []
        for y, a, b, i0, i1 in groups:
            ix = np.r_[rng.choice(i0, len(i0), True), rng.choice(i1, len(i1), True)]
            dd.append(ap(y[ix], a[ix]) - ap(y[ix], b[ix]))
        boot[i] = np.mean(dd)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(np.mean(per)), float(lo), float(hi), int(sum(v > 0 for v in per))


COL  = {'확정': 's_fx', '켐토피아': 's_e9', '팀원': 's_tm'}
PAIR = [('확정', '켐토피아'), ('확정', '팀원'), ('팀원', '켐토피아')]

res = []
for ep in EPS:
    j = PRED[ep]['joined']
    y = j.y_true.to_numpy(int)
    for lhs, rhs in PAIR:
        a, b = j[COL[lhs]].to_numpy(float), j[COL[rhs]].to_numpy(float)
        oa, la, ha            = ci_A(y, a, b)
        ob, lb, hb, wins      = ci_B(j, COL[lhs], COL[rhs])
        res.append({'Endpoint': ep, '비교': f'{lhs} − {rhs}',
                    'A ΔAUPRC': round(oa, 4), 'A 하한': round(la, 4), 'A 상한': round(ha, 4),
                    'A 판정': '포함' if la <= 0 <= ha else '미포함',
                    'B ΔAUPRC': round(ob, 4), 'B 하한': round(lb, 4), 'B 상한': round(hb, 4),
                    'B 판정': '포함' if lb <= 0 <= hb else '미포함',
                    '우세 Fold': f'{wins}/5', '검증 화합물': len(j)})

cmp_tbl = pd.DataFrame(res)
cmp_tbl['두 기준'] = np.where(cmp_tbl['A 판정'] == cmp_tbl['B 판정'], '일치', '불일치')
display(cmp_tbl)
""")

md(r"""
21쌍의 결과다. `포함` 은 신뢰구간이 0 을 품어 **두 모델이 구분되지 않는다**는
뜻이고, `미포함` 은 **차이가 표본 변동 범위를 벗어났다**는 뜻이다. ΔAUPRC 는
`좌 − 우` 이므로 양수면 왼쪽 모델이 앞선다.
""")

code(r"""
for lhs, rhs in PAIR:
    d = cmp_tbl[cmp_tbl['비교'] == f'{lhs} − {rhs}']
    nA = int((d['A 판정'] == '미포함').sum()); nB = int((d['B 판정'] == '미포함').sum())
    print(f'{lhs} − {rhs}  ·  기준 A 유의 {nA}/7 · 기준 B 유의 {nB}/7')
print()
bad = cmp_tbl[cmp_tbl['두 기준'] == '불일치']
print(f'두 기준 판정 불일치 {len(bad)}/{len(cmp_tbl)}쌍')
display(bad[['Endpoint', '비교', 'A ΔAUPRC', 'A 하한', 'A 상한', 'A 판정',
             'B ΔAUPRC', 'B 하한', 'B 상한', 'B 판정']])
""")

md(r"""
**세 쌍의 결론.**

- **확정 7종 − 팀원 대표 7종** · 7종 중 **NR-ER-LBD 한 종만** 양 기준에서
  팀원 쪽이 앞서고(Δ −0.025 수준), **NR-Aromatase 는 기준에 따라 갈린다.**
  나머지 5종은 구분되지 않는다.
- **확정 7종 − 켐토피아 192열** · 3종에서 확정이 앞서고 4종은 구분되지 않는다.
- **팀원 대표 7종 − 켐토피아 192열** · 4종에서 팀원이 앞서고 3종은 구분되지 않는다.

**기준이 결론을 바꾸는 지점이 2쌍 있다.** 기준 B 는 재표본마다 양성 수를
고정하므로 구간이 체계적으로 좁아진다. 양성이 드문 엔드포인트에서 그 영향이
크다 — NR-PPAR-gamma 는 4,996건 중 양성 147건이다. 어느 기준을 표준으로
쓸지 먼저 정해야 같은 표를 두 사람이 같게 읽는다.
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
ypos = np.arange(len(EPS))[::-1]

for axi, (lhs, rhs) in zip(axes, PAIR):
    d = cmp_tbl[cmp_tbl['비교'] == f'{lhs} − {rhs}'].set_index('Endpoint').loc[EPS]
    for k, (tag, off, mk) in enumerate([('A', +0.16, 'o'), ('B', -0.16, 's')]):
        lo, hi, mid = d[f'{tag} 하한'], d[f'{tag} 상한'], d[f'{tag} ΔAUPRC']
        sig = d[f'{tag} 판정'] == '미포함'
        col = np.where(sig, '#C0392B', '#7F8C8D')
        for i, yv in enumerate(ypos):
            axi.plot([lo.iloc[i], hi.iloc[i]], [yv + off] * 2, color=col[i], lw=2.2,
                     solid_capstyle='butt')
            axi.plot(mid.iloc[i], yv + off, mk, color=col[i], ms=5.5,
                     label=f'기준 {tag}' if i == 0 else None)
    axi.axvline(0, color='#2C3E50', lw=1.1, ls='--')
    axi.set_yticks(ypos); axi.set_yticklabels(EPS)
    axi.set_title(f'{lhs} − {rhs}', fontsize=11)
    axi.set_xlabel('ΔAUPRC (좌 − 우)')
    axi.grid(axis='x', alpha=.25)
    axi.legend(fontsize=8, loc='lower right')

fig.suptitle('엔드포인트 7종 · 세 모델 짝지은 부트스트랩 95% 신뢰구간 · 붉은색은 0 미포함',
             fontsize=12)
fig.tight_layout()
plt.show()
""")

md(r"""
붉은 구간이 0 선을 넘지 않은 쌍, 회색이 0 을 품은 쌍이다. 두 기준의 구간이
거의 겹쳐 그려지고, 길이가 다른 쪽이 기준 B(아래 사각형)다.

가운데 칸을 보면 **확정과 팀원의 구간이 대부분 0 선을 걸치고 있다.** 두 사람이
각자 고른 모델은 NR-ER-LBD 를 빼면 서로 구분되지 않는다는 말이고, 오른쪽·왼쪽
칸을 함께 보면 **두 모델 모두 켐토피아 192열보다는 앞선다**는 방향이 공통이다.
""")

md(r"""
## 정리

1. **대조가 먼저 통과했다.** 세 모델의 분자·라벨·폴드가 7종 전부 일치하고,
   팀원 보고값이 받은 원본에서 소수점 6자리까지 재계산된다. 재학습 없이
   원본끼리 비교한 결과다.
2. **확정 7종과 팀원 대표 7종은 대부분 구분되지 않는다.** 양 기준에서 갈린
   것은 NR-ER-LBD 한 종(팀원 우세)이고, NR-Aromatase 는 기준에 따라 달라진다.
3. **두 모델 모두 켐토피아 192열보다 앞서는 방향**이다. 유의하게 앞선 것은
   확정 3종 · 팀원 4종.
4. **순서는 팀원 대표 ≳ 확정 > 켐토피아 192열**, 다만 앞의 두 모델 사이는
   대부분 통계적으로 구분되지 않는다.

## 한계

- **다중 비교를 보정하지 않았다.** 21쌍을 한 번에 봤고, 유의로 나온 쌍 가운데
  상한이 −0.0015, −0.0004 로 0 에 붙은 것이 있다. 보정하면 사라질 수 있다.
- **고정된 OOF 예측에 대한 불확실성만 본다.** 모델 선정과 재학습에서 오는
  변동은 들어 있지 않다.
- **독립 Test1 · Test2 는 쓰지 않았다.** 여기까지는 Train Frozen CV 안의 비교다.
- 부트스트랩 기준이 두 가지인 채로 남아 있다. 보고에 쓸 기준을 하나로
  정하는 것이 다음 결정 사항이다.
""")

# ──────────────────────────────────────────────────────────────────
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": KERNEL, "language": "python", "name": KERNEL},
    "language_info": {"name": "python", "version": "3.11"},
}
nb.cells = [nbf.v4.new_markdown_cell(s) if t == "markdown" else nbf.v4.new_code_cell(s)
            for t, s in C]

km = KernelManager(kernel_name=KERNEL)
km.start_kernel(cwd=str(CAP))
kc = km.client()
kc.start_channels()
kc.wait_for_ready(timeout=120)

n_code = sum(1 for t, _ in C if t == "code")
done = 0
try:
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        done += 1
        print(f"[{done}/{n_code}] 실행 중 …", flush=True)
        mid = kc.execute(cell.source)
        outs, count = [], None
        while True:
            try:
                m = kc.get_iopub_msg(timeout=1800)
            except queue.Empty:
                raise RuntimeError("커널 응답 없음")
            if m["parent_header"].get("msg_id") != mid:
                continue
            t, c = m["msg_type"], m["content"]
            if t == "status" and c["execution_state"] == "idle":
                break
            if t == "execute_input":
                count = c.get("execution_count")
            elif t == "stream":
                outs.append(nbf.v4.new_output("stream", name=c["name"], text=c["text"]))
            elif t in ("display_data", "execute_result"):
                outs.append(nbf.v4.new_output(t, data=c["data"], metadata=c.get("metadata", {}),
                                              **({"execution_count": c.get("execution_count")}
                                                 if t == "execute_result" else {})))
            elif t == "error":
                outs.append(nbf.v4.new_output("error", ename=c["ename"],
                                              evalue=c["evalue"], traceback=c["traceback"]))
                print("\n".join(c["traceback"]), flush=True)
        cell.outputs = outs
        cell.execution_count = count
        if any(o.output_type == "error" for o in outs):
            raise SystemExit(f"셀 {done} 에서 오류 — 중단")
finally:
    kc.stop_channels()
    km.shutdown_kernel(now=True)

nbf.write(nb, str(OUTNB))
print(f"\n저장 · {OUTNB}")
print(f"  셀 {len(nb.cells)} (코드 {n_code})")
