"use client";

/** 고객 실험 결과 · 판정 한 건에 붙는다.
 *
 * 왜 필요한가
 *   학습 라벨(Tox21)은 공개 데이터고 ECHA 결론은 19건뿐이다. 고객이
 *   자기 물질을 **직접 재서** 가져온 값은 그 둘과 축이 또 다르면서
 *   수가 늘어난다. 모델을 재는 세 번째 기준이 되고, 나중에 재학습
 *   자료가 된다.
 *
 * 누가 올리나
 *   고객과 컨설턴트다. 분석가는 올리지 않는다 — 이 값은 **밖에서
 *   들어오는 자료**이고 모델을 재는 기준이라, 모델을 고치는 사람이
 *   직접 채워 넣을 자리가 아니다.
 *
 * 한 물질에 여러 줄
 *   경로를 나눠 재거나 시험법이 다르면 각각 한 줄이다. 결론을 접을
 *   때는 **하나라도 Active 면 Active** 로 본다 — Overall 라벨이 OR
 *   규칙인 것과 같은 이유다.
 */
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { Measurement } from "@/lib/types";
import { Note, Section } from "@/components/ui";

const ENDPOINTS = [
  "", "NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma",
  "NR-ER-LBD", "NR-AR-LBD",
];

export function MeasurementPanel(
  { analysisId, canAdd, modelLabel }:
  { analysisId: number; canAdd: boolean; modelLabel: string | null },
) {
  const [items, setItems] = useState<Measurement[] | null>(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [f, setF] = useState({
    result: "Active", endpoint: "", method: "", source: "", note: "",
  });

  const load = () => {
    api.measurements(analysisId)
      .then((r) => setItems(r.items))
      .catch(() => setItems([]));
  };
  useEffect(load, [analysisId]);

  async function save() {
    setBusy(true);
    setErr(null);
    try {
      await api.addMeasurement(analysisId, {
        result: f.result,
        endpoint: f.endpoint || null, method: f.method || null,
        source: f.source || null, note: f.note || null,
      });
      setOpen(false);
      setF({ result: "Active", endpoint: "", method: "", source: "", note: "" });
      load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "등록할 수 없습니다.");
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: number) {
    try {
      await api.removeMeasurement(id);
      load();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "지울 수 없습니다.");
    }
  }

  const list = items ?? [];
  // 모델과 **엇갈렸는지**가 이 칸의 쓸모다. 한 줄이라도 Active 면 Active.
  const actual = list.length
    ? (list.some((x) => x.result === "Active") ? "Active" : "Inactive")
    : null;
  const disagree = actual != null && modelLabel != null && actual !== modelLabel;

  return (
    <>
      <Section label="실험 결과" hint="직접 재서 확인한 값이 있으면 남겨 둡니다" />

      {err ? <div className="err">{err}</div> : null}

      {list.length ? (
        <>
          {disagree ? (
            <div className="warn">
              <b>모델과 결론이 다릅니다.</b> 모델은 {modelLabel}, 실험은{" "}
              {actual} 입니다. 이 물질은 모델을 다시 볼 자리입니다.
            </div>
          ) : null}
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "13%" }}>결과</th>
                <th style={{ width: "15%" }}>경로</th>
                <th style={{ width: "22%" }}>시험법</th>
                <th>출처 · 비고</th>
                <th style={{ width: "18%" }}>등록</th>
                <th style={{ width: "8%" }} />
              </tr>
            </thead>
            <tbody>
              {list.map((x) => (
                <tr key={x.id}>
                  <td>
                    <span className={"bdg " + (x.result === "Active" ? "b-high" : "b-low")}>
                      {x.result}
                    </span>
                  </td>
                  <td className="mono">{x.endpoint ?? "EDC 전반"}</td>
                  <td>{x.method ?? <span className="t-dim">—</span>}</td>
                  <td>
                    {x.source ?? <span className="t-dim">—</span>}
                    {x.note ? (
                      <div className="mono" style={{ marginTop: 4 }}>{x.note}</div>
                    ) : null}
                  </td>
                  <td>
                    {/* 이름이 아니라 **층위**를 앞에 둔다 — 고객이 직접 잰
                        값인지 켐토피아가 대신 올린 값인지가 갈리는 지점이다. */}
                    <span className={"bdg " + (x.submitterTier === "customer" ? "b-med" : "b-na")}>
                      {x.submitterTier === "customer" ? "고객" : "컨설턴트"}
                    </span>
                    <div className="mono" style={{ marginTop: 4 }}>
                      {x.submitterName} · {x.createdAt.slice(0, 10)}
                    </div>
                  </td>
                  <td>
                    <button className="btn btn-sm" onClick={() => void remove(x.id)}>
                      삭제
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : (
        <Note>아직 올라온 실험 결과가 없습니다.</Note>
      )}

      {canAdd ? (
        <div className="row">
          <button className="btn btn-p" onClick={() => setOpen(true)}>
            실험 결과 등록
          </button>
        </div>
      ) : null}

      {open ? (
        <div className="modal-bd" onMouseDown={(e) => {
          if (e.target === e.currentTarget) setOpen(false);
        }}>
          <div className="modal modal-lg" role="dialog" aria-label="실험 결과 등록">
            <h3 className="modal__t">실험 결과 등록</h3>
            <p className="modal__p">
              직접 시험해 얻은 결과를 남깁니다. 모델 판정은 바뀌지 않으며,
              모델을 검증하는 자료로 쓰입니다.
            </p>

            <div className="row">
              <div className="col">
                <label className="fl">결과</label>
                <div className="row">
                  {["Active", "Inactive"].map((v) => (
                    <button key={v}
                            className={"btn col" + (f.result === v ? " btn-p" : "")}
                            onClick={() => setF((p) => ({ ...p, result: v }))}>
                      {v}
                    </button>
                  ))}
                </div>
              </div>
              <div className="col">
                <label className="fl">경로 · 선택</label>
                <select className="fi" value={f.endpoint}
                        onChange={(e) => setF((p) => ({ ...p, endpoint: e.target.value }))}>
                  {ENDPOINTS.map((v) => (
                    <option key={v} value={v}>{v || "EDC 전반"}</option>
                  ))}
                </select>
              </div>
            </div>

            <div style={{ marginTop: 12 }}>
              <label className="fl">시험법 · 선택</label>
              <input className="fi" value={f.method}
                     placeholder="예 · OECD TG 455"
                     onChange={(e) => setF((p) => ({ ...p, method: e.target.value }))} />
            </div>
            <div style={{ marginTop: 12 }}>
              <label className="fl">출처 · 선택</label>
              <input className="fi" value={f.source}
                     placeholder="시험 보고서 번호 · 문헌"
                     onChange={(e) => setF((p) => ({ ...p, source: e.target.value }))} />
            </div>
            <div style={{ marginTop: 12 }}>
              <label className="fl">비고 · 선택</label>
              <textarea className="fi" rows={3} value={f.note}
                        onChange={(e) => setF((p) => ({ ...p, note: e.target.value }))} />
            </div>

            <div className="modal-btns">
              <button className="btn" onClick={() => setOpen(false)}>취소</button>
              <button className="btn btn-p" disabled={busy} onClick={() => void save()}>
                {busy ? "등록 중" : "등록"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
