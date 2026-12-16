"""Offline evidence replay. All output is written to a new directory."""

from contextlib import nullcontext
import csv
import platform
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import scipy

from physics_agent import __version__
from physics_agent.state.records import files_record, now, write_json
from physics_agent.validation import nn40_archive as archive
from physics_agent.validation.nn40_release import audit_release


def _csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _lineage(candidates, members, scores):
    """Join by the explicit native roster, never by proximity of fit statistics."""
    rows = []
    for c in candidates.values():
        member = c["final_member"]
        selected = member != "NOT_SELECTED"
        row = {key: c[key] for key in ("candidate", "attempt", "trvlseed", "nnseed", "mcseed",
                                       "stop_epoch_count", "chi2_t0_candidate", "export_sha256",
                                       "pool_pass", "veto_flags", "final_member")}
        row["prediction_column0"] = int(member) - 1 if selected else None
        row["published_sha256"] = members[int(member)]["sha256_local"] if selected else None
        for kind, total in scores["totals"].items():
            row["evolved_q_" + kind] = total["q_by_member"][int(member) - 1] if selected else None
        rows.append(row)
    return sorted(rows, key=lambda r: int(r["candidate"]))


def _tables(out, scores, release, lineage, members, receipts):
    write_json(out / "statistics.json", scores)
    write_json(out / "release.json", release)
    write_json(out / "columns.json", {
        "source": "derived_at_replay", "ensemble": scores["totals"]["exp"]["ensemble"],
        "member0_convolution": "absent", "prediction_column0_to_published_member": list(range(1, len(members))),
        "member_to_candidate": [None] + release["selection"]["selected"], "experiments": receipts,
    })
    _csv(out / "candidates.csv", lineage)
    _csv(out / "members.csv", members)
    estimates, experiments = [], []
    for kind, total in scores["totals"].items():
        for key, row in dict(total["groups"], TOTAL=total).items():
            estimates.append({"covariance": total["covariance"], "central_kind": total["central_kind"],
                              "scope": "full" if key == "TOTAL" else "principal_submatrix",
                              "process": key, **{k: row[k] for k in ("n", "chi2", "per_point")}})
        for b in scores["experiments"][kind]:
            experiments.append({k: b[k] for k in ("identity", "covariance", "n", "chi2",
                                                   "zero_cross_process_chi2", "delta_chi2")})
    _csv(out / "estimates.csv", estimates)
    _csv(out / "experiments.csv", experiments)


def _report(scores, release, lineage):
    exp = scores["totals"]["exp"]
    pool = release["selection"]
    grids, cost, curves = release["grids"], release["costs"], release["curves"]
    header = ["# nn40-local50 · 全球拟合档案复核", "",
              f"NNPDF 4.0.3，Theory 200，NNLO，{scores['points']['datasets']} 个数据集，"
              f"{exp['n']:,} 个实验点。档案与发布记录核对通过。", "",
              "## 同一预测，不同统计定义", "",
              "固定未扰动实验值，以原生的误差成员预测均值为中心。每列 q 均为 χ² 除以实验点数。", "",
              "| 协方差 | 全局 q | 分过程加权 q | 跨过程置零 q | 逐成员 q 均值 | 总 Δχ² |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for kind, row in scores["totals"].items():
        header.append(f"| C_{kind} | {row['per_point']:.9f} | {row['process_weighted']:.9f} | "
                      f"{row['zero_cross_process']:.9f} | {row['mean_member_q']:.9f} | "
                      f"{row['delta_chi2']:+.6f} |")
    blocks = scores["experiments"]["exp"]
    largest = max(blocks, key=lambda b: abs(b["delta_chi2"]))
    low, high = exp["leave_one_out_range"]
    before, after = pool["history"][-2:]
    negative = min(blocks, key=lambda b: b["delta_chi2"])
    veto = [str(r["candidate"]) for r in lineage if r["pool_pass"] == "False"]
    lines = [
        "", f"固定 t₀ 参考为 {archive.T0}。实验协方差用于对照论文。分别取过程主子矩阵时，"
        f"跨过程相关性被舍弃，实验 q 改变了 {exp['delta_chi2']/exp['n']:.9f}。"
        f"绝对修正最大的是 {largest['identity']} 块，贡献 {largest['delta_chi2']:+.4f}。"
        f"{negative['identity']} 的修正为 {negative['delta_chi2']:+.4f}。"
        "各块的修正可正可负，详见 [实验表](experiments.csv) 和 [过程表](estimates.csv)。", "",
        f"将十二行先保留四位小数再加权得到 {exp['weighted_from_display_4dp']:.9f}。"
        "舍入只影响末几位，不能解释它与完整全局结果之间的差距。", "",
        f"将 50 列以双精度重新取均值再计算，实验 q 为 {exp['q_at_float64_mean']:.9f}。"
        f"固定筛选结果，每次去掉一个成员，q 范围为 {low:.6f} 至 {high:.6f}。"
        "该范围只表示单成员敏感性。逐成员先计算 χ² 再平均还包含成员间预测的离散度。", "",
        "## 成员与交付", "",
        f"{len(lineage)} 个训练候选，提前停止 {pool['early_stops']} 个。"
        f"联合筛除候选 {', '.join(veto)}，发布 {len(pool['selected'])} 个误差成员和额外的中心成员。"
        f"池从 {before['size']} 扩到 {after['size']} 时，通过数从 {before['passing']} 增至 {after['passing']}。"
        f"成员 26 来自候选 {pool['selected'][25]}。详见 [训练与筛选](candidates.csv) 和 [网格映射](members.csv)。", "",
        f"复核历史池大小 33–51 的全部掩码、{grids['finite_values']:,} 个有限网格值和 "
        f"{curves['rows']:,} 行曲线。68% 等尾区间只用成员 1–50，Q 为 3.2 与 100 GeV。"
        "已核对原生中心头修订前后的网格数值体。", "",
        "对同一成员的两尺度胶子分布配对相减，恢复图中除以 10 的 xg。"
        + "，".join(f"x={r['x']:.4g} 时 {r['increasing']}/50 个成员上升" for r in curves["paired_xg"])
        + "。这是入选成员内的比较，无法由此确定哪组实验主导约束。", "",
        f"计量下界 {cost['cpu_hours_lower_bound']:.4f} CPU·h，完成训练 "
        f"{cost['trained_cpu_hours']:.4f} CPU·h，已包含筛除候选的 "
        f"{cost['vetoed_training_cpu_hours']:.4f} CPU·h。早期记录不全。"
        "试跑 v6 原生退出 0，监控失败，后续采纳为候选 1。", "",
        "## 证据边界", "",
        "本次读取存档数组，未重新训练、演化、执行 FK 卷积或调用 LHAPDF。"
        "成员 0 的可观测量卷积未保存。网格、原生名单及索引探针可核查，"
        "[列摘要](columns.json) 在重放时生成，不能独立证明原始卷积逐列身份。"
        "显示精度相同不能证明与官方大集合统计等价。", "",
        "重新执行历史流程还需外部理论资源、t₀ 的完整成员和原生环境。"
        "详见 [数值记录](statistics.json)、[交付记录](release.json) 和 [清单](manifest.json)。", "",
    ]
    return "\n".join(header + lines)


def run_replay(main_zip, supplement_zip, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "manifest.json"
    # Preserve existing scientific environments without threadpoolctl.
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        threadpool_limits = None
    package = Path(__file__).resolve().parents[1]
    sources = files_record(package.rglob("*.py"), package)
    manifest = {"schema_version": 1, "case": archive.CASE, "started_at": now(),
                "status": "running", "scope": "archived_evidence_only",
                "package_version": __version__, "sources": sources,
                "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "blas_thread_limit": 1 if threadpool_limits else None},
                "checks": [], "stage": "archive"}
    write_json(path, manifest)
    try:
        with archive.open_case(main_zip, supplement_zip) as (base, extra, inputs):
            manifest["inputs"] = inputs
            manifest["evidence"] = {
                "column_receipt": "derived_at_replay", "member0_convolution": "absent",
                "native_lhapdf_readback": "archived_only", "fk_recomputed": False,
                "training_executed": False, "evolution_executed": False,
                "external_inputs_for_refit": ["full t0 set", "theory 200 resources", "native environment"],
            }
            manifest["checks"].append("archive")
            manifest["stage"] = "release"
            write_json(path, manifest)
            release, candidates, members = audit_release(base)
            manifest["checks"].append("release")
            manifest["stage"] = "statistics"
            write_json(path, manifest)
            with (threadpool_limits(limits=1, user_api="blas") if threadpool_limits else nullcontext()):
                scores, receipts = archive.replay_scores(base, extra, release["selection"]["selected"])
            manifest["checks"].append("statistics")
        manifest["stage"] = "report"
        lineage = _lineage(candidates, members, scores)
        _tables(out, scores, release, lineage, members, receipts)
        report = _report(scores, release, lineage)
        (out / "report.md").write_text(report, encoding="utf-8")
        manifest["checks"].append("report")
        manifest.update(status="passed", returncode=0,
                        global_per_point={k: v["per_point"] for k, v in scores["totals"].items()},
                        accepted=len(release["selection"]["selected"]))
    except (ValueError, KeyError, OSError, BadZipFile, np.linalg.LinAlgError) as exc:
        manifest.update(status="failed", returncode=2, error=str(exc), error_type=type(exc).__name__)
    manifest["finished_at"] = now()
    manifest["artifacts"] = files_record([p for p in out.iterdir() if p != path], out)
    write_json(path, manifest)
    return manifest
