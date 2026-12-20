"""Streamlit live and post-hoc visualization dashboard for ThermoSense."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from thermosense.chipsim import Floorplan
from thermosense.eval import simulate_episode
from thermosense.predictor import PersistenceForecaster, make_online_forecaster
from thermosense.scheduler import CoolestCoreScheduler, MPCScheduler, RoundRobinScheduler
from thermosense.workloads import WorkloadKind, generate_workload


def _list_run_dirs(runs_root: Path) -> list[Path]:
    if not runs_root.exists():
        return []
    return sorted([p for p in runs_root.iterdir() if p.is_dir()], reverse=True)


def main() -> None:
    st.set_page_config(page_title="ThermoSense Dashboard", layout="wide")
    st.title("ThermoSense: Predictive Semiconductor Thermal Management")

    tab_sim, tab_runs = st.tabs(["Interactive Replay & Heatmap", "Saved Benchmark Runs"])

    with tab_sim:
        col_ctrl, col_viz = st.columns([1, 2])
        with col_ctrl:
            policy_name = st.selectbox("Scheduler Policy", ["mpc", "coolest_core", "round_robin"])
            workload_name = st.selectbox(
                "Workload Profile",
                [
                    WorkloadKind.CPU_BOUND.value,
                    WorkloadKind.BURSTY.value,
                    WorkloadKind.PHASE_CHANGING.value,
                    WorkloadKind.ADVERSARIAL_HOTSPOT.value,
                ],
            )
            seed = st.number_input("Seed", min_value=0, max_value=999, value=100)
            duration_s = st.slider("Duration (s)", min_value=15, max_value=90, value=30)

        fp = Floorplan.create_default(rows=4, cols=4, heterogeneous=True)
        trace = generate_workload(
            WorkloadKind(workload_name), duration_s=float(duration_s), seed=int(seed)
        )
        forecaster = make_online_forecaster(PersistenceForecaster(), fp)

        if policy_name == "mpc":
            sched = MPCScheduler()
            ep = simulate_episode(fp, trace, sched, forecaster=forecaster)
        elif policy_name == "coolest_core":
            sched = CoolestCoreScheduler()
            ep = simulate_episode(fp, trace, sched)
        else:
            sched = RoundRobinScheduler()
            ep = simulate_episode(fp, trace, sched)

        with col_viz:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Peak Temp (°C)", f"{ep.metrics.peak_temp_c:.2f}")
            m2.metric("Max Gradient (°C)", f"{ep.metrics.max_spatial_grad_c:.2f}")
            m3.metric("Cycling Damage", f"{ep.metrics.cycling_damage:.5f}")
            m4.metric("Throughput (tasks/s)", f"{ep.metrics.throughput_tasks_per_s:.2f}")

            step_idx = st.slider(
                "Simulation Step (Heatmap Playback)",
                min_value=0,
                max_value=len(ep.times_s) - 1,
                value=len(ep.times_s) // 2,
            )

            c_heat, c_trace = st.columns(2)
            with c_heat:
                fig, ax = plt.subplots(figsize=(4, 3.5))
                grid = ep.temp_history[step_idx].reshape(fp.rows, fp.cols)
                im = ax.imshow(
                    grid, cmap="inferno", vmin=35.0, vmax=max(55.0, ep.metrics.peak_temp_c)
                )
                plt.colorbar(im, ax=ax, label="Temp (°C)")
                ax.set_title(f"Die Tile Heatmap @ t={ep.times_s[step_idx]:.1f}s")
                st.pyplot(fig)
                plt.close(fig)

            with c_trace:
                fig2, ax2 = plt.subplots(figsize=(5, 3.5))
                ax2.plot(
                    ep.times_s,
                    np.max(ep.temp_history, axis=1),
                    label="Peak Temp (°C)",
                    color="crimson",
                )
                ax2.plot(
                    ep.times_s,
                    np.mean(ep.temp_history, axis=1),
                    label="Mean Temp (°C)",
                    color="steelblue",
                )
                ax2.set_xlabel("Time (s)")
                ax2.set_ylabel("Temperature (°C)")
                ax2.legend()
                ax2.grid(alpha=0.3)
                st.pyplot(fig2)
                plt.close(fig2)

        st.subheader("What the Scheduler Did (Event Log)")
        st.text(
            "\n".join(ep.events[:30]) if ep.events else "No migrations or watchdog events recorded."
        )

    with tab_runs:
        run_dirs = _list_run_dirs(Path("runs"))
        if not run_dirs:
            st.info("No saved runs found in `runs/`. Run `python tasks.py reproduce` first.")
        else:
            chosen = st.selectbox("Select Run", [r.name for r in run_dirs])
            rdir = Path("runs") / chosen
            summary_csv = rdir / "summary.csv"
            if summary_csv.exists():
                st.subheader("Policy Comparison Table")
                st.dataframe(pd.read_csv(summary_csv))
            plot_file = rdir / "plots" / "policy_comparison.png"
            if plot_file.exists():
                st.image(str(plot_file))


if __name__ == "__main__":
    main()
