"""Local Streamlit entry point for the WattOptima CatBoost predictor."""

import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from wattoptima.held_out_demo import load_comparisons
from wattoptima.runtime import (
    CATBOOST_FILENAME, DEFAULT_OUTPUT_DIR, TRAIN_COMMAND, load_catboost_bundle, predict_runtime,
)
from wattoptima.runtime_demo import (
    DEFAULT_MARGIN_SECONDS, DEFAULT_TIMEZONE, FILE_TYPES, MODEL_PATH_ENV,
    deadline_at, latest_estimated_start, make_request, supported_samples,
)

TITLE = "WattOptima Runtime Predictor"
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / DEFAULT_OUTPUT_DIR / CATBOOST_FILENAME
ZIP_LEVELS = {
    1: ("Fast", "Level 1 favors speed and usually produces a larger ZIP."),
    6: ("Balanced", "Level 6 balances compression time and ZIP size."),
    9: ("Smaller ZIP", "Level 9 aims for a smaller ZIP and can take longer."),
}
CPU_ARCHITECTURES = ("arm64", "aarch64", "x86_64", "AMD64", "x86", "i686", "armv7l", "riscv64", "ppc64le")
POWER_SOURCE_LABELS = {"ac": "Plugged in (AC)", "battery": "Battery"}
POWER_MODE_LABELS = {
    "automatic": "Automatic", "low_power": "Low Power", "low_power_off": "Low Power off",
    "high_power": "High Power", "plan_balanced": "Balanced plan", "plan_power_saver": "Power Saver plan",
    "plan_high_performance": "High Performance plan",
    "low-power": "Low power (Linux)", "cool": "Cool", "quiet": "Quiet", "balanced": "Balanced (Linux)",
    "balanced-performance": "Balanced performance (Linux)", "performance": "Performance (Linux)",
}
LAPTOP_LABELS = {
    "cpu_model": "CPU model", "cpu_architecture": "CPU architecture", "logical_core_count": "Logical CPU cores",
    "ram_gib": "Installed RAM (GiB)", "os": "Operating system", "power_source": "Power source",
    "power_mode": "Power mode",
}


def category_input(field, categories, *, usual=(), labels=None, placeholder="Leave blank if unknown", disabled=False):
    choices = list(dict.fromkeys((*categories.get(field, []), *usual)))
    return st.selectbox(
        LAPTOP_LABELS[field], choices, index=None, placeholder=placeholder, key=field,
        format_func=lambda value: (labels or {}).get(value, value),
        accept_new_options=labels is None, disabled=disabled,
    )


def laptop_inputs(categories, disabled):
    st.subheader("Laptop details")
    st.caption("Enter a CPU model, architecture, core count, or RAM to get an estimate. Add other details if you know them.")
    cpu_model = st.text_input("CPU model", placeholder="e.g. Apple M2", key="cpu_model", disabled=disabled)
    architecture, operating_system = st.columns(2)
    with architecture:
        cpu_architecture = category_input(
            "cpu_architecture", categories, usual=CPU_ARCHITECTURES,
            placeholder="Choose or type an architecture", disabled=disabled,
        )
        st.caption("Press Enter to use an architecture you type.")
    with operating_system:
        laptop_os = category_input("os", categories, usual=("macOS", "Windows", "Linux"), disabled=disabled)
    cores, memory = st.columns(2)
    with cores:
        logical_core_count = st.number_input(
            "Logical CPU cores", min_value=1, value=None, step=1, key="logical_core_count", disabled=disabled,
        )
    with memory:
        ram_gib = st.number_input(
            "Installed RAM (GiB)", min_value=0.01, value=None, step=0.5, format="%.2f",
            key="ram_gib", disabled=disabled,
        )
    source, mode = st.columns(2)
    with source:
        power_source = category_input(
            "power_source", categories, usual=tuple(POWER_SOURCE_LABELS), labels=POWER_SOURCE_LABELS, disabled=disabled,
        )
    with mode:
        power_mode = category_input(
            "power_mode", categories, usual=tuple(POWER_MODE_LABELS), labels=POWER_MODE_LABELS, disabled=disabled,
        )
    return {
        "cpu_model": cpu_model, "cpu_architecture": cpu_architecture, "logical_core_count": logical_core_count,
        "ram_gib": ram_gib, "os": laptop_os, "power_source": power_source, "power_mode": power_mode,
    }


def deadline_inputs(disabled):
    with st.expander("Deadline estimate (optional)"):
        st.caption("Leave both date and time blank to skip the latest start estimate.")
        day, clock = st.columns(2)
        with day:
            deadline_date = st.date_input("Deadline date", value=None, key="deadline_date", disabled=disabled)
        with clock:
            deadline_time = st.time_input("Deadline time", value=None, step=60, key="deadline_time", disabled=disabled)
        timezone_name = st.text_input("Timezone", value=DEFAULT_TIMEZONE, key="deadline_timezone", disabled=disabled)
        margin = st.number_input(
            "Safety margin (seconds)", min_value=0, value=DEFAULT_MARGIN_SECONDS, step=1,
            key="margin", disabled=disabled,
        )
    return deadline_date, deadline_time, timezone_name, margin


def render_result(submitted):
    st.subheader("Runtime estimate")
    if submitted is None:
        st.write("Your estimate will appear here after you submit a sample and at least one hardware detail.")
        return
    prediction = submitted["prediction"]
    seconds = prediction["predicted_runtime_seconds"]
    st.metric("Last successful prediction", f"{seconds:.7g} s")
    st.write(f"{submitted['sample'].label} · ZIP level {prediction['workload']['compression_level']}")
    st.caption(
        f"CatBoostRegressor · {prediction['model_version']} · Run {prediction['training_run_id'][:8]}"
    )
    if submitted["deadline"] is not None:
        deadline = submitted["deadline"]
        margin = submitted["margin"]
        latest, passed = latest_estimated_start(deadline, seconds, margin, now=datetime.now(UTC))
        st.write("**Latest estimated start**")
        st.write(latest.isoformat(sep=" ", timespec="milliseconds"))
        st.caption(f"Deadline {deadline:%Y-%m-%d %H:%M} · {deadline.tzinfo.key} · {margin} s safety margin")
        if passed:
            st.warning("The latest estimated start time has already passed.")
    with st.expander("Submitted laptop details"):
        for field, value in submitted["laptop"].items():
            labels = {"power_source": POWER_SOURCE_LABELS, "power_mode": POWER_MODE_LABELS}.get(field, {})
            value = value.strip() if isinstance(value, str) else value
            displayed = "Unknown" if value in (None, "") else labels.get(value, value)
            st.text(f"{LAPTOP_LABELS[field]}: {displayed}")


def render_manual(model_path):
    bundle, samples, categories = None, {}, {}
    try:
        candidate = load_catboost_bundle(model_path.expanduser())
        samples = supported_samples(candidate)
        categories = candidate["training_categories"]
        bundle = candidate
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"CatBoost model unavailable. {exc}")
        st.write("Train with processed benchmarks from at least two eligible devices.")
        st.caption(f"Set {MODEL_PATH_ENV} before launching to select a locally trained CatBoost bundle elsewhere.")

    previous = st.session_state.get("last_prediction")
    if previous is not None and (
        bundle is None or previous["prediction"]["training_run_id"] != bundle["training_run_id"]
    ):
        st.session_state.pop("last_prediction")

    available = bundle is not None
    inputs, results = st.columns([1.55, 1], gap="large")
    with inputs.container(key="compression_form", border=True):
        st.subheader("Compression job")
        sample_ids = list(samples)
        demo_sample = "mixed-shake256-v1:20260413:100000000"
        default_index = sample_ids.index(demo_sample) if demo_sample in samples else 0 if samples else None
        input_id = st.selectbox(
            "Benchmark sample", sample_ids, index=default_index, key="sample",
            format_func=lambda item: samples[item].option_label, disabled=not available,
        )
        sample = samples.get(input_id)
        if sample:
            st.caption(f"{FILE_TYPES[sample.input_type]} · {sample.input_bytes:,} bytes")
        with st.form("runtime_prediction", border=False, enter_to_submit=False):
            levels = sample.levels if sample else ()
            level = st.radio(
                "ZIP compression level", levels, key=f"level:{input_id}", horizontal=True,
                format_func=lambda value: f"{value} · {ZIP_LEVELS[value][0]}", disabled=len(levels) <= 1,
            )
            if levels:
                st.caption(" ".join(ZIP_LEVELS[value][1] for value in levels))
            if len(levels) == 1:
                hint = f"This sample was benchmarked at level {levels[0]}."
                if any(len(other.levels) > 1 for other in samples.values()):
                    hint += " Choose a sample with multiple ZIP levels to compare settings."
                st.caption(hint)
            laptop = laptop_inputs(categories, disabled=not available)
            day, clock, timezone_name, margin = deadline_inputs(disabled=not available)
            submitted = st.form_submit_button(
                "Predict Runtime", type="primary", disabled=not sample, width="stretch",
            )
        if submitted and sample:
            try:
                deadline = deadline_at(day, clock, timezone_name)
                request = make_request(sample, level, **laptop)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state.pop("last_prediction", None)
                try:
                    prediction = predict_runtime(bundle, request)
                    if deadline is not None:
                        latest_estimated_start(
                            deadline, prediction["predicted_runtime_seconds"], margin, now=datetime.now(UTC),
                        )
                except (ValueError, RuntimeError) as exc:
                    st.error(f"Runtime prediction failed. {exc}")
                else:
                    st.session_state.last_prediction = {
                        "sample": sample, "prediction": prediction, "laptop": laptop,
                        "deadline": deadline, "margin": margin,
                    }
    with results.container(key="runtime_result", border=True):
        render_result(st.session_state.get("last_prediction"))
        if available:
            with st.expander("Model and benchmark coverage"):
                st.write(f"CatBoostRegressor · {bundle['model_version']}")
                total_configurations = sum(len(sample.levels) for sample in samples.values())
                st.caption(f"{len(samples)} benchmark samples · {total_configurations} supported configurations")
                training = bundle["training"]
                st.caption(f"Trained on {training['devices']} laptops and {training['examples']} benchmark examples.")
                if training["evidence_scope"] == "exploratory_two_devices":
                    st.caption("The two-laptop evaluation is exploratory.")


def reset_reveal():
    st.session_state.pop("revealed_comparison", None)


def render_held_out(model_path):
    st.subheader("Held-out laptop comparison")
    try:
        run_id, by_device = load_comparisons(model_path.expanduser().parent)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Held-out results unavailable. {exc}")
        st.code(TRAIN_COMMAND, language="bash")
        return

    labels = {device: f"Laptop {index} · {device[:8]}" for index, device in enumerate(by_device, 1)}
    laptop = st.selectbox(
        "Held-out laptop", list(by_device), format_func=labels.__getitem__,
        key="held_out_laptop", on_change=reset_reveal,
    )
    rows = by_device[laptop]
    label_counts = Counter(row.label for row in rows)

    def workload_label(index):
        row = rows[index]
        if label_counts[row.label] == 1:
            return row.label
        return f"{row.label} · Session {row.session_id[:8]} · {row.power_source} / {row.power_mode}"

    selected = st.selectbox(
        "Benchmark workload", range(len(rows)), format_func=workload_label,
        key=f"held_out_workload:{laptop}", on_change=reset_reveal,
    )
    row = rows[selected]
    st.caption(f"Recorded in run {run_id[:8]} with this laptop held out and {len(by_device) - 1} other laptops used for training.")
    catboost, baseline = st.columns(2)
    catboost.metric("Recorded CatBoost prediction", f"{row.catboost_seconds:.7g} s")
    baseline.metric("Recorded baseline prediction", f"{row.baseline_seconds:.7g} s")
    if row.baseline_fallback:
        st.caption("The baseline used the overall training-fold median for this workload.")

    selection = (run_id, laptop, selected)
    if st.button("Reveal actual runtime", type="primary"):
        st.session_state.revealed_comparison = selection
    if st.session_state.get("revealed_comparison") == selection:
        st.subheader("Observed runtime and absolute errors")
        st.caption(f"The observed target is the median of {row.repetitions} successful repetitions.")
        actual, catboost_error, baseline_error = st.columns(3)
        actual.metric("Observed median", f"{row.observed_seconds:.7g} s")
        catboost_error.metric("CatBoost absolute error", f"{abs(row.catboost_seconds - row.observed_seconds):.7g} s")
        baseline_error.metric("Baseline absolute error", f"{abs(row.baseline_seconds - row.observed_seconds):.7g} s")


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html(PROJECT_DIR / ".streamlit" / "runtime_demo.css")
    with st.container(key="runtime_header", border=True):
        st.title(TITLE)
        st.write("Estimate ZIP compression time from WattOptima benchmarks and your laptop's specifications.")
    mode = st.radio(
        "Prediction mode", ("Manual prediction", "Held-out laptop demo"),
        horizontal=True, key="prediction_mode", on_change=reset_reveal,
    )
    model_path = Path(os.environ.get(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH)
    if mode == "Held-out laptop demo":
        render_held_out(model_path)
    else:
        render_manual(model_path)


if __name__ == "__main__":
    main()
