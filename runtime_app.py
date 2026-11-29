"""Local Streamlit entry point for the WattOptima Ridge predictor."""

import os
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from wattoptima.runtime import DEFAULT_OUTPUT_DIR, RIDGE_FILENAME, predict_runtime
from wattoptima.runtime_demo import (
    DEFAULT_MARGIN_SECONDS, DEFAULT_TIMEZONE, FILE_TYPES, MODEL_PATH_ENV,
    deadline_at, latest_estimated_start, load_ridge_bundle, make_request, supported_samples, training_categories,
)

TITLE = "WattOptima Runtime Predictor"
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / DEFAULT_OUTPUT_DIR / RIDGE_FILENAME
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


def category_input(field, categories, *, usual=(), labels=None, disabled=False):
    choices = list(dict.fromkeys((*categories.get(field, []), *usual)))
    return st.selectbox(
        LAPTOP_LABELS[field], choices, index=None, placeholder="Unknown", key=field,
        format_func=lambda value: (labels or {}).get(value, value),
        accept_new_options=labels is None, disabled=disabled,
    )


def laptop_inputs(categories, disabled):
    st.subheader("Laptop details")
    st.caption("Leave any unknown laptop details blank. CPU names can be entered directly.")
    cpu_model = st.text_input("CPU model", placeholder="e.g. Apple M2", key="cpu_model", disabled=disabled)
    architecture, operating_system = st.columns(2)
    with architecture:
        cpu_architecture = category_input("cpu_architecture", categories, usual=("arm64", "x86_64"), disabled=disabled)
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
        st.write("Select a sample and submit your laptop details to estimate its compression time.")
        return
    prediction = submitted["prediction"]
    seconds = prediction["predicted_runtime_seconds"]
    st.metric("Last submitted prediction", f"{seconds:.7g} s")
    st.write(f"{submitted['sample'].label} · ZIP level {prediction['workload']['compression_level']}")
    st.caption(
        f"Ridge regression · {prediction['model_version']} · Run {prediction['training_run_id'][:8]}"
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


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    st.title(TITLE)
    st.write("Estimate ZIP compression time for a known benchmark on the laptop you describe.")
    bundle, samples, categories = None, {}, {}
    try:
        path = Path(os.environ.get(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH).expanduser()
        candidate = load_ridge_bundle(path)
        samples = supported_samples(candidate)
        categories = training_categories(candidate)
        bundle = candidate
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Ridge model unavailable. {exc}")
        st.write("Train with processed benchmarks from at least two eligible devices.")
        st.code(".venv/bin/python -m wattoptima train-runtime", language="bash")
        st.caption(f"Set {MODEL_PATH_ENV} before launching to select a locally trained Ridge bundle elsewhere.")
    else:
        training = bundle.get("training", {})
        if training:
            details = f"Fitted on {training['devices']} devices and {training['examples']} benchmark examples."
            if training["evidence_scope"] == "exploratory_two_devices":
                details += " The two-device evaluation is exploratory."
            st.caption(f"Ridge regression · {bundle['model_version']} · {details}")

    available = bundle is not None
    inputs, results = st.columns([1.55, 1], gap="large")
    with inputs.container(border=True):
        st.subheader("Compression job")
        sample_ids = list(samples)
        demo_sample = "mixed-shake256-v1:20260413:100000000"
        default_index = sample_ids.index(demo_sample) if demo_sample in samples else 0 if samples else None
        input_id = st.selectbox(
            "Benchmark sample", sample_ids, index=default_index, key="sample",
            format_func=lambda item: samples[item].label, disabled=not available,
        )
        sample = samples.get(input_id)
        if sample:
            st.caption(f"{FILE_TYPES[sample.input_type]} · {sample.input_bytes:,} bytes")
        with st.form("runtime_prediction", border=False, enter_to_submit=False):
            level = st.selectbox(
                "ZIP compression level", sample.levels if sample else (), key=f"level:{input_id}", disabled=not sample,
                help="Choose one of the levels recorded for this sample.",
            )
            laptop = laptop_inputs(categories, disabled=not available)
            day, clock, timezone_name, margin = deadline_inputs(disabled=not available)
            submitted = st.form_submit_button(
                "Predict Runtime", type="primary", disabled=not sample, width="stretch",
            )
        if submitted and sample:
            try:
                deadline = deadline_at(day, clock, timezone_name)
                prediction = predict_runtime(bundle, make_request(sample, level, **laptop))
                if deadline is not None:
                    latest_estimated_start(deadline, prediction["predicted_runtime_seconds"], margin, now=datetime.now(UTC))
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state.last_prediction = {
                    "sample": sample, "prediction": prediction, "laptop": laptop,
                    "deadline": deadline, "margin": margin,
                }
    with results.container(border=True):
        render_result(st.session_state.get("last_prediction"))


if __name__ == "__main__":
    main()
