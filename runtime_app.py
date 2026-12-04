"""Local Streamlit entry point for the WattOptima CatBoost predictor."""

import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from shlex import quote

import pandas as pd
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
METHOD_LABELS = {"catboost": "CatBoost", "ridge": "Ridge", "baseline": "Workload-median baseline"}
ACCURACY_MODE = "How accurate is it?"


def format_ms(seconds):
    return f"{seconds * 1000:.7g} ms"


def format_runtime(seconds):
    return format_ms(seconds) if seconds < 1 else f"{seconds:.7g} s"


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
    st.metric("Predicted runtime", format_runtime(seconds))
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
    st.subheader("Predict ZIP runtime for supported benchmark files")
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
            st.session_state.pop("last_prediction", None)
            try:
                deadline = deadline_at(day, clock, timezone_name)
                request = make_request(sample, level, **laptop)
            except ValueError as exc:
                st.error(str(exc))
            else:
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


def render_accuracy(model_path):
    st.subheader(ACCURACY_MODE)
    directory = model_path.expanduser().parent
    try:
        evaluation = load_comparisons(directory)
    except (OSError, ValueError, RuntimeError) as exc:
        reset_reveal()
        st.error(f"Held-out results unavailable. {exc}")
        command = TRAIN_COMMAND
        if directory.resolve() != PROJECT_DIR / DEFAULT_OUTPUT_DIR:
            command += f" --output-dir {quote(str(directory))}"
        st.code(command, language="bash")
        return

    labels = {device: f"Laptop {index}" for index, device in enumerate(evaluation.examples, 1)}
    count = len(labels)
    st.write(f"Evaluated **{count} laptops**, holding out all sessions from one laptop at a time.")
    st.caption(
        "MAE is the mean absolute error across a laptop’s workloads. The overall MAE gives each laptop equal weight."
    )
    scores = {labels[device]: values for device, values in evaluation.laptop_mae_seconds.items()}
    scores["Overall MAE"] = evaluation.macro_mae_seconds
    st.table(pd.DataFrame.from_dict({
        laptop: {label: f"{values[method]:.7g} s / {format_ms(values[method])}"
                 for method, label in METHOD_LABELS.items()}
        for laptop, values in scores.items()
    }, orient="index"))
    winners = ", ".join(METHOD_LABELS[method] for method in evaluation.lowest_error_methods)
    if len(evaluation.lowest_error_methods) == 1:
        st.write(f"**Lowest overall MAE** · {winners}")
    else:
        st.write(f"**Tied for lowest overall MAE** · {winners}")
    st.caption("The manual prediction view uses the CatBoost model trained on all eligible laptops.")

    st.subheader("Explore a held-out example")
    laptop = st.selectbox(
        "Held-out laptop", list(evaluation.examples), format_func=labels.__getitem__,
        key="held_out_laptop", on_change=reset_reveal,
    )
    rows = evaluation.examples[laptop]
    label_counts = Counter(row.label for row in rows)

    def workload_label(index):
        row = rows[index]
        if label_counts[row.label] == 1:
            return row.label
        return f"{row.label} · Session {row.session_id} · {row.power_source} / {row.power_mode}"

    selected = st.selectbox(
        "Benchmark workload", range(len(rows)), format_func=workload_label,
        key=f"held_out_workload:{laptop}", on_change=reset_reveal,
    )
    row = rows[selected]
    training_laptops = "the other laptop" if count == 2 else f"the other {count - 1} laptops"
    st.caption(f"Run {evaluation.run_id[:8]} · Predictions recorded using {training_laptops}.")
    if row.baseline_fallback:
        st.caption("Baseline fallback · This workload was missing from the training fold, so it used the overall training-fold median.")
    results = st.empty()
    selection = (evaluation.run_id, laptop, selected)
    if st.button("Reveal measured runtime", type="primary"):
        st.session_state.revealed_comparison = selection
    revealed = st.session_state.get("revealed_comparison") == selection
    comparison = pd.DataFrame(
        {"Recorded prediction": [format_runtime(row.prediction_seconds[method]) for method in METHOD_LABELS]},
        index=list(METHOD_LABELS.values()),
    )
    if revealed:
        comparison["Absolute error"] = [format_ms(row.absolute_error_seconds[method]) for method in METHOD_LABELS]
        st.metric("Measured median runtime", format_runtime(row.observed_seconds))
        noun = "repetition" if row.repetitions == 1 else "repetitions"
        st.caption(f"Median of {row.repetitions} successful {noun}.")
    results.table(comparison)


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html(PROJECT_DIR / ".streamlit" / "runtime_demo.css")
    with st.container(key="runtime_header", border=True):
        st.title(TITLE)
        st.write("Estimate ZIP compression time from WattOptima benchmarks and your laptop's specifications.")
    mode = st.radio(
        "Prediction mode", ("Manual prediction", ACCURACY_MODE),
        horizontal=True, key="prediction_mode", on_change=reset_reveal,
    )
    model_path = Path(os.environ.get(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH)
    if mode == ACCURACY_MODE:
        render_accuracy(model_path)
    else:
        render_manual(model_path)


if __name__ == "__main__":
    main()
