"""Streamlit entry point for the WattOptima ZIP runtime estimator."""

import os
from html import escape
from pathlib import Path

import streamlit as st

from wattoptima.runtime import (
    CATBOOST_FILENAME, DEFAULT_OUTPUT_DIR, load_catboost_bundle, predict_runtime,
)
from wattoptima.runtime_demo import FILE_TYPES, MODEL_PATH_ENV, make_request, supported_samples

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / DEFAULT_OUTPUT_DIR / CATBOOST_FILENAME
REPOSITORY = "https://github.com/arrathikan/WattOptima"
DATASET = f"{REPOSITORY}/blob/main/datasets/wattoptima_runtime_v1.csv"
ZIP_LEVELS = {1: "1 · Fast", 6: "6 · Balanced", 9: "9 · Maximum compression"}
CPU_ARCHITECTURES = ("arm64", "aarch64", "x86_64", "AMD64", "x86", "i686", "armv7l", "riscv64", "ppc64le")
DEMO_SAMPLE = "mixed-shake256-v1:20260413:100000000"


def render_header():
    st.html(f"""
        <header class="wattoptima-header">
            <a class="wattoptima-brand" href="#estimator">
                <span class="wattoptima-mark" aria-hidden="true"></span>WattOptima
            </a>
            <nav aria-label="WattOptima">
                <a href="#estimator">Estimator</a>
                <a href="#about">About</a>
                <a href="{REPOSITORY}">GitHub</a>
            </nav>
        </header>
    """)


def laptop_inputs(architectures, disabled):
    st.subheader("Your laptop")
    st.caption("Enter at least one hardware detail.")
    model, architecture = st.columns(2)
    with model:
        cpu_model = st.text_input("CPU model", placeholder="e.g. Apple M2", key="cpu_model", disabled=disabled)
    with architecture:
        choices = list(dict.fromkeys((*architectures, *CPU_ARCHITECTURES)))
        cpu_architecture = st.selectbox(
            "CPU architecture", choices, index=None, placeholder="Choose or type an architecture",
            key="cpu_architecture", accept_new_options=True, disabled=disabled,
        )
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
    return {
        "cpu_model": cpu_model, "cpu_architecture": cpu_architecture,
        "logical_core_count": logical_core_count, "ram_gib": ram_gib,
    }


def render_result(submitted, available):
    st.subheader("Estimated ZIP time")
    milliseconds = ""
    details = ""
    if submitted is None:
        message = "Your estimate will appear here." if available else "The prediction model is unavailable."
        duration = f'<p class="wattoptima-estimate-empty">{message}</p>'
    else:
        prediction = submitted["prediction"]
        seconds = prediction["predicted_runtime_seconds"]
        sample = submitted["sample"]
        level = prediction["workload"]["compression_level"]
        duration = (f'<p class="wattoptima-duration"><strong>{seconds:.4g}</strong> '
                    '<span>seconds</span></p>')
        if seconds < 1:
            milliseconds = f'<p class="wattoptima-ms">{seconds * 1000:.4g} milliseconds</p>'
        details = f"""
            <dl class="wattoptima-result-details">
                <div><dt>Sample</dt><dd>{escape(sample.label)}</dd></div>
                <div><dt>Size</dt><dd>{escape(sample.size_label)}</dd></div>
                <div><dt>ZIP level</dt><dd>{ZIP_LEVELS[level]}</dd></div>
            </dl>
        """
    st.html(f'<div role="status" aria-atomic="true">{duration}{milliseconds}{details}</div>')


def render_inputs(bundle, samples, architectures):
    st.subheader("ZIP job")
    sample_ids = list(samples)
    default_index = sample_ids.index(DEMO_SAMPLE) if DEMO_SAMPLE in samples else 0 if samples else None
    input_id = st.selectbox(
        "Choose a sample", sample_ids, index=default_index, key="sample",
        format_func=lambda item: samples[item].label, disabled=bundle is None,
    )
    sample = samples.get(input_id)
    level = sample.levels[0] if sample else None
    if sample:
        description = f"{FILE_TYPES[sample.input_type]} · {sample.size_label}"
        if len(sample.levels) == 1:
            description += f" · ZIP level {ZIP_LEVELS[level]}"
        st.caption(description)
        if len(sample.levels) > 1:
            level = st.radio(
                "Compression level", sample.levels, key=f"level:{input_id}",
                format_func=ZIP_LEVELS.__getitem__, horizontal=True,
                index=sample.levels.index(6) if 6 in sample.levels else 0,
            )

    with st.container(key="laptop_hardware"):
        laptop = laptop_inputs(architectures, disabled=bundle is None)
    previous = st.session_state.get("last_prediction")
    if previous and (
        bundle is None or previous["prediction"]["training_run_id"] != bundle["training_run_id"]
        or previous["sample"] != sample or previous["prediction"]["workload"]["compression_level"] != level
        or previous["laptop"] != laptop
    ):
        st.session_state.pop("last_prediction")

    feedback = st.empty()
    if st.button("Estimate ZIP time", type="primary", disabled=not sample, width="stretch") and sample:
        st.session_state.pop("last_prediction", None)
        try:
            request = make_request(sample, level, **laptop, os=None, power_source=None, power_mode=None)
            prediction = predict_runtime(bundle, request)
        except (ValueError, RuntimeError) as exc:
            feedback.error(str(exc))
        else:
            st.session_state.last_prediction = {"sample": sample, "prediction": prediction, "laptop": laptop}


def render_estimator(model_path):
    bundle, samples, architectures = None, {}, []
    try:
        candidate = load_catboost_bundle(model_path.expanduser())
        samples = supported_samples(candidate)
        architectures = candidate["training_categories"].get("cpu_architecture", [])
        bundle = candidate
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"CatBoost model unavailable. {exc}")

    with st.container(key="runtime_workspace"):
        inputs, results = st.columns([3, 2], gap="medium")
        with inputs.container(key="compression_form"):
            render_inputs(bundle, samples, architectures)
        with results.container(key="runtime_result"):
            render_result(st.session_state.get("last_prediction"), available=bundle is not None)


def render_about():
    with st.container(key="runtime_about"):
        st.header("About WattOptima", anchor="about")
        st.write(
            "WattOptima estimates how long it takes to compress a benchmark file on your laptop. "
            "Its CatBoost model learned from measured ZIP runtimes across different laptops, samples, and compression levels."
        )
        st.markdown(f"[Benchmark dataset]({DATASET}) · [Project on GitHub]({REPOSITORY})")


def main():
    st.set_page_config(page_title="WattOptima", layout="wide")
    st.html(PROJECT_DIR / ".streamlit" / "runtime_demo.css")
    render_header()
    with st.container(key="runtime_intro"):
        st.title("How long will this file take to ZIP?", anchor="estimator")
        st.write("Pick a benchmark file and tell us a little about your laptop for a runtime estimate.")
    model_path = Path(os.environ.get(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH)
    render_estimator(model_path)
    render_about()


if __name__ == "__main__":
    main()
