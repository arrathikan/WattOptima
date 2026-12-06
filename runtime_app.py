"""Streamlit entry point for the WattOptima ZIP runtime estimator."""

import os
from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

from wattoptima.runtime import (
    CATBOOST_FILENAME, DEFAULT_OUTPUT_DIR, load_catboost_bundle, predict_runtime,
)
from wattoptima.runtime_demo import FILE_TYPES, MODEL_PATH_ENV, make_request, supported_samples

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / DEFAULT_OUTPUT_DIR / CATBOOST_FILENAME
ZIP_LEVELS = {1: "1 · Fast", 6: "6 · Balanced", 9: "9 · Maximum compression"}
CPU_ARCHITECTURES = ("arm64", "aarch64", "x86_64", "AMD64", "x86", "i686", "armv7l", "riscv64", "ppc64le")
DEMO_SAMPLE = "mixed-shake256-v1:20260413:100000000"


def render_header(active_path):
    base = st.get_option("server.baseUrlPath").strip("/")
    home = escape(f"/{base}/" if base else "/", quote=True)
    estimator_current = ' aria-current="page"' if not active_path else ""
    about_current = ' aria-current="page"' if active_path == "about" else ""
    st.html(f"""
        <header class="wattoptima-header">
            <a class="wattoptima-brand" href="{home}">
                <span class="wattoptima-mark" aria-hidden="true"></span>WattOptima
            </a>
            <nav aria-label="Main">
                <a href="{home}"{estimator_current}>Estimator</a>
                <a href="{home}about"{about_current}>About</a>
            </nav>
        </header>
    """)


def render_intro():
    image = b64encode((PROJECT_DIR / "assets" / "zip-laptop.jpg").read_bytes()).decode("ascii")
    st.html(f"""
        <section class="wattoptima-intro" aria-labelledby="estimator-title">
            <div>
                <h1 id="estimator-title">Estimate ZIP compression time</h1>
                <p>Choose a sample and enter your laptop details to estimate how long compression will take.</p>
            </div>
            <img src="data:image/jpeg;base64,{image}" width="720" height="480"
                 alt="Open laptop displaying a ZIP archive icon on a teal screen">
        </section>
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
            revision = st.session_state.get("prediction_revision", 0) + 1
            st.session_state.prediction_revision = revision
            return revision
    return None


def render_estimator():
    render_intro()
    model_path = Path(os.environ.get(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH)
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
            revision = render_inputs(bundle, samples, architectures)
        result_key = f"runtime_result_fresh_{revision}" if revision is not None else "runtime_result"
        with results.container(key=result_key):
            render_result(st.session_state.get("last_prediction"), available=bundle is not None)


def render_about():
    image = b64encode((PROJECT_DIR / "assets" / "zip-benchmark-setup.jpg").read_bytes()).decode("ascii")
    with st.container(key="runtime_about"):
        st.title("About WattOptima")
        st.html(f"""
            <div class="wattoptima-about-grid">
                <figure class="wattoptima-about-image">
                    <img src="data:image/jpeg;base64,{image}" width="736" height="920"
                         alt="Two laptops on a workbench showing a ZIP progress bar and a timing chart">
                    <figcaption>Illustration of a ZIP benchmarking setup</figcaption>
                </figure>
                <div class="wattoptima-about-copy">
                    <section>
                        <h2>What it predicts</h2>
                        <p>WattOptima estimates the time it takes to ZIP a benchmark file. V1 supports
                           generated test files and bundled text, CSV, and JPEG samples. The CatBoost
                           model uses the sample, ZIP level, and any hardware details you enter.</p>
                    </section>
                    <section>
                        <h2>How the data was collected</h2>
                        <p>The published dataset contains 865 measured runs across 25 sessions on several
                           laptops. Most sessions ran each workload three times. The median of each
                           job’s repeated runs became its measured runtime.</p>
                    </section>
                    <section>
                        <h2>How the model was tested</h2>
                        <p>Each test round reserved one entire laptop for evaluation. The model
                           learned from the other laptops, then predicted the same jobs on the
                           reserved laptop. Comparing those estimates with measured times shows
                           how the model performs on hardware it has not seen before.</p>
                    </section>
                </div>
            </div>
        """)


def main():
    st.set_page_config(
        page_title="WattOptima", layout="wide",
        menu_items={"Get help": None, "Report a bug": None, "About": None},
    )
    page = st.navigation([
        st.Page(render_estimator, title="Estimator", default=True),
        st.Page(render_about, title="About", url_path="about"),
    ], position="hidden")
    st.html(PROJECT_DIR / ".streamlit" / "runtime_demo.css")
    render_header(page.url_path)
    page.run()


if __name__ == "__main__":
    main()
