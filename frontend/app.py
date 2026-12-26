import json, os, time
import httpx, pandas as pd, plotly.express as px, streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="LLM Optimization Lab", layout="wide")

def api(method, path, **kw):
    r = httpx.request(method, API + path, timeout=90, **kw)
    r.raise_for_status()
    return r

page = st.sidebar.radio("Page", ["Overview", "Run experiment", "Compare & analytics", "History", "Hardware", "Documentation"])
st.title(page)
try:
    tech = api("GET", "/techniques").json()
    df = pd.DataFrame(api("GET", "/results").json())
except httpx.HTTPError:
    st.error("Backend not reachable. Start it: uvicorn app.main:app --app-dir backend")
    st.stop()
ok = df[df.status == "completed"] if len(df) else df

if page == "Overview":
    if ok.empty:
        st.info("No results yet. Run an experiment or import a Colab result on the History page.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Experiments", df.id.nunique()); b.metric("Models", df.model.nunique())
        c.metric("Mean latency (s)", f"{ok.total_s.mean():.2f}"); d.metric("Mean tokens/s", f"{ok.tokens_per_s.mean():.1f}")
        st.caption("Means mix models and hardware; use Compare for like-for-like figures.")
        st.dataframe(df.head(10), hide_index=True)
elif page == "Run experiment":
    key = st.selectbox("Experiment", list(tech), format_func=lambda k: tech[k]["name"])
    t = tech[key]
    st.write(t["how"]); st.caption(t["limitation"])
    if t["engine"] == "vllm":
        st.warning("Runs in Colab with the vLLM environment. See notebooks/colab_experiments.ipynb, then import the JSON.")
    else:
        model = st.text_input("Model", t["model"], key="model_" + key)
        prompt = st.text_area("Prompt", "Explain how a computer's memory hierarchy affects program speed.")
        tokens = st.slider("Output tokens", 2, 512, 64); reps = st.slider("Repetitions", 1, 20, 5)
        st.caption("Runs on this computer and may download the model. Large models belong in Colab.")
        if st.button("Run", type="primary"):
            try:
                job = api("POST", "/experiments", json=dict(technique=key, model=model, prompt=prompt, tokens=tokens, repeats=reps)).json()["job"]
                with st.spinner("Running..."):
                    while (s := api("GET", f"/jobs/{job}").json())["state"] == "running": time.sleep(2)
                (st.success if s["state"] == "done" else st.error)(s["state"]); st.code(s["log"])
                for r in api("GET", "/experiments").json()[:1]:
                    for v in r["variants"]:
                        st.subheader(v["name"]); st.write(v.get("output") or v.get("error")); st.json(v.get("details", {}), expanded=False)
            except httpx.HTTPStatusError as e:
                st.error(e.response.text)
elif page == "Compare & analytics":
    if ok.empty:
        st.info("Nothing to compare yet.")
    else:
        for col in ("technique", "model", "gpu"):
            ok = ok[ok[col].isin(st.multiselect(col.title(), sorted(ok[col].unique()), sorted(ok[col].unique())))]
        dates = ok.date.str[:10]
        ok = ok[dates.isin(st.multiselect("Date", sorted(dates.unique()), sorted(dates.unique())))].copy()
        ok["run"] = ok.variant + " · " + ok.id.str[:6]
        for col, title in [("total_s", "Latency (s)"), ("ttft_s", "Time to first token (s)"), ("tokens_per_s", "Tokens per second"),
                           ("requests_per_s", "Requests per second"), ("peak_gpu_gb", "Peak GPU memory, Transformers (GB)"), ("gpu_memory_used_gb", "GPU memory used, vLLM incl. reservation (GB)"), ("load_s", "Load time (s)")]:
            if col in ok and ok[col].notna().any():
                st.plotly_chart(px.bar(ok.dropna(subset=[col]), x="run", y=col, color="technique", title=title, hover_data=["model", "gpu"]))
        st.dataframe(ok, hide_index=True)
elif page == "History":
    up = st.file_uploader("Import Colab result JSON", type="json", accept_multiple_files=True)
    if up and st.button("Import"):
        for f in up:
            try: api("POST", "/import", json=json.load(f)); st.success(f.name)
            except (httpx.HTTPError, ValueError) as e: st.error(f"{f.name}: {e}")
    if len(df):
        q = st.text_input("Search")
        st.dataframe(df[df.fillna("").astype(str).apply(lambda r: q.lower() in " ".join(r).lower(), axis=1)], hide_index=True)
        st.download_button("Export CSV", api("GET", "/export.csv").content, "results.csv")
        chosen = st.selectbox("Experiment ID", df.id.unique())
        rec = next(r for r in api("GET", "/experiments").json() if r["id"] == chosen)
        with st.expander("Full record"): st.json(rec)
        if st.checkbox("Confirm delete") and st.button("Delete"):
            api("DELETE", f"/experiments/{chosen}"); st.rerun()
elif page == "Hardware":
    st.caption("This is the computer running the backend. Screening is not verification.")
    st.json(api("GET", "/hardware").json())
else:
    for t in tech.values():
        with st.expander(t["name"]):
            st.write(t["how"]); st.write("**Limitation:** " + t["limitation"]); st.write(f"**Default model:** `{t['model']}`")
