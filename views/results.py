import streamlit as st

def render():
    st.title("Disease Analysis Results")
    st.caption("Research and education tool. The output is not a diagnosis.")

    scan_id = st.session_state.get("scan_id")
    if not scan_id:
        st.warning("No scan uploaded. Please go back to the Upload screen.")
        if st.button("← Back to Upload"):
            st.session_state.stage = "upload"
            st.rerun()
        return

    st.subheader("Analysis Report")

    # Only a real result is shown. This page is not connected to the model yet.
    result = st.session_state.get("analysis_result")
    if not result:
        st.info("No analysis result is available for this scan.")
        if st.button("← Back to Viewer"):
            st.session_state.stage = "viewer"
            st.rerun()
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Class", result["predicted_class_label"])
    col2.metric("Confidence Score", f"{result['confidence'] * 100:.2f}%")
    col3.metric("Meets Threshold", "YES" if result["above_threshold"] else "NO")

    st.divider()
    st.write("### Class Probabilities")
    for label, prob in result["probabilities"].items():
        st.progress(prob, text=f"{label}: {prob * 100:.2f}%")

    st.info("Disclaimer: This is for research and educational purposes only and should not be considered a substitute for diagnosis by a qualified healthcare professional.")

    st.divider()
    if st.button("← Back to Viewer"):
        st.session_state.stage = "viewer"
        st.rerun()
