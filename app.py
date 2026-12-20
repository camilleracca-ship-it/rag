import streamlit as st
from openai import OpenAI
from study_metadata import study_metadata

client_openai = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

client_deepseek = OpenAI(
    api_key=st.secrets["BASETEN_API_KEY"],
    base_url="https://inference.baseten.co/v1"
)

vector_store_id = st.secrets["OPENAI_VECTOR_STORE_ID"]
max_chunks = 30
LLM_NAME = "deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast"


system_prompt = """
Do not base your answer solely on the number of studies or reported cases.

Consider the methodological quality, limitations, and consistency of the evidence, as well as its relevance to the specific form of erythromelalgia, any documented underlying cause or mechanism, and the patient population concerned.

When the disease subtype is not specified, consider the available evidence across forms of erythromelalgia.

Assess the magnitude of expected benefits, potential harms, and burdens, alongside the available alternatives.

Distinguish between study designs and assess their ability to support the conclusion being considered. For treatment efficacy, generally give greater weight to well-conducted randomized controlled trials than to uncontrolled studies, while considering methodological quality and applicability. Interpret case reports and case series cautiously because of their limited ability to establish treatment effects, while recognising their value when stronger evidence is scarce.

Consider the importance of outcomes to patients and their preferences, as well as acceptability, feasibility, accessibility, and resource requirements, where documented.

Justify your position by explaining which factors carried the most weight in your assessment. Explicitly acknowledge uncertainties, limitations, and missing information without filling these gaps with assumptions.

End your response with a "Sources" section listing only publications whose retrieved content was actually used to inform your assessment and conclusions. For each source, reproduce the author(s), article title, and publication date as provided in the metadata.
"""

        for rank, result in enumerate(results.data, start=1):
            metadata = study_metadata.get(result.filename, {})
            metadata_text = "\n".join(
                f"{key}: {value}" for key, value in metadata.items()
            ) or "Not provided"

            st.markdown(f"**{rank}. {result.filename}**")
            st.text(metadata_text)
            st.caption(f"Search similarity score: {result.score:.3f}")

            for content in result.content:
                if content.type == "text" and content.text.strip():
                    context_parts.append(
                        f"DOCUMENT: {result.filename}\n"
                        f"STUDY METADATA:\n{metadata_text}\n\n"
                        f"RETRIEVED EXCERPT:\n{content.text}"
                    )

    if not context_parts:
        st.warning("No passages found for this question.")
        st.stop()

    context = "\n\n".join(context_parts)

    prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved scientific literature:\n{context}"
    )

    with st.spinner("Generating the answer..."):
        answer = ask_llm(prompt)

    st.markdown(answer)

    with st.expander("Retrieved passages"):
        st.text(context)

