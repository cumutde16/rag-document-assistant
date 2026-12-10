import os
import streamlit as st
from rag import Retriever, chunk_text, evidence_answer, generate_answer

st.set_page_config(page_title='Document Assistant',page_icon='📄')
st.title('Document Assistant')
st.caption('Local TF-IDF retrieval with optional LLM generation')
files=st.file_uploader('Upload UTF-8 text files',type=['txt','md'],accept_multiple_files=True)
question=st.text_input('Ask a question')
generate=st.checkbox('Send retrieved excerpts to configured LLM provider (optional)')
if generate:
    st.warning('Retrieved document text and your question will be sent to the configured external provider. Do not upload sensitive information.')
    model=st.text_input('Model ID',value=os.environ.get('LLM_MODEL',''))
if st.button('Search',disabled=not files or not question.strip()):
    try:
        chunks=[c for f in files for c in chunk_text(f.getvalue().decode('utf-8'),f.name)]
        hits=Retriever(chunks).search(question)
        st.write(generate_answer(question,hits,model) if generate else evidence_answer(hits))
        for chunk,score in hits:
            with st.expander(f'{chunk.id} — {score:.3f}'):
                st.write(chunk.text)
    except Exception as e:
        st.error(f'Unable to complete request ({type(e).__name__}). Check document format and configuration.')
