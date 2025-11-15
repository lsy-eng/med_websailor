import streamlit as st

LOG_PATH = './logs/chain.log'

st.title('ReAct 思考链日志可视化')

with open(LOG_PATH, 'r', encoding='utf-8') as f:
    logs = f.read().split('---\n')

for i, log in enumerate(logs):
    if log.strip():
        st.subheader(f'Step {i+1}')
        st.text(log.strip())
