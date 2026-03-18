import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configuração da página principal
st.set_page_config(page_title="Preditor de Risco - Passos Mágicos", page_icon="🔮", layout="centered")

# Carregar o modelo treinado (com cache para ser mais rápido)
@st.cache_resource
def load_model():
    return joblib.load('modelo_passos.pkl')

try:
    modelo = load_model()
except Exception as e:
    st.error("Erro ao carregar o modelo. Verifique se o ficheiro 'modelo_passos.pkl' está na mesma pasta.")
    st.stop()

# Cabeçalho da Aplicação
st.image("https://passosmagicos.org.br/wp-content/uploads/2020/10/logo-passos-magicos.png", width=200)
st.title("🔮 Sistema Preditivo de Risco Educacional")
st.markdown("""
Insira os indicadores atuais do aluno para prever a probabilidade de **queda no desempenho (IDA < 6)** ou **agravamento da defasagem** no próximo ciclo.
""")

st.divider()

# Formulário para o utilizador introduzir as notas/indicadores
with st.form("form_aluno"):
    st.subheader("Indicadores do Aluno")
    
    col1, col2 = st.columns(2)
    with col1:
        ieg = st.slider("Engajamento (IEG) - 0 a 10", 0.0, 10.0, 7.0)
        iaa = st.slider("Autoavaliação (IAA) - 0 a 10", 0.0, 10.0, 7.0)
        ips = st.slider("Saúde Psicossocial (IPS) - 0 a 10", 0.0, 10.0, 7.0)
    with col2:
        ipp = st.slider("Avaliação Psicopedagógica (IPP) - 0 a 10", 0.0, 10.0, 7.0)
        ipv = st.slider("Ponto de Virada (IPV) - 0 a 10", 0.0, 10.0, 7.0)
    
    # Botão de submissão
    submitted = st.form_submit_button("Analisar Risco do Aluno", use_container_width=True)

# Lógica após o clique no botão
if submitted:
    # Preparar os dados para a IA (na mesma ordem em que o modelo foi treinado)
    dados_entrada = pd.DataFrame([[ieg, iaa, ips, ipp, ipv]], 
                                 columns=['IEG', 'IAA', 'IPS', 'IPP', 'IPV'])
    
    # Fazer a predição
    probabilidade = modelo.predict_proba(dados_entrada)[0][1] * 100
    
    st.divider()
    st.subheader("📊 Resultado da Análise")
    
    # Exibir o alerta de acordo com o risco
    if probabilidade > 50:
        st.error(f"🚨 **ALTO RISCO DETETADO!** Probabilidade de queda: {probabilidade:.1f}%")
        st.write("**Ação Recomendada:** Acionar a equipa de psicologia e tutoria para acompanhamento urgente. O aluno apresenta padrões de defasagem.")
    elif probabilidade > 30:
        st.warning(f"🟡 **Risco Moderado.** Probabilidade de queda: {probabilidade:.1f}%")
        st.write("**Ação Recomendada:** Monitorizar o engajamento nas próximas entregas quinzenais.")
    else:
        st.success(f"✅ **Aluno Fora de Risco.** Probabilidade de queda: {probabilidade:.1f}%")
        st.write("**Ação Recomendada:** Manter os incentivos atuais. O aluno segue uma boa trajetória de desenvolvimento.")