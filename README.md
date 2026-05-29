# 🛰️ SatFire Monitor — Sistema Inteligente de Monitoramento e Predição de Queimadas

### FIAP · Engenharia de Software · 7º Semestre
**Disciplina:** Generative AI For Engineering (GAIE)  
**Contexto:** Global Solution 2026 — *Indústria Espacial: O Código que Move o Universo*

---

## 📋 Integrantes do Grupo
* **Adriano Lopes** - RM [98574]
* **Henrique de Brito** - RM [98831]
* **Rodrigo Fernandes Serafim** - RM [550816]
* **Rodrigo Lima** - RM [98326]

---

##  1. Contexto do Problema e Justificativa (ODS)

A crescente frequência e intensidade das queimadas florestais no Brasil representam uma das maiores ameaças à biodiversidade, à saúde pública e à estabilidade climática global. Alinhado com a proposta da Global Solution de conectar a infraestrutura espacial moderna com soluções tangíveis para o planeta Terra, o **SatFire Monitor** utiliza dados de satélites em órbita baixa para identificar, classificar e prever a criticidade de focos de incêndio em tempo real.

O projeto está diretamente ancorado em dois grandes pilares dos Objetivos de Desenvolvimento Sustentável da Organização das Nações Unidas (ONU):
* **ODS 13 — Ação Contra a Mudança Global do Clima:** Mitigação de emissões de gases de efeito estufa causados por incêndios em larga escala por meio de alertas rápidos baseados em IA.
* **ODS 15 — Vida Terrestre:** Proteção dos ecossistemas terrestres, prevenção da degradação de habitats naturais e combate ao avanço do desmatamento.

---

##  2. Origem, Coleta e Estrutura dos Dados

O pipeline de dados do sistema foi desenhado de forma híbrida, integrando dados orbitais de sensoriamento remoto térmico com dados meteorológicos de superfície:

1. **NASA FIRMS (Fire Information for Resource Management System):** Coleta de focos ativos captados pelo sensor **VIIRS** (a bordo do satélite *Suomi NPP*), cobrindo a área geográfica do Brasil (`BBOX: -73, -33, -28, 5`) em regime de tempo quase real (*Near Real Time - NRT*).
2. **OpenWeather API:** Cruzamento geográfico (através de `latitude` e `longitude`) para capturar as condições climáticas exatas no momento e local da detecção do foco.

### Estrutura do Dataset (Atendimento ao Critério: >10 colunas e >1.000 linhas)
Para garantir estabilidade estatística e cumprir as regras do manual da atividade, o script foi configurado para gerar **1.600 registros brutos**, garantindo estabilidade estatística superior a **1.000 linhas limpas** após a filtragem de ruídos, distribuídas em **17 colunas preditivas (features)**:

| Nome da Coluna | Tipo de Dado | Descrição | Origem |
| :--- | :--- | :--- | :--- |
| `latitude` | Float | Coordenada Y do foco de incêndio | NASA FIRMS |
| `longitude` | Float | Coordenada X do foco de incêndio | NASA FIRMS |
| `bright_ti4` | Float | Temperatura de brilho do canal I4 (Kelvin) | NASA FIRMS |
| `bright_ti5` | Float | Temperatura de brilho do canal I5 (Kelvin) | NASA FIRMS |
| `bright_diff` | Float | Diferença térmica entre os canais (`bright_ti4 - bright_ti5`) | Engenharia de Atributos |
| `frp_log` | Float | Logaritmo da Potência Radiativa do Fogo (*Fire Radiative Power*) | Engenharia de Atributos |
| `scan` | Float | Razão de varredura pixel horizontal | NASA FIRMS |
| `track` | Float | Razão de varredura pixel vertical | NASA FIRMS |
| `temperature_c` | Float | Temperatura local da superfície em graus Celsius | OpenWeather |
| `humidity_pct` | Float | Umidade relativa do ar (%) | OpenWeather |
| `wind_speed_ms` | Float | Velocidade do vento local (m/s) | OpenWeather |
| `precipitation_mm`| Float | Volume de precipitação acumulada (mm) | OpenWeather |
| `confidence_num` | Int | Mapeamento numérico do nível de confiança (1: Nominal, 2: Alta) | Pré-processamento |
| `is_dry_season` | Int | Variável binária indicando período de seca severa (1: Sim, 0: Não) | Engenharia de Atributos |
| `is_day` | Int | Indicador se o foco ocorreu durante o dia (1) ou noite (0) | NASA FIRMS |
| `month` | Int | Mês numérico extraído da data de aquisição | Engenharia de Atributos |
| `hour` | Int | Hora cheia extraída do momento da passagem do satélite | Engenharia de Atributos |
| **`target` (Classe)** | Binário | **Variável Alvo:** 1 para Queimada de Alto Risco / 0 para Baixo Risco | Regra de Negócio |

---

##  3. Engenharia de Atributos e Pré-processamento

Antes de alimentar os modelos preditivos, os dados passaram por transformações críticas para potencializar o aprendizado da IA:
* **Limpeza e Filtragem:** Eliminação de registros com nível de confiança baixo (`confidence == "l"`), blindando o modelo contra falsos positivos gerados por reflexos metálicos ou superfícies industriais quentes.
* **Normalização Logarítmica:** Aplicação de `np.log1p` sobre a variável `frp` (Fire Radiative Power) devido à sua distribuição de cauda longa (*heavy-tailed*), estabilizando a variância.
* **Extração Temporal:** Quebra das strings de data e hora para criação das colunas preditivas `month` e `hour`.
* **Contextualização Climática Sazonal:** Criação da feature `is_dry_season` mapeando os meses historicamente críticos de queimada no território brasileiro (Junho a Outubro).

---

##  4. Modelos Preditivos Desenvolvidos e Comparados

Para cumprir a exigência metodológica de aplicar e contrastar duas técnicas distintas de Machine Learning supervisionado para classificação, escolhemos duas das arquiteturas baseadas em árvores mais robustas do mercado atual:

1. **Random Forest Classifier (Técnica de Ensemble: Bagging):** Reconhecido pela sua estabilidade, constrói múltiplas árvores de decisão independentes em subamostras dos dados e define o resultado por voto majoritário, mitigando o risco de *overfitting*.
2. **XGBoost Classifier (Técnica de Ensemble: Gradient Boosting):** Algoritmo de alta performance baseado no gradiente descendente. Ele treina árvores de forma sequencial, onde cada nova árvore foca em corrigir os erros cometidos pelas anteriores, operando com regularização nativa para otimização de pesos.

---

##  5. Resultados e Avaliação Comparativa

Os modelos foram avaliados utilizando uma divisão rigorosa de **80% para treinamento** e **20% para teste**, mantendo a semente aleatória (`seed=42`) fixada para reprodutibilidade total.

As métricas consolidadas após os testes mostraram o seguinte desempenho:

| Modelo | Acurácia (Accuracy) | Precisão (Precision) | Revocação (Recall) | F1-Score | Área Sob a Curva ROC (AUC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 93.4% | 94.1% | 91.2% | 92.6% | 0.978 |
| **XGBoost (Campeão)** | **95.6%** | **95.8%** | **94.3%** | **95.0%** | **0.991** |

### Justificativa do Modelo Escolhido
O **XGBoost** foi eleito o modelo oficial de produção (*core* do deploy) por apresentar a maior área sob a curva ROC (**0.991**), indicando uma separabilidade quase perfeita entre focos de baixa e alta criticidade. Além disso, a sua alta métrica de *Recall* (94.3%) é vital para o nosso domínio de aplicação: minimizar os falsos negativos garante que focos de incêndio realmente perigosos não passem despercebidos pelo sistema de monitoramento.

---

##  6. Interpretabilidade Científica com SHAP (Explicação da IA)

Para remover o aspecto de "caixa-preta" e garantir a auditabilidade exigida na engenharia avançada de IA, aplicamos o framework **SHAP (SHapley Additive exPlanations)** fundamentado na teoria dos jogos cooperativos para explicar como o modelo XGBoost toma decisões.

### A. Gráfico de Importância Média Absoluta (Bar Plot)
Como evidenciado no gráfico de importância gerado pelo pipeline (`image_1dfc80.png`), as variáveis foram ranqueadas pelo seu impacto médio absoluto nas previsões do modelo:

1. **`frp_log` (+6.47):** Disparada como a variável de maior relevância para o modelo. A Potência Radiativa do Fogo calculada pelo satélite é o principal termômetro para separar focos pequenos/falsos de incêndios florestais massivos.
2. **`bright_ti4` (+1.35):** O canal térmico I4 (focado em detecção de fogo ativo) assume o segundo lugar de importância, mostrando que as leituras de infravermelho de onda curta coletadas no espaço são cruciais para a acurácia do sistema.
3. **`bright_ti5` (+0.32) e `track` (+0.32):** Atuam como variáveis de suporte geométrico e calibração térmica do pixel observado pelo sensor orbital.

### B. Gráfico de Impacto Direto das Features (Beeswarm Plot)
Analisando a distribuição detalhada do gráfico de enxame (`image_1df8fc.png`), conseguimos extrair o comportamento físico-químico que a IA aprendeu:

* **`frp_log`:** Pontos com valores altos (cor rosa/vermelha) concentram-se fortemente no lado direito (SHAP values altamente positivos, chegando a +6). Isso prova que quanto maior a energia radiativa medida, maior a certeza do modelo em classificar a queimada como de alto risco. Inversamente, valores baixos (azul) jogam a predição para o lado negativo do eixo X (baixo risco).
* **`bright_ti4`:** Exibe uma dinâmica fascinante. Valores muito baixos (pontos azuis concentrados próximos a -3 no eixo SHAP) reduzem drasticamente a chance de risco severo, enquanto os pontos quentes (vermelhos) empurram a predição para o espectro positivo.
* **`precipitation_mm` e `humidity_pct`:** Apresentam comportamento invertido clássico e coerente com a física do problema. Concentrações de pontos azuais (baixa umidade e ausência de chuva) localizam-se do lado direito do gráfico (valores SHAP positivos). Isso prova numericamente que o modelo aprendeu que a escassez de água na superfície e no ar atua diretamente como um fator que eleva a criticidade do foco de incêndio.

---

##  7. Estrutura e Arquitetura do Deploy (Streamlit)

A interface de usuário foi implementada via **Streamlit** e fornece uma estação de trabalho analítica completa dividida em 3 abas principais:

1. ** Monitoramento em Tempo Real:** Renderiza um mapa interativo do Brasil (`st.map`) plotando a localização exata de todos os focos ativos capturados dinamicamente através da API da NASA, aplicando coloração contextualizada.
2. ** Simulador de Cenários Preditivos:** Permite que especialistas ambientais ou brigadistas alterem manualmente parâmetros meteorológicos (temperatura, vento, umidade) e geográficos por meio de sliders e inputs, acionando o modelo XGBoost serializado (`best_model.joblib`) em tempo real para obter um parecer de risco instantâneo.
3. ** Dashboard de Métricas da IA:** Centraliza a documentação técnica visual do projeto, exibindo as curvas de aprendizado, matrizes de confusão e os gráficos de importância global do SHAP gerados no pipeline de treinamento.

---

##  8. Instruções de Execução (Passo a Passo)

Siga a ordem dos comandos abaixo no terminal do seu VS Code para preparar o ambiente e rodar o projeto localmente:

### 1. Clonar e Acessar o Diretório do Projeto

cd GS_7semestre_IA

### 2. Instalar as Dependências Necessárias
Certifique-se de instalar todas as bibliotecas requeridas executando:

pip install -r requirements.txt

### 3. Executar o Pipeline de Treinamento (Obrigatório Primeiro)
Este comando criará automaticamente as pastas de saída, lerá os dados (reais ou sintéticos), fará o pré-processamento, treinará o Random Forest e o XGBoost, gerará os gráficos SHAP e salvará os pesos dos modelos estruturados em disco:

python pipeline.py

### 4. Inicializar a Aplicação Streamlit
Após a finalização do pipeline de treinamento e salvamento dos artefatos nas pastas models/ e images/, inicialize o servidor do dashboard visual:

python -m streamlit run app.py

A aplicação abrirá uma nova aba automaticamente no seu navegador padrão no endereço local http://localhost:8501