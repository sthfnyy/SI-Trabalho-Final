# Alerta Pedagógico com Gaussian Naive Bayes

Protótipo de alerta pedagógico para identificação antecipada de estudantes com risco de baixo desempenho em Física, utilizando o dataset SPHERE e o algoritmo Gaussian Naive Bayes.

## Sobre o projeto

Este projeto foi desenvolvido como trabalho final da disciplina de Sistemas Inteligentes.

O objetivo é construir um protótipo simples e interpretável capaz de estimar o risco de baixo desempenho final de estudantes em Física a partir de uma nota anterior.

A proposta utiliza a variável `FINTEST1`, correspondente à nota do primeiro semestre, para estimar o risco de baixo desempenho definido a partir de `FINTEST2`, nota final do segundo semestre.

O sistema gera um relatório em CSV com:

- probabilidade estimada de baixo desempenho;
- classificação provável;
- nível de risco;
- ação pedagógica sugerida.

## Dataset

O projeto utiliza o dataset **SPHERE — Students’ Performance Dataset in Physics Education Research**.

Características principais:

- 497 estudantes;
- 331 variáveis;
- dados de estudantes do ensino médio em Física;
- coleta realizada em quatro escolas públicas da Indonésia;
- inclui notas, avaliações conceituais, desempenho em laboratório e atitudes em relação à Física.

A variável alvo do projeto foi criada a partir de `FINTEST2`.

Critério adotado:

| Condição | Classe | Interpretação |
|---|---:|---|
| `FINTEST2 < 59` | 1 | Baixo desempenho |
| `FINTEST2 >= 59` | 0 | Desempenho satisfatório |

A mediana de `FINTEST2` no dataset foi 59. Portanto, baixo desempenho foi definido como desempenho abaixo da mediana do conjunto analisado.

## Estrutura do projeto

    .
    ├── SPHERE dataset.csv
    ├── scripts/
    │   ├── experimento_gaussian_naive_bayes.py
    │   ├── experimento_gaussian_naive_bayes_selecao_atributos.py
    │   ├── experimento_gaussian_nb_robusto.py
    │   ├── treinar_alerta_pedagogico.py
    │   └── usar_alerta_pedagogico.py
    ├── modelo_alerta/
    │   ├── modelo_alerta_fisica.joblib
    │   ├── info_modelo_alerta.json
    │   ├── novos_alunos_exemplo.csv
    │   ├── metricas_modelo_alerta.csv
    │   └── relatorio_alunos_em_risco.csv
    └── README.md

## Scripts principais

### `experimento_gaussian_nb_robusto.py`

Script principal dos experimentos utilizados no artigo.

Ele compara diferentes configurações:

1. classe majoritária;
2. apenas `FINTEST1`;
3. todas as variáveis numéricas;
4. top 3 variáveis por correlação.

Também realiza três estratégias de avaliação:

1. split treino/teste 80/20;
2. validação cruzada estratificada com 5 folds;
3. validação por escola.

Arquivos gerados:

    resultados_split_baselines.csv
    resultados_kfold_detalhado.csv
    resultados_kfold_resumo.csv
    resultados_validacao_por_escola_detalhado.csv
    resultados_validacao_por_escola_resumo.csv

### `treinar_alerta_pedagogico.py`

Treina o modelo final do protótipo usando apenas `FINTEST1`.

O script:

- carrega o dataset SPHERE;
- cria a classe `baixo_desempenho`;
- treina o pipeline com Gaussian Naive Bayes;
- salva o modelo treinado;
- gera um arquivo de exemplo para novos alunos;
- salva as métricas do modelo.

Arquivos gerados:

    modelo_alerta/modelo_alerta_fisica.joblib
    modelo_alerta/info_modelo_alerta.json
    modelo_alerta/novos_alunos_exemplo.csv
    modelo_alerta/metricas_modelo_alerta.csv

### `usar_alerta_pedagogico.py`

Aplica o modelo treinado em novos alunos.

O script:

- carrega o modelo salvo;
- recebe um CSV com notas anteriores dos alunos;
- calcula a probabilidade de baixo desempenho;
- classifica o risco como alto, médio ou baixo;
- gera um relatório final em CSV.

Arquivo gerado:

    modelo_alerta/relatorio_alunos_em_risco.csv

## Instalação

Crie um ambiente virtual:

    python -m venv .venv

Ative o ambiente:

No Linux/macOS:

    source .venv/bin/activate

No Windows:

    .venv\Scripts\activate

Instale as dependências:

    pip install pandas numpy scikit-learn joblib

## Como executar

Antes de executar os scripts, coloque o arquivo do dataset na raiz do projeto com o nome:

    SPHERE dataset.csv

### 1. Executar o experimento principal

    python scripts/experimento_gaussian_nb_robusto.py

Esse comando gera os resultados experimentais usados nas tabelas do artigo.

### 2. Treinar o modelo final do protótipo

    python scripts/treinar_alerta_pedagogico.py

Esse comando treina o modelo final e salva os arquivos dentro da pasta `modelo_alerta`.

### 3. Gerar relatório para novos alunos

Usando o arquivo de exemplo:

    python scripts/usar_alerta_pedagogico.py

Usando uma nota única em escala de 0 a 10:

    python scripts/usar_alerta_pedagogico.py --nota 5.2

Nesse caso, a nota é convertida automaticamente para escala de 0 a 100.

Usando um CSV próprio:

    python scripts/usar_alerta_pedagogico.py --entrada caminho/para/alunos.csv --saida caminho/para/relatorio.csv

O CSV de entrada deve conter a coluna:

    FINTEST1

com valores em escala de 0 a 100.

## Níveis de risco

O modelo gera uma probabilidade entre 0 e 1. Essa probabilidade é convertida em três níveis de risco:

| Probabilidade | Nível de risco | Ação sugerida |
|---:|---|---|
| `prob >= 0.70` | Alto | Acompanhamento prioritário |
| `0.40 <= prob < 0.70` | Médio | Revisão direcionada |
| `prob < 0.40` | Baixo | Acompanhamento regular |

Os limiares 0,40 e 0,70 foram definidos como parâmetros de configuração do protótipo. Eles não foram obtidos por otimização estatística e podem ser ajustados em uma aplicação real.

## Resultados principais

O modelo final utiliza apenas `FINTEST1`.

Resultados obtidos:

| Avaliação | Acurácia | Recall |
|---|---:|---:|
| Split 80/20 | 0,80 | 0,82 |
| Validação cruzada 5-fold | 0,795 | 0,796 |
| Validação por escola | 0,771 | 0,651 |

O recall recebeu maior atenção porque representa a capacidade do modelo de identificar estudantes que realmente estão em risco de baixo desempenho.

## Interpretação

O protótipo deve ser interpretado como uma ferramenta de apoio à decisão pedagógica.

Ele não substitui o professor e não determina automaticamente o desempenho do estudante. Sua função é organizar informações já disponíveis e indicar quais alunos podem precisar de maior acompanhamento antes da avaliação final.

## Limitações

- O dataset utilizado foi coletado em escolas da Indonésia.
- O modelo ainda não foi validado com dados de escolas brasileiras.
- A classe de baixo desempenho foi definida pela mediana do dataset.
- Os limiares de risco foram definidos como configuração do protótipo.
- O trabalho avalia a identificação antecipada de risco, não o efeito de uma intervenção pedagógica posterior.

## Trabalhos futuros

Como continuidade, sugere-se:

- validar o protótipo com dados de escolas brasileiras;
- testar critérios de corte baseados em notas mínimas de aprovação;
- incluir variáveis simples como frequência e notas parciais;
- comparar o Gaussian Naive Bayes com outros algoritmos interpretáveis;
- avaliar o impacto de intervenções pedagógicas após a geração dos alertas.

## Autoras

- Sthefany Moura Godinho
- Rais Eliete Sousa

Universidade Federal do Piauí — UFPI  
Campus Senador Helvídio Nunes de Barros
