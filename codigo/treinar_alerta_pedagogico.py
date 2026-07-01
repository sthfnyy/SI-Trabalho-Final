from pathlib import Path
import json

import numpy as np
import pandas as pd
from joblib import dump


from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix




pasta_proj = Path(__file__).resolve().parent.parent

arq_dados = pasta_proj / "SPHERE dataset.csv"

pasta_saida = pasta_proj / "modelo_alerta"
pasta_saida.mkdir(exist_ok=True)

arq_modelo = pasta_saida / "modelo_alerta_fisica.joblib"
arq_info = pasta_saida / "info_modelo_alerta.json"
arq_exemplo = pasta_saida / "novos_alunos_exemplo.csv"
arq_metricas = pasta_saida / "metricas_modelo_alerta.csv"

col_nota_ini = "FINTEST1"
col_nota_final = "FINTEST2"

# Corte pedagógico para baixo desempenho.
# None = usa a mediana calculada sobre os dados (59.0 no SPHERE).
corte_final = None

# Faixas de risco usadas no relatório final.
# Esses limiares foram definidos como decisão de design do protótipo,
# não derivados de otimização sobre os dados.
lim_risco_alto = 0.70
lim_risco_medio = 0.40


def criar_modelo():
    """
    Cria o modelo usado no protótipo.

    Pipeline:
    1. Preenche valores ausentes com mediana;
    2. Normaliza a variável;
    3. Aplica Gaussian Naive Bayes.
    """
    mod = Pipeline([
        ("imputador", SimpleImputer(strategy="median")),
        ("normalizador", StandardScaler()),
        ("classificador", GaussianNB())
    ])

    return mod


def calc_metricas(y_real, y_pred):
    """
    Calcula as métricas principais.
    Classe positiva: 1 = risco de baixo desempenho.
    """
    return {
        "acuracia": accuracy_score(y_real, y_pred),
        "precisao": precision_score(y_real, y_pred, zero_division=0),
        "recall": recall_score(y_real, y_pred, zero_division=0),
        "f1_score": f1_score(y_real, y_pred, zero_division=0)
    }


def classificar_risco(prob):
    """
    Converte a probabilidade estimada em nível de risco.
    """
    if prob >= lim_risco_alto:
        return "Alto"
    elif prob >= lim_risco_medio:
        return "Médio"
    else:
        return "Baixo"


def sugerir_acao(risco):
    """
    Sugere uma ação pedagógica com base no nível de risco.
    """
    if risco == "Alto":
        return "Acompanhamento prioritário"
    elif risco == "Médio":
        return "Revisão direcionada"
    else:
        return "Acompanhamento regular"



if not arq_dados.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {arq_dados}")

df = pd.read_csv(arq_dados, encoding="latin1")

print("Formato original do dataset:")
print(df.shape)
print()



cols_obrig = [col_nota_ini, col_nota_final]

for col in cols_obrig:
    if col not in df.columns:
        raise ValueError(f"Coluna obrigatória não encontrada no dataset: {col}")



df = df.dropna(subset=[col_nota_final]).copy()

if corte_final is None:
    corte_usado = float(df[col_nota_final].median())
else:
    corte_usado = float(corte_final)

df["baixo_desempenho"] = (df[col_nota_final] < corte_usado).astype(int)

print("Corte usado para baixo desempenho:")
print(corte_usado)
print()

print("Distribuição da classe alvo:")
print(df["baixo_desempenho"].value_counts())
print()



# O protótipo usa apenas FINTEST1 (nota do primeiro semestre).
# Essa escolha é justificada por três motivos:
# (a) é a variável com maior correlação com o alvo (0.62 no treino);
# (b) está disponível no início do segundo semestre, antes de FINTEST2;
# (c) obteve recall superior ao modelo com mais variáveis (ver resultados).
X = df[[col_nota_ini]]
y = df["baixo_desempenho"]

print("Variável usada pelo protótipo:")
print(list(X.columns))
print()

# Escala de FINTEST1 no SPHERE (e esperada na entrada do protótipo): 0 a 100.
# Se a escola usa escala 0 a 10, multiplique as notas por 10 antes de usar.
print(f"Escala esperada de {col_nota_ini}: 0 a 100")
print(f"  Mínimo no dataset de treino : {X[col_nota_ini].min():.1f}")
print(f"  Máximo no dataset de treino : {X[col_nota_ini].max():.1f}")
print(f"  Mediana no dataset de treino: {X[col_nota_ini].median():.1f}")
print()


# 80/20 split para avaliação inicial do modelo
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

mod_split = criar_modelo()
mod_split.fit(X_treino, y_treino)

pred_split = mod_split.predict(X_teste)
prob_split = mod_split.predict_proba(X_teste)[:, 1]

met_split = calc_metricas(y_teste, pred_split)

print("=" * 80)
print("AVALIAÇÃO 80/20")
print("=" * 80)
print(met_split)
print()

mat = confusion_matrix(y_teste, pred_split, labels=[0, 1])
mat_df = pd.DataFrame(
    mat,
    index=["Real: desempenho satisfatório", "Real: baixo desempenho"],
    columns=["Previsto: desempenho satisfatório", "Previsto: baixo desempenho"]
)

print("Matriz de confusão:")
print(mat_df)
print()


#K FOLD
print("=" * 80)
print("VALIDAÇÃO CRUZADA 5-FOLD")
print("=" * 80)

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

linhas_cv = []

for fold, (idx_treino, idx_teste) in enumerate(skf.split(X, y), start=1):
    X_tr = X.iloc[idx_treino]
    X_te = X.iloc[idx_teste]
    y_tr = y.iloc[idx_treino]
    y_te = y.iloc[idx_teste]

    mod_cv = criar_modelo()
    mod_cv.fit(X_tr, y_tr)

    pred_cv = mod_cv.predict(X_te)

    met_cv = calc_metricas(y_te, pred_cv)
    met_cv["fold"] = fold

    linhas_cv.append(met_cv)

df_cv = pd.DataFrame(linhas_cv)

print(df_cv)
print()

resumo_cv = df_cv[["acuracia", "precisao", "recall", "f1_score"]].agg(["mean", "std"])

print("Resumo 5-fold:")
print(resumo_cv)
print()


# TREINO FINAL DO MODELO COM TODOS OS DADOS
mod_final = criar_modelo()
mod_final.fit(X, y)

pacote_modelo = {
    "modelo": mod_final,
    "cols_entrada": [col_nota_ini],
    "col_alvo": "baixo_desempenho",
    "col_nota_final": col_nota_final,
    "corte_usado": corte_usado,
    "lim_risco_alto": lim_risco_alto,
    "lim_risco_medio": lim_risco_medio
}

dump(pacote_modelo, arq_modelo)

info = {
    "descricao": "Protótipo de alerta pedagógico para risco de baixo desempenho em Física.",
    "entrada_necessaria": [col_nota_ini],
    "escala_entrada": "0 a 100 (mesma escala do SPHERE dataset). Se a escola usa 0-10, multiplique por 10.",
    "saida": "Probabilidade estimada de baixo desempenho final",
    "classe_positiva": "baixo_desempenho",
    "regra_classe": f"{col_nota_final} < {corte_usado}",
    "risco_alto": f"probabilidade >= {lim_risco_alto}",
    "risco_medio": f"{lim_risco_medio} <= probabilidade < {lim_risco_alto}",
    "risco_baixo": f"probabilidade < {lim_risco_medio}",
    "nota_limiares": "Os limiares de risco (0.70 e 0.40) foram definidos como decisão de design, não otimizados sobre os dados.",
    "observacao": "A saída é apoio à decisão pedagógica, não decisão automática."
}

with open(arq_info, "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=4)



# CORREÇÃO: valores de FINTEST1 em escala 0-100, que é a escala
# real do dataset SPHERE e a esperada pelo modelo.
df_exemplo = pd.DataFrame({
    "aluno_id": [1, 2, 3, 4, 5],
    "nome": ["Ana", "Bruno", "Carlos", "Carla", "Débora"],
    "FINTEST1": [28.0, 43.0, 52.0, 60.0, 77.0]
})


df_exemplo.to_csv(arq_exemplo, index=False, encoding="utf-8")

print("Arquivo de exemplo gerado:")
print(df_exemplo)
print()
print("Nota: FINTEST1 deve estar em escala 0-100 (mesma do SPHERE).")
print()



df_metricas = pd.DataFrame([
    {
        "avaliacao": "split_80_20",
        **met_split
    },
    {
        "avaliacao": "kfold_5_media",
        "acuracia":  resumo_cv.loc["mean", "acuracia"],
        "precisao":  resumo_cv.loc["mean", "precisao"],
        "recall":    resumo_cv.loc["mean", "recall"],
        "f1_score":  resumo_cv.loc["mean", "f1_score"],
    },
    {
        "avaliacao": "kfold_5_desvio",
        "acuracia":  resumo_cv.loc["std", "acuracia"],
        "precisao":  resumo_cv.loc["std", "precisao"],
        "recall":    resumo_cv.loc["std", "recall"],
        "f1_score":  resumo_cv.loc["std", "f1_score"],
    },
])

df_metricas.to_csv(arq_metricas, index=False, encoding="utf-8")



print("=" * 80)
print("MODELO TREINADO E SALVO")
print("=" * 80)
print(f"Modelo salvo em: {arq_modelo}")
print(f"Informações salvas em: {arq_info}")
print(f"Exemplo de entrada salvo em: {arq_exemplo}")
print(f"Métricas salvas em: {arq_metricas}")
print()
print("Agora use o arquivo usar_alerta_pedagogico.py para gerar o relatório de risco.")