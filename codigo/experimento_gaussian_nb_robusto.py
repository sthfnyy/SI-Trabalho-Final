from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


pasta_base = Path(__file__).resolve().parent.parent
caminho_csv = pasta_base / "SPHERE dataset.csv"

if not caminho_csv.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {caminho_csv}")

df = pd.read_csv(caminho_csv, encoding="latin1")

print("Formato original do dataset:")
print(df.shape)
print()



# 1 = baixo desempenho
# 0 = desempenho satisfatório

corte = df["FINTEST2"].median()

df["baixo_desempenho"] = (df["FINTEST2"] < corte).astype(int)

print("Ponto de corte usado:")
print(corte)
print()

print("Distribuição das classes:")
print(df["baixo_desempenho"].value_counts())
print()


# IDENTIFICAR COLUNA SCH DA ESCOLA


if "SCH" in df.columns:
    col_escola = "SCH"
else:
    possiveis_cols_escola = [
        col for col in df.columns
        if any(txt in col.lower() for txt in ["school", "escola", "sch"])
    ]

    col_escola = possiveis_cols_escola[0] if possiveis_cols_escola else None

print("Coluna de escola encontrada:")
print(col_escola)
print()


# SELECIONA VARIÁVEIS NUMERICAS

df_num = df.select_dtypes(include=["int64", "float64"]).copy()

cols_remover = [
    "NO",
    "FINTEST2",
    "TEACHPRED",
    "baixo_desempenho"
]

# Remove também a escola das entradas.
# A escola será usada apenas para validação por grupo.
if col_escola is not None:
    cols_remover.append(col_escola)

X = df_num.drop(columns=cols_remover, errors="ignore")
y = df["baixo_desempenho"]

print("Quantidade de variáveis de entrada:")
print(X.shape[1])
print()

print("Variáveis de entrada:")
print(list(X.columns))
print()



def criar_gnb():
    """
    pipeline com:
    1. imputação de valores ausentes;
    2. normalização;
    3. Gaussian Naive Bayes.
    """
    modelo = Pipeline([
        ("imputador", SimpleImputer(strategy="median")),
        ("normalizador", StandardScaler()),
        ("classificador", GaussianNB())
    ])

    return modelo


def calc_metricas(y_real, y_pred):
    """
    Calcula as métricas principais.
    A classe positiva é 1 = baixo desempenho.
    """
    return {
        "Acurácia": accuracy_score(y_real, y_pred),
        "Precisão": precision_score(y_real, y_pred, zero_division=0),
        "Recall": recall_score(y_real, y_pred, zero_division=0),
        "F1-score": f1_score(y_real, y_pred, zero_division=0)
    }


def selecionar_top_corr(X_treino, y_treino, qtd=3):
    """
    Seleciona as variáveis mais correlacionadas com a classe alvo.

    Importante:
    essa função deve receber somente dados de treino.
    Para evitar vazamento de informação do teste.
    """
    df_corr = X_treino.copy()
    df_corr["baixo_desempenho"] = y_treino.values

    corr = df_corr.corr(numeric_only=True)["baixo_desempenho"]
    corr = corr.drop("baixo_desempenho")
    corr_abs = corr.abs().fillna(0).sort_values(ascending=False)

    cols_top = list(corr_abs.head(qtd).index)

    return cols_top


def imprimir_matriz(y_real, y_pred):
    """
    Imprimir a matriz de confusao
    """
    mat = confusion_matrix(y_real, y_pred, labels=[0, 1])

    mat_df = pd.DataFrame(
        mat,
        index=[
            "Real: desempenho satisfatório",
            "Real: baixo desempenho"
        ],
        columns=[
            "Previsto: desempenho satisfatório",
            "Previsto: baixo desempenho"
        ]
    )

    print(mat_df)
    print()


#80/20 split

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

cols_top3 = selecionar_top_corr(X_treino, y_treino, qtd=3)

print("=" * 80)
print("TOP 3 VARIÁVEIS NO SPLIT 80/20")
print("=" * 80)
print(cols_top3)
print()


# AVALIAÇÃO NO SPLIT 80/20 COM BASELINES

print("=" * 80)
print("AVALIAÇÃO NO SPLIT 80/20")
print("=" * 80)

resultados_split = []


# Baseline: classe majoritária

mod_dummy = DummyClassifier(strategy="most_frequent", random_state=42)
mod_dummy.fit(X_treino, y_treino)

pred_dummy = mod_dummy.predict(X_teste)

met_dummy = calc_metricas(y_teste, pred_dummy)
met_dummy["Modelo"] = "Baseline — classe majoritária"
met_dummy["Variáveis usadas"] = "Nenhuma variável preditiva"
met_dummy["Qtd. variáveis"] = 0

resultados_split.append(met_dummy)

print("Baseline — classe majoritária")
print(met_dummy)
imprimir_matriz(y_teste, pred_dummy)


# Baseline: apenas FINTEST1

if "FINTEST1" in X.columns:
    mod_fintest1 = criar_gnb()

    mod_fintest1.fit(X_treino[["FINTEST1"]], y_treino)
    pred_fintest1 = mod_fintest1.predict(X_teste[["FINTEST1"]])

    met_fintest1 = calc_metricas(y_teste, pred_fintest1)
    met_fintest1["Modelo"] = "Baseline — apenas FINTEST1"
    met_fintest1["Variáveis usadas"] = "FINTEST1"
    met_fintest1["Qtd. variáveis"] = 1

    resultados_split.append(met_fintest1)

    print("Baseline — apenas FINTEST1")
    print(met_fintest1)
    imprimir_matriz(y_teste, pred_fintest1)
else:
    print("Coluna FINTEST1 não encontrada. Baseline com FINTEST1 pulado.")
    print()


# Modelo base: todas as variáveis

mod_base = criar_gnb()

mod_base.fit(X_treino, y_treino)
pred_base = mod_base.predict(X_teste)

met_base = calc_metricas(y_teste, pred_base)
met_base["Modelo"] = "GaussianNB — todas as variáveis"
met_base["Variáveis usadas"] = ", ".join(X.columns)
met_base["Qtd. variáveis"] = X.shape[1]

resultados_split.append(met_base)

print("GaussianNB — todas as variáveis")
print(met_base)
imprimir_matriz(y_teste, pred_base)


# Modelo final: top 3 variáveis

mod_top3 = criar_gnb()

mod_top3.fit(X_treino[cols_top3], y_treino)
pred_top3 = mod_top3.predict(X_teste[cols_top3])

met_top3 = calc_metricas(y_teste, pred_top3)
met_top3["Modelo"] = "GaussianNB — top 3 variáveis"
met_top3["Variáveis usadas"] = ", ".join(cols_top3)
met_top3["Qtd. variáveis"] = len(cols_top3)

resultados_split.append(met_top3)

print("GaussianNB top 3 variáveis")
print(met_top3)
imprimir_matriz(y_teste, pred_top3)

print("Relatório de classificação top 3 variáveis:")
print(classification_report(
    y_teste,
    pred_top3,
    target_names=[
        "Desempenho satisfatório",
        "Baixo desempenho"
    ],
    zero_division=0
))


# K-FOLD COM SELEÇÃO DE ATRIBUTOS DENTRO DE CADA FOLD

def avaliar_kfold(nome_modelo, tipo_modelo, qtd_top=3, n_splits=5):
    """
    Avalia um modelo com validação cruzada estratificada.

    tipo_modelo pode ser:
    - "dummy"
    - "fintest1"
    - "todas"
    - "top_corr"
    """

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    linhas = []

    for num_fold, (idx_treino, idx_teste) in enumerate(skf.split(X, y), start=1):
        X_tr = X.iloc[idx_treino]
        X_te = X.iloc[idx_teste]
        y_tr = y.iloc[idx_treino]
        y_te = y.iloc[idx_teste]

        if tipo_modelo == "dummy":
            cols_usadas = list(X.columns)

            modelo = DummyClassifier(
                strategy="most_frequent",
                random_state=42
            )

            modelo.fit(X_tr[cols_usadas], y_tr)
            pred = modelo.predict(X_te[cols_usadas])

        elif tipo_modelo == "fintest1":
            if "FINTEST1" not in X.columns:
                continue

            cols_usadas = ["FINTEST1"]

            modelo = criar_gnb()
            modelo.fit(X_tr[cols_usadas], y_tr)
            pred = modelo.predict(X_te[cols_usadas])

        elif tipo_modelo == "todas":
            cols_usadas = list(X.columns)

            modelo = criar_gnb()
            modelo.fit(X_tr[cols_usadas], y_tr)
            pred = modelo.predict(X_te[cols_usadas])

        elif tipo_modelo == "top_corr":
            # Seleção feita somente com o treino do fold.
            cols_usadas = selecionar_top_corr(
                X_tr,
                y_tr,
                qtd=qtd_top
            )

            modelo = criar_gnb()
            modelo.fit(X_tr[cols_usadas], y_tr)
            pred = modelo.predict(X_te[cols_usadas])

        else:
            raise ValueError("tipo_modelo inválido.")

        met = calc_metricas(y_te, pred)

        linha = {
            "Modelo": nome_modelo,
            "Fold": num_fold,
            "Qtd. variáveis": len(cols_usadas),
            "Variáveis usadas": ", ".join(cols_usadas),
            **met
        }

        linhas.append(linha)

    return pd.DataFrame(linhas)


print("=" * 80)
print("VALIDAÇÃO CRUZADA K-FOLD")
print("=" * 80)

res_kfold = pd.concat([
    avaliar_kfold(
        "Baseline — classe majoritária",
        "dummy",
        n_splits=5
    ),
    avaliar_kfold(
        "Baseline — apenas FINTEST1",
        "fintest1",
        n_splits=5
    ),
    avaliar_kfold(
        "GaussianNB — todas as variáveis",
        "todas",
        n_splits=5
    ),
    avaliar_kfold(
        "GaussianNB — top 3 por correlação",
        "top_corr",
        qtd_top=3,
        n_splits=5
    )
], ignore_index=True)

resumo_kfold = (
    res_kfold
    .groupby("Modelo")
    .agg({
        "Acurácia": ["mean", "std"],
        "Precisão": ["mean", "std"],
        "Recall": ["mean", "std"],
        "F1-score": ["mean", "std"]
    })
)

print(resumo_kfold)
print()


# VALIDAÇÃO POR ESCOLA

print("=" * 80)
print("VALIDAÇÃO POR ESCOLA")
print("=" * 80)

resultados_escola = []

if col_escola is None:
    print("Coluna da escola não encontrada.")
    print()
else:
    escolas = sorted(df[col_escola].dropna().unique(), key=str)

    print("Escolas encontradas:")
    print(escolas)
    print()

    for escola_teste in escolas:
        mask_teste = df[col_escola] == escola_teste
        mask_treino = ~mask_teste

        X_tr = X.loc[mask_treino]
        X_te = X.loc[mask_teste]
        y_tr = y.loc[mask_treino]
        y_te = y.loc[mask_teste]

        print(f"Escola de teste: {escola_teste}")

        # Baseline: apenas FINTEST1        
        if "FINTEST1" in X.columns:
            cols_fintest1 = ["FINTEST1"]

            mod_loso_fintest1 = criar_gnb()
            mod_loso_fintest1.fit(X_tr[cols_fintest1], y_tr)
            pred_loso_fintest1 = mod_loso_fintest1.predict(X_te[cols_fintest1])

            met_loso_fintest1 = calc_metricas(y_te, pred_loso_fintest1)

            resultados_escola.append({
                "Escola teste": escola_teste,
                "Modelo": "Baseline — apenas FINTEST1",
                "Qtd. estudantes teste": int(mask_teste.sum()),
                "Qtd. variáveis": len(cols_fintest1),
                "Variáveis usadas": ", ".join(cols_fintest1),
                **met_loso_fintest1
            })

            print("Baseline — apenas FINTEST1:")
            print(met_loso_fintest1)
        else:
            print("Coluna FINTEST1 não encontrada. Baseline pulado.")


        # Modelo com todas as variáveis        
        mod_loso_base = criar_gnb()
        mod_loso_base.fit(X_tr, y_tr)
        pred_loso_base = mod_loso_base.predict(X_te)

        met_loso_base = calc_metricas(y_te, pred_loso_base)

        resultados_escola.append({
            "Escola teste": escola_teste,
            "Modelo": "GaussianNB — todas as variáveis",
            "Qtd. estudantes teste": int(mask_teste.sum()),
            "Qtd. variáveis": X.shape[1],
            "Variáveis usadas": ", ".join(X.columns),
            **met_loso_base
        })

        print("GaussianNB — todas as variáveis:")
        print(met_loso_base)

        
        # Modelo com top 3 variáveis
        
        # A seleção das variáveis é feita somente com os dados
        # das escolas de treino, evitando vazamento de informação.

        cols_top3_escola = selecionar_top_corr(X_tr, y_tr, qtd=3)

        mod_loso_top3 = criar_gnb()
        mod_loso_top3.fit(X_tr[cols_top3_escola], y_tr)
        pred_loso_top3 = mod_loso_top3.predict(X_te[cols_top3_escola])

        met_loso_top3 = calc_metricas(y_te, pred_loso_top3)

        resultados_escola.append({
            "Escola teste": escola_teste,
            "Modelo": "GaussianNB — top 3 por correlação",
            "Qtd. estudantes teste": int(mask_teste.sum()),
            "Qtd. variáveis": len(cols_top3_escola),
            "Variáveis usadas": ", ".join(cols_top3_escola),
            **met_loso_top3
        })

        print("Top 3 variáveis:", cols_top3_escola)
        print("GaussianNB — top 3 por correlação:")
        print(met_loso_top3)
        print()

res_escola = pd.DataFrame(resultados_escola)

if not res_escola.empty:
    resumo_escola = (
        res_escola
        .groupby("Modelo")
        .agg({
            "Acurácia": ["mean", "std"],
            "Precisão": ["mean", "std"],
            "Recall": ["mean", "std"],
            "F1-score": ["mean", "std"]
        })
    )

    print("Resumo da validação por escola:")
    print(resumo_escola)
    print()


# 10. SALVAR RESULTADOS

pd.DataFrame(resultados_split).to_csv(
    pasta_base / "resultados_split_baselines.csv",
    index=False,
    encoding="utf-8"
)

res_kfold.to_csv(
    pasta_base / "resultados_kfold_detalhado.csv",
    index=False,
    encoding="utf-8"
)

resumo_kfold.to_csv(
    pasta_base / "resultados_kfold_resumo.csv",
    encoding="utf-8"
)

if not res_escola.empty:
    res_escola.to_csv(
        pasta_base / "resultados_validacao_por_escola_detalhado.csv",
        index=False,
        encoding="utf-8"
    )

    resumo_escola.to_csv(
        pasta_base / "resultados_validacao_por_escola_resumo.csv",
        encoding="utf-8"
    )

print("=" * 80)
print("ARQUIVOS SALVOS")
print("=" * 80)

print(pasta_base / "resultados_split_baselines.csv")
print(pasta_base / "resultados_kfold_detalhado.csv")
print(pasta_base / "resultados_kfold_resumo.csv")

if not res_escola.empty:
    print(pasta_base / "resultados_validacao_por_escola_detalhado.csv")
    print(pasta_base / "resultados_validacao_por_escola_resumo.csv")