from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from joblib import load



pasta_proj = Path(__file__).resolve().parent.parent

pasta_modelo = pasta_proj / "modelo_alerta"
arq_modelo = pasta_modelo / "modelo_alerta_fisica.joblib"

arq_padrao_entrada = pasta_modelo / "novos_alunos_exemplo.csv"
arq_padrao_saida = pasta_modelo / "relatorio_alunos_em_risco.csv"



def classificar_risco(prob, lim_alto, lim_medio):
    if prob >= lim_alto:
        return "Alto"
    elif prob >= lim_medio:
        return "Médio"
    else:
        return "Baixo"


def sugerir_acao(risco):
    if risco == "Alto":
        return "Acompanhamento prioritário"
    elif risco == "Médio":
        return "Revisão direcionada"
    else:
        return "Acompanhamento regular"


def carregar_entrada(arq_entrada, nota_unica):
    if nota_unica is not None:
        if nota_unica < 0 or nota_unica > 10:
            raise ValueError(
                "A nota informada pelo terminal deve estar entre 0 e 10."
            )
        nota_convertida = nota_unica * 10
        df_novo = pd.DataFrame({
            "aluno_id": [1],
            "nome": ["Aluno informado no terminal"],
            "FINTEST1": [nota_convertida],
            "nota_informada_0a10": [nota_unica]
        })
        return df_novo

    if not arq_entrada.exists():
        raise FileNotFoundError(
            f"Arquivo de entrada não encontrado: {arq_entrada}\n"
            f"Use o arquivo de exemplo gerado em: {arq_padrao_entrada}"
        )

    df_novo = pd.read_csv(arq_entrada, encoding="utf-8")
    return df_novo


def main():
    parser = argparse.ArgumentParser(
        description="Gera alerta pedagógico de risco de baixo desempenho em Física."
    )
    parser.add_argument("--entrada", type=str, default=str(arq_padrao_entrada))
    parser.add_argument("--saida", type=str, default=str(arq_padrao_saida))
    parser.add_argument("--nota", type=float, default=None,
        help="Testa um único aluno informando a nota do 1º semestre em escala 0 a 10.")
    args = parser.parse_args()

    arq_entrada = Path(args.entrada)
    arq_saida = Path(args.saida)

    if not arq_modelo.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {arq_modelo}\n"
            "Execute primeiro o script treinar_alerta_pedagogico.py"
        )

    pacote = load(arq_modelo)
    mod = pacote["modelo"]
    cols_entrada = pacote["cols_entrada"]
    lim_alto = pacote["lim_risco_alto"]
    lim_medio = pacote["lim_risco_medio"]
    corte_usado = pacote["corte_usado"]

    df_novo = carregar_entrada(arq_entrada, args.nota)

    for col in cols_entrada:
        if col not in df_novo.columns:
            raise ValueError(f"Coluna obrigatória ausente no arquivo de entrada: {col}")
        df_novo[col] = pd.to_numeric(df_novo[col], errors="coerce")

    if df_novo[cols_entrada].isna().any().any():
        raise ValueError("Existem valores ausentes ou inválidos em FINTEST1.")

    # Alerta de escala: FINTEST1 deve estar em escala 0-100 (mesma do SPHERE).
    # Se todos os valores forem <= 10, provavelmente estão em escala 0-10
    # e precisam ser multiplicados por 10 antes de usar este script.
    max_fintest1 = df_novo["FINTEST1"].max()
    if max_fintest1 <= 10:
        print("[AVISO] Os valores de FINTEST1 no arquivo de entrada são todos <= 10.")
        print("        O modelo foi treinado com FINTEST1 em escala 0-100.")
        print("        Se as notas estão em escala 0-10, multiplique-as por 10")
        print("        antes de usar este script, ou use a flag --nota para")
        print("        informar uma nota única em escala 0-10 com conversão automática.")
        print()

    X_novo = df_novo[cols_entrada]
    prob_risco = mod.predict_proba(X_novo)[:, 1]
    pred_classe = (prob_risco >= 0.5).astype(int)

    df_saida = df_novo.copy()
    df_saida["prob_baixo_desempenho"] = np.round(prob_risco, 4)
    df_saida["prob_baixo_desempenho_%"] = np.round(prob_risco * 100, 1)
    df_saida["classificacao_modelo"] = np.where(
        pred_classe == 1, "Baixo desempenho provável", "Desempenho satisfatório provável"
    )
    df_saida["nivel_risco"] = [classificar_risco(p, lim_alto, lim_medio) for p in prob_risco]
    df_saida["acao_sugerida"] = [sugerir_acao(r) for r in df_saida["nivel_risco"]]
    df_saida["criterio_usado"] = f"Risco estimado para FINTEST2 < {corte_usado}"
    df_saida = df_saida.sort_values(by="prob_baixo_desempenho", ascending=False)

    arq_saida.parent.mkdir(exist_ok=True)
    df_saida.to_csv(arq_saida, index=False, encoding="utf-8")

    print("=" * 80)
    print("RELATÓRIO DE RISCO GERADO")
    print("=" * 80)
    print(df_saida.to_string())
    print()
    print(f"Relatório salvo em: {arq_saida}")


if __name__ == "__main__":
    main()