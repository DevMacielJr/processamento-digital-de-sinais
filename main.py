"""Atalho para rodar os trabalhos de PDS exatamente como foram entregues no SIGAA.

Aluno: Edson Maciel de Barros Junior - 20260073383

Este arquivo NÃO altera nenhum código. Ele apenas executa o script original de cada
trabalho. As saídas (figuras e .wav) vão para a pasta execucoes/<trabalho>/, para não
sobrescrever os arquivos entregues.

Uso:
    python main.py        # menu
    python main.py 3      # roda o trabalho 3 (Parte 3 do FIR)
"""

import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

TRABALHOS = {
    "1": ("TFTD", "1_TFTD/tftd.py"),
    "2": ("Convolução da soma (MATLAB)", None),
    "3": ("Filtro FIR - Parte 3 (voz)", "3_FIR_Parte3/filter_FIR.py"),
    "4": ("Filtro IIR Chebyshev II", "4_IIR/sim_4.py"),
    "5": ("Overlap-add", "5_Overlap_Add/projeto5.py"),
}

AVISOS = {
    "2": "O trabalho 2 foi entregue em MATLAB. Abra o arquivo\n"
         "  2_Convolucao_Igreja/% =================================.txt\n"
         "no MATLAB (salvo como .m) e ajuste o caminho do 'Church Schellingwoude.wav'.",
}


def main():
    if len(sys.argv) > 1:
        escolha = sys.argv[1]
    else:
        print("\n=== PDS - Edson Maciel de Barros Junior ===")
        for k, (nome, _) in TRABALHOS.items():
            print(f"  {k}) {nome}")
        print("  (Partes 1 e 2 do FIR: ver os PDFs em 3_FIR_Parte1 e 3_FIR_Parte2 / link do Colab)")
        escolha = input("Escolha: ").strip()

    if escolha not in TRABALHOS:
        sys.exit("Opção inválida.")
    if escolha in AVISOS:
        print(AVISOS[escolha])
        return

    nome, script = TRABALHOS[escolha]
    saida = RAIZ / "execucoes" / Path(script).parent.name
    saida.mkdir(parents=True, exist_ok=True)
    print(f"Rodando {script} (saídas em {saida.relative_to(RAIZ)})\n")
    subprocess.run([sys.executable, str(RAIZ / script)], cwd=saida, check=False)


if __name__ == "__main__":
    main()
