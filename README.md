# Processamento Digital de Sinais — Trabalhos do semestre

**Aluno:** Edson Maciel de Barros Junior — 20260073383
**Disciplina:** Processamento Digital de Sinais — UFRN

Este projeto reúne os trabalhos **exatamente como foram entregues no SIGAA**. Nenhum código, relatório ou áudio foi alterado: os arquivos são cópias idênticas, byte a byte. Só foram acrescentados este README, o `main.py` (atalho para rodar os scripts) e a pasta `Enunciados/`.

| Pasta | Trabalho | Arquivos entregues |
|---|---|---|
| `1_TFTD/` | Transformada de Fourier de Tempo Discreto | `tftd.py`, relatório `202660073383.pdf`, figuras |
| `2_Convolucao_Igreja/` | Convolução da soma (igreja de Schellingwoude), em MATLAB | script `% =================================.txt`, figuras, `voz_original.wav`, `voz_com_reverberacao_igreja.wav` |
| `3_FIR_Parte1/` | FIR, Parte 1: especificação e cálculos | `20260073383.pdf` (manuscrito) |
| `3_FIR_Parte2/` | FIR, Parte 2: resposta ao impulso e em frequência (Colab) | `20260073383.pdf`, `20260073383.png`, `Simulação computacional do filtro FIR – Parte 2.pdf` |
| `3_FIR_Parte3/` | FIR, Parte 3: filtragem da voz | `filter_FIR.py`, `Proj_3.pdf`, áudios |
| `4_IIR/` | Filtro IIR Chebyshev II | `sim_4.py`, `sim_4.pdf`, áudios |
| `5_Overlap_Add/` | Convolução rápida por overlap-add | `projeto5.py`, `proj_5.pdf`, áudios, figuras |

Parâmetros dos filtros (Parâmetros 4): f1 = 5,2 kHz, f2 = 5,5 kHz, δ2 = 0,001, Δω = 0,04π rad e fs = 16 kHz.

## Como rodar

```bash
pip install numpy scipy matplotlib sounddevice
python main.py        # menu
python main.py 4      # roda direto o trabalho 4
```

O `main.py` só chama o script original de cada trabalho. As saídas vão para `execucoes/<pasta>/`, para não sobrescrever os arquivos entregues.

* **Trabalho 2:** foi feito em MATLAB. Rode o script no MATLAB, ajustando o caminho do `Church Schellingwoude.wav` na linha `impulse_path`.
* **FIR, Parte 2:** o código está no Colab. O link está no PDF da simulação.
* Os scripts dos trabalhos 3, 4 e 5 gravam a voz pelo microfone e abrem janelas de gráfico (TkAgg).
