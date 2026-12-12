import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.io import wavfile


## REPRODUZINDO AS FUNÇÕES IMPLEMENTADAS NO TRABALHO 3


def pb(n, omega_c):
    if n == 0:
         return omega_c / np.pi
    return np.sinc(omega_c/np.pi * n) * omega_c/np.pi

def blackman(n, M):
    if not (0 <= n <= M):
        return 0
    return 0.42 - 0.5 * np.cos(2 * np.pi * n / M) + 0.08 * np.cos(4 * np.pi * n / M)

def delta(n):
    return 1 if n == 0 else 0

def design_fir_band_stop_blackman(fs, f1_ruido, f2_ruido, delta_w):
    # Utilizando as frequências exatas do ruído (sem a margem de 15%)
    f1 = f1_ruido
    f2 = f2_ruido
    
    # Define a ordem do filtro (M) utilizando a Janela de Blackman
    delta_f = delta_w / (2 * np.pi)
    M = int(5.5 / delta_f) 
    M = M if M % 2 == 0 else M + 1 # Assegura que o valor de M seja um número par

    # Obtém as frequências de corte e normalizadas (em rad/s)
    omega_1 = 2 * np.pi * (f1 / fs)
    omega_2 = 2 * np.pi * (f2 / fs)
    
    # O deslocamento da banda de transição já garante o ruído na banda de rejeição
    omega_c1 = omega_1 - 0.02 * np.pi
    omega_c2 = omega_2 + 0.02 * np.pi

    # Especificação da função para o filtro ideal
    def filter_fir_ideal(n):
        if not (0 <= n <= M):
            return 0
        else:
            n_shifted = n - M / 2 # Posiciona o centro do filtro em M/2
            
            # Filtro rejeita-faixa: delta[n] - Passa-Baixa(omega_c2) + Passa-Baixa(omega_c1)
            h_ideal = delta(n_shifted) - pb(n_shifted, omega_c2) + pb(n_shifted, omega_c1)

            # Multiplica pela janela de Blackman
            return h_ideal * blackman(n, M)

    # Determina os coeficientes do filtro (taps)
    vec_n = np.arange(0, M + 1, 1)
    vec_h = np.empty_like(vec_n, dtype=float)

    for i, n in enumerate(vec_n):
        vec_h[i] = filter_fir_ideal(n)

    print(f"Projeto do filtro Rejeita-Faixa concluído (M={M}).")
    return vec_h


# INÍCIO DAS IMPLEMENTAÇÕES DO TRABALHO 5

def overlap_add_convolution(sinal_entrada, resp_impulso, tamanho_fft):
    ordem_filtro = len(resp_impulso)
    comprimento_segmento = tamanho_fft - ordem_filtro + 1

    resposta_freq = np.fft.fft(resp_impulso, tamanho_fft)

    total_saida = len(sinal_entrada) + len(resp_impulso) - 1  # comprimento total do sinal resultante
    saida = np.zeros(total_saida)

    qtd_blocos = int(np.ceil(len(sinal_entrada) / comprimento_segmento))  # número de blocos com comprimento L

    for idx in range(qtd_blocos):
        inicio = idx * comprimento_segmento
        fim = min(inicio + comprimento_segmento, len(sinal_entrada))  # evita que o índice final ultrapasse o vetor x

        segmento = sinal_entrada[inicio:fim]

        segmento_preenchido = np.zeros(tamanho_fft)
        segmento_preenchido[:len(segmento)] = segmento  # insere x_block em x_padded, mantendo o restante zerado

        espectro_segmento = np.fft.fft(segmento_preenchido)

        produto_freq = espectro_segmento * resposta_freq  # realiza a convolução no domínio da frequência

        bloco_temporal = np.fft.ifft(produto_freq)

        limite_saida = min(inicio + tamanho_fft, total_saida)  # limite para não exceder o comprimento de y
        qtd_amostras = limite_saida - inicio

        saida[inicio:limite_saida] += np.real(bloco_temporal[:qtd_amostras])  # acumula os blocos na saída

    return saida


def simulation_1():
    print("Simulação 1:")
    pontos_fft = 512 # pontos da transformada (FFT)
    num_amostras_filtro = 150   # quantidade de amostras do filtro
    tam_bloco = pontos_fft - num_amostras_filtro + 1  # comprimento do bloco de dados

    tam_entrada = int(15.3 * tam_bloco)  # comprimento do vetor de entrada
    sinal_aleatorio = np.random.randn(tam_entrada)  # gera sinal de entrada com valores aleatórios

    impulso_aleatorio = np.random.randn(num_amostras_filtro)  # resposta ao impulso aleatória

    saida_ola = overlap_add_convolution(sinal_aleatorio, impulso_aleatorio, pontos_fft)  # resultado do método overlap-add

    saida_referencia = np.convolve(sinal_aleatorio, impulso_aleatorio, mode='full')  # resultado da convolução temporal direta

    plt.figure(figsize=(12, 15))

    TOTAL_GRAFICOS = 6

    plt.subplot(TOTAL_GRAFICOS, 1, 1)
    plt.plot(sinal_aleatorio)
    plt.title('Sinal de entrada aleatório $x[n]$')
    plt.xlabel('$n$')
    plt.ylabel('$x[n]$')
    plt.grid(True)

    plt.subplot(TOTAL_GRAFICOS, 1, 2)
    plt.stem(impulso_aleatorio)
    plt.title('Resposta ao impulso do filtro aleatório $h[n]$')
    plt.xlabel('$n$')
    plt.ylabel('$h[n]$')
    plt.grid(True)

    plt.subplot(TOTAL_GRAFICOS, 1, 3)
    espectro_filtro = np.fft.fft(impulso_aleatorio, 512)
    eixo_frequencias = np.fft.fftfreq(512)
    plt.plot(eixo_frequencias, 20 * np.log10(np.abs(espectro_filtro)))
    plt.title('Resposta em frequência do filtro aleatório')
    plt.ylabel('$H[w]$')
    plt.xlabel('$w$')
    plt.grid(True)

    plt.subplot(TOTAL_GRAFICOS, 1, 4)
    plt.plot(saida_ola)
    plt.title('Saída com overlap-add $y[n]$')
    plt.xlabel('$n$')
    plt.ylabel('$y[n]$')
    plt.grid(True)

    plt.subplot(TOTAL_GRAFICOS, 1, 5)
    plt.plot(saida_referencia)
    plt.title('Saída com convolução no tempo $y[n]=x[n]*h[n]$')
    plt.xlabel('$n$')
    plt.ylabel('$y[n]$')
    plt.grid(True)

    residuos = 1 - saida_ola / saida_referencia

    plt.subplot(TOTAL_GRAFICOS, 1, 6)
    plt.plot(residuos)
    plt.title('Resíduos de resposta')
    plt.xlabel('$n$')
    plt.ylabel('$1-y_{oa}[n]/y_{ref}[n]$')
    plt.yscale('log')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('simulacao1_resultados.png')
    #plt.show()
    print("Resultados da Simulação 1 salvos em simulacao1_resultados.png")


def simulation_2():
    print("Simulação 2:")

    taxa_amostragem = 16000
    duracao_seg = 10 # duração em segundos

    # etapa de gravação do áudio
    print(f"Gravando {duracao_seg} segundos de áudio...")

    gravacao = sd.rec(int(duracao_seg * taxa_amostragem), samplerate=taxa_amostragem, channels=1)[:, 0]
    sd.wait()
    print("Gravação concluída.")

    # normalização do sinal
    pico_amplitude = np.max(np.abs(gravacao))
    if pico_amplitude > 0:
        gravacao = gravacao / pico_amplitude

    wavfile.write('record_original.wav', taxa_amostragem, np.int16(gravacao * 32767))

    # inserindo ruído no sinal
    freq_amost = taxa_amostragem
    periodo_amost = 1.0 / freq_amost
    indices = np.arange(len(gravacao))
    instantes_tempo = indices * periodo_amost

    freq_ruido_1 = 5.2e3
    freq_ruido_2 = 5.5e3
    amp_ruido_1 = 0.1
    amp_ruido_2 = 0.1

    ruido = amp_ruido_1 * np.cos(2 * np.pi * freq_ruido_1 * instantes_tempo) + amp_ruido_2 * np.cos(2 * np.pi * freq_ruido_2 * instantes_tempo)
    gravacao_ruidosa = gravacao + ruido

    # normalização do sinal com ruído
    pico_ruidoso = np.max(np.abs(gravacao_ruidosa))
    if pico_ruidoso > 0:
        gravacao_ruidosa_norm = gravacao_ruidosa / pico_ruidoso
        wavfile.write('record_noise.wav', taxa_amostragem, np.int16(gravacao_ruidosa_norm * 32767))

    # síntese do filtro rejeita-faixa
    largura_transicao = 0.04 * np.pi
    coef_filtro = design_fir_band_stop_blackman(freq_amost, freq_ruido_1, freq_ruido_2, largura_transicao)

    # aplicação do filtro usando Overlap-Add
    pontos_fft = 512
    gravacao_filtrada = overlap_add_convolution(gravacao_ruidosa, coef_filtro, pontos_fft)

    # normalização após filtragem
    pico_filtrado = np.max(np.abs(gravacao_filtrada))
    if pico_filtrado > 0:
        gravacao_filtrada_norm = gravacao_filtrada / pico_filtrado
        wavfile.write('record_filtered.wav', taxa_amostragem, np.int16(gravacao_filtrada_norm * 32767))

    plt.figure(figsize=(12, 8))

    # visualização no domínio do tempo
    plt.subplot(3, 1, 1)
    plt.plot(instantes_tempo, gravacao_ruidosa, label='Sinal com Ruído', alpha=0.7)
    plt.plot(instantes_tempo, gravacao_filtrada[:len(gravacao)], label='Sinal Filtrado', alpha=0.7)
    plt.title('Comparação no domínio do tempo')
    plt.legend()
    plt.grid(True)

    # espectro do sinal ruidoso
    plt.subplot(3, 1, 2)
    eixo_freq = np.fft.rfftfreq(len(gravacao_ruidosa), d=periodo_amost)
    espectro_ruidoso = np.fft.rfft(gravacao_ruidosa)
    plt.plot(eixo_freq, 20*np.log10(np.abs(espectro_ruidoso) + 1e-12))
    plt.title('Espectro do sinal com ruído')
    plt.grid(True)

    # espectro de frequências do sinal filtrado
    plt.subplot(3, 1, 3)
    espectro_filtrado = np.fft.rfft(gravacao_filtrada[:len(gravacao_ruidosa)])
    plt.plot(eixo_freq, 20*np.log10(np.abs(espectro_filtrado) + 1e-12))
    plt.title('Espectro do sinal filtrado')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('simulacao2_resultados.png')
    #plt.show()
    print("Resultados da Simulação 2 salvos em simulacao2_resultados.png")

simulation_1()
simulation_2()