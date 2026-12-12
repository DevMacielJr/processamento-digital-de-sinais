import numpy as np
from scipy.io import wavfile
from scipy.fft import fft, fftfreq, fftshift
import sounddevice as sd
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
from scipy.signal import freqz
from pathlib import Path

def pb(n, omega_c):
    if n == 0:
         return omega_c / np.pi
    return np.sinc(omega_c/np.pi * n) * omega_c/np.pi

PASTA_AUDIO = Path(__file__).resolve().parent / "audios"
PASTA_AUDIO.mkdir(parents=True, exist_ok=True)

def salvar_audio(nome, audio, fs):
    audio = np.asarray(audio, dtype=np.float64)
    amplitude = np.max(np.abs(audio))

    if amplitude > 0:
        audio = audio / amplitude

    audio_int16 = np.int16(np.clip(audio, -1, 1) * 32767)

    caminho = PASTA_AUDIO / nome
    wavfile.write(str(caminho), fs, audio_int16)

    print(f"Áudio salvo em: {caminho}")


def blackman(n, M):
    if not (0 <= n <= M):
        return 0
    return 0.42 - 0.5 * np.cos(2 * np.pi * n / M) + 0.08 * np.cos(4 * np.pi * n / M)

def delta(n):
    return 1 if n == 0 else 0

def design_fir_band_stop_blackman(fs, f1_ruido, f2_ruido, delta_w):
    # Aplica margens de segurança (15%)
    f1 = f1_ruido * 0.85
    f2 = f2_ruido * 1.15
    
    # Calcula a ordem do filtro (M) para Janela de Blackman
    delta_f = delta_w / (2 * np.pi)
    M = int(5.5 / delta_f) 
    M = M if M % 2 == 0 else M + 1 # Garante que M seja par

    # Calcula frequências normalizadas e de corte (em radianos)
    omega_1 = 2 * np.pi * (f1 / fs)
    omega_2 = 2 * np.pi * (f2 / fs)
    
    omega_c1 = omega_1 - 0.02 * np.pi
    omega_c2 = omega_2 + 0.02 * np.pi

    # Define a função do filtro ideal
    def filter_fir_ideal(n):
        if not (0 <= n <= M):
            return 0
        else:
            n_shifted = n - M / 2 # Centraliza o filtro em M/2
            
            # Rejeita-faixa: delta[n] - Passa-Baixa(omega_c2) + Passa-Baixa(omega_c1)
            h_ideal = delta(n_shifted) - pb(n_shifted, omega_c2) + pb(n_shifted, omega_c1)

            # Aplica a janela de Blackman
            return h_ideal * blackman(n, M)

    # Calcula todos os coeficientes (taps) do filtro
    vec_n = np.arange(0, M + 1, 1)
    vec_h = np.empty_like(vec_n, dtype=float)

    for i, n in enumerate(vec_n):
        vec_h[i] = filter_fir_ideal(n)

    print(f"Projeto do filtro Rejeita-Faixa concluído (M={M}).")
    return vec_h

def plotspec(x, Ts, f1_ruido, f2_ruido):
    N = len(x)
    if N == 0:
        print("o sinal x está vazio")
        return
    eps = np.finfo(float).eps
    t = Ts * np.arange(N)
    ssf = fftshift(fftfreq(N, d=Ts))
    fxs = fftshift(fft(x))
    mag_db = 20 * np.log10(np.abs(fxs) + eps)

    idx_f1 = np.argmin(np.abs(ssf - f1_ruido))
    idx_f2 = np.argmin(np.abs(ssf - f2_ruido))
    freq_real_f1 = ssf[idx_f1]; valor_real_f1 = mag_db[idx_f1]
    freq_real_f2 = ssf[idx_f2]; valor_real_f2 = mag_db[idx_f2]
    
    print("\nVerificação no Sinal")
    print(f"  Ponto mais próximo de {f1_ruido} Hz: {freq_real_f1:.2f} Hz (Pico: {valor_real_f1:.2f} dB)")
    print(f"  Ponto mais próximo de {f2_ruido} Hz: {freq_real_f2:.2f} Hz (Pico: {valor_real_f2:.2f} dB)")

    plt.figure(figsize=(10, 9))
    plt.subplot(3, 1, 1); plt.plot(t, x); plt.title('Sinal no Domínio do Tempo'); plt.xlabel('Tempo (segundos)'); plt.ylabel('Amplitude'); plt.grid(True)
    plt.subplot(3, 1, 2); plt.plot(ssf, np.abs(fxs)); plt.title('Espectro de Magnitude (Linear)'); plt.xlabel('Frequência (Hz)'); plt.ylabel('Magnitude ($|X(f)|$)'); plt.grid(True)
    plt.subplot(3, 1, 3); plt.plot(ssf, mag_db); plt.title('Espectro de Magnitude (em dB)'); plt.xlabel('Frequência (Hz)'); plt.ylabel(r'Magnitude ($20\log_{10}|X(f)|$)'); plt.grid(True)
    plt.tight_layout()
    plt.show()

def analyze_filter_response(filter_coeffs, fs, f1_ruido, f2_ruido):
    print("\nAnálise de Alta Resolução (freqz)")

    w, h = freqz(filter_coeffs, a=1, worN=8192, fs=fs)
    eps = np.finfo(float).eps
    mag_db = 20 * np.log10(np.abs(h) + eps)

    idx_f1 = np.argmin(np.abs(w - f1_ruido))
    idx_f2 = np.argmin(np.abs(w - f2_ruido))
    atten_f1 = mag_db[idx_f1]
    atten_f2 = mag_db[idx_f2]

    print(f"  Atenuação real no ruído 1 ({f1_ruido} Hz): {atten_f1:.2f} dB")
    print(f"  Atenuação real no ruído 2 ({f2_ruido} Hz): {atten_f2:.2f} dB")

    # Blackman projeta atenuação mínima ao redor de -60 dB
    if atten_f1 <= -60 and atten_f2 <= -60:
        print("O filtro atende à especificação de -60 dB da janela de Blackman.")
    else:
        print("O filtro NÃO atingiu a atenuação esperada.")

    plt.figure(figsize=(10, 5))
    plt.plot(w, mag_db)
    plt.axvline(f1_ruido, color='red', linestyle='--', label=f'Ruído 1 = {f1_ruido} Hz')
    plt.axvline(f2_ruido, color='green', linestyle='--', label=f'Ruído 2 = {f2_ruido} Hz')
    plt.title('Resposta de Frequência do Filtro Rejeita-Faixa (freqz)')
    plt.xlabel('Frequência (Hz)'); plt.ylabel('Magnitude (dB)')
    plt.legend(); plt.grid(True); plt.ylim(-120, 5)
    plt.xlim(f1_ruido - 2000, f2_ruido + 2000) 
    plt.show()


# FLUXO PRINCIPAL

sample_rate = 16000 
fs = sample_rate
ts = 1.0 / fs

print('Gravando por 5 segundos...')

record = sd.rec(
    5 * sample_rate,
    samplerate=sample_rate,
    channels=1,
    dtype='float32'
)

sd.wait()

record = record[:, 0]

print(f'Amplitude máxima gravada: {np.max(np.abs(record)):.6f}')

if np.all(record == 0):
    raise ValueError('O microfone não capturou nenhum sinal.')

print('Gravação concluída!')

# Inserindo ruído nas frequências do projeto
f1_ruido = 5.2e3
f2_ruido = 5.5e3
a1 = 0.1
a2 = 0.1
delta_w = 0.04 * np.pi

n = np.arange(len(record))
ts_discreto = n * ts
noise = a1 * np.cos(2 * np.pi * f1_ruido * ts_discreto) + a2 * np.cos(2 * np.pi * f2_ruido * ts_discreto)

record_noise = record + noise

print("Reproduzindo áudio COM ruído...")
sd.play(record_noise, sample_rate)
sd.wait()

max_val_record_noise = np.max(np.abs(record_noise))
if max_val_record_noise > 0:
    record_noise_saved = record_noise / max_val_record_noise
    record_noise_int16 = np.int16(record_noise_saved * 32767)
    wavfile.write('record_noise.wav', sample_rate, record_noise_int16)

# Criando e utilizando o filtro Rejeita-Faixa
vec_h = design_fir_band_stop_blackman(fs, f1_ruido, f2_ruido, delta_w)

analyze_filter_response(vec_h, fs, f1_ruido, f2_ruido)

print("Aplicando o filtro (convolução)...")
record_filtered = np.convolve(record_noise, vec_h, mode='same')
print("Filtragem concluída.")

print("Reproduzindo áudio FILTRADO...")
sd.play(record_filtered, sample_rate)
sd.wait()

max_val_record_filtered = np.max(np.abs(record_filtered))
if max_val_record_filtered > 0:
    record_filtered_saved = record_filtered / max_val_record_filtered
    record_filtered_int16 = np.int16(record_filtered_saved * 32767)
    wavfile.write('record_filtered.wav', sample_rate, record_filtered_int16)

# Analisar os Resultados
print("\nPlotando sinal COM ruído...")
plotspec(record_noise, ts, f1_ruido, f2_ruido)

print("Plotando sinal FILTRADO...")
plotspec(record_filtered, ts, f1_ruido, f2_ruido)

#Salvar audio
salvar_audio("01_original.wav", record, sample_rate)
salvar_audio("02_com_ruido.wav", record_noise, sample_rate)
salvar_audio("03_filtrado.wav", record_filtered, sample_rate)