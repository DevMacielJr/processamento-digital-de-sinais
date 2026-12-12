import numpy as np
from scipy.io import wavfile
from scipy.fft import fft, fftfreq, fftshift
import sounddevice as sd
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
from scipy.signal import freqz
from scipy.signal import filtfilt
from scipy.signal import iirdesign


def cheby2_filter(fs, f1_ruido, f2_ruido, delta_w, gstop_db):
    delta_f = delta_w * fs / (2 * np.pi)

    # especificações de frequência
    ws = [f1_ruido, f2_ruido]
    wp = [f1_ruido - delta_f, f2_ruido + delta_f]

    # atenuação da banda de passagem
    gpass_db = 1.0

    print(f"\nProjetando filtro IIR Chebyshev II:")
    print(f"  fs = {fs} Hz")
    print(f"  Banda de passagem (wp) = {wp} Hz")
    print(f"  Banda de rejeição (ws) = {ws} Hz")
    print(f"  Atenuação mínima (gstop) = {gstop_db} dB")

    # função de projeto IIR
    b, a = iirdesign(wp=wp,
                     ws=ws,
                     gpass=gpass_db,
                     gstop=gstop_db,
                     analog=False,
                     ftype='cheby2',
                     output='ba',
                     fs=fs)

    print(f"Projeto IIR concluído. Ordem do filtro: {len(b)-1}")
    return b, a


def plot(x, Ts, f1, f2):
    N = len(x)
    if N == 0:
        print("o sinal x está vazio")
        return
    eps = np.finfo(float).eps
    t = Ts * np.arange(N)
    ssf = fftshift(fftfreq(N, d=Ts))
    fxs = fftshift(fft(x))
    mag_db = 20 * np.log10(np.abs(fxs) + eps)

    idx_f1 = np.argmin(np.abs(ssf - f1))
    idx_f2 = np.argmin(np.abs(ssf - f2))
    freq_real_f1 = ssf[idx_f1]; valor_real_f1 = mag_db[idx_f1]
    freq_real_f2 = ssf[idx_f2]; valor_real_f2 = mag_db[idx_f2]
    
    print("\n Verificação no Sinal")
    print(f"  Ponto mais próximo de {f1} Hz: {freq_real_f1:.2f} Hz (Pico: {valor_real_f1:.2f} dB)")
    print(f"  Ponto mais próximo de {f2} Hz: {freq_real_f2:.2f} Hz (Pico: {valor_real_f2:.2f} dB)")

    plt.figure(figsize=(10, 9))
    plt.subplot(3, 1, 1); plt.plot(t, x); plt.title('Sinal no Domínio do Tempo'); plt.xlabel('Tempo (segundos)'); plt.ylabel('Amplitude'); plt.grid(True)
    plt.subplot(3, 1, 2); plt.plot(ssf, np.abs(fxs)); plt.title('Espectro de Magnitude (Linear)'); plt.xlabel('Frequência (Hz)'); plt.ylabel('Magnitude ($|X(f)|$)'); plt.grid(True)
    plt.subplot(3, 1, 3); plt.plot(ssf, mag_db); plt.title('Espectro de Magnitude (em dB)'); plt.xlabel('Frequência (Hz)'); plt.ylabel(r'Magnitude ($20\log_{10}|X(f)|$)'); plt.grid(True)
    plt.tight_layout()
    plt.show()


def analyze_iir_response(b, a, fs, f1, f2, gstop):

    # Calcula a resposta
    w, h = freqz(b, a=a, worN=8192, fs=fs)

    eps = np.finfo(float).eps
    mag_db = 20 * np.log10(np.abs(h) + eps)

    # Encontra a atenuação exata
    idx_f1 = np.argmin(np.abs(w - f1))
    idx_f2 = np.argmin(np.abs(w - f2))
    atten_f1 = mag_db[idx_f1]
    atten_f2 = mag_db[idx_f2]

    print(f"Atenuação real em f1 ({f1} Hz): {atten_f1:.2f} dB")
    print(f"Atenuação real em f2 ({f2} Hz): {atten_f2:.2f} dB")

    # Validação contra a especificação de -60 dB
    if atten_f1 <= -gstop and atten_f2 <= -gstop:
        print(f"O filtro atende à especificação de -{gstop} dB.")
    else:
        print(f"O filtro NÃO atende à especificação de -{gstop} dB.")

    # 3. Plota o gráfico
    plt.figure(figsize=(10, 5))
    plt.plot(w, mag_db)
    plt.axvline(f1, color='red', linestyle='--', label=f'f1 = {f1} Hz')
    plt.axvline(f2, color='green', linestyle='--', label=f'f2 = {f2} Hz')
    plt.title('Resposta de Frequência de Alta Resolução (IIR)')
    plt.xlabel('Frequência (Hz)'); plt.ylabel('Magnitude (dB)')
    plt.legend(); plt.grid(True)
    plt.ylim(-100, 5) 
    plt.xlim(f1 - 1000, f2 + 1000)
    plt.show()


# FLUXO PRINCIPAL

sample_rate = 16000 

# Gravando Áudio
print('Recording...')
record = sd.rec(5 * sample_rate, samplerate=sample_rate, channels=1)[:, 0]
sd.wait()
print('Done.')

# Normaliza audio (evita divisão por zero)
max_val_record = np.max(np.abs(record))
if max_val_record > 0:
    record_normalized = record / max_val_record
else:
    record_normalized = record

record_int16 = np.int16(record_normalized * 32767)
wavfile.write('record_saved.wav', sample_rate, record_int16)

# Configurações do Parâmetro 4
fs = sample_rate
ts = 1.0 / fs
n = np.arange(len(record))
ts_discreto = n * ts

f1 = 5.2e3
f2 = 5.5e3
a1 = 0.1
a2 = 0.1
delta_w = 0.04 * np.pi
gstop = 60.0 # Atenuação necessária para delta_2 = 0.001

# Inserindo ruído
noise = a1 * np.cos(2 * np.pi * f1 * ts_discreto) + a2 * np.cos(2 * np.pi * f2 * ts_discreto)
record_noise = record + noise

print("\nReproduzindo áudio COM ruído...")
sd.play(record_noise, sample_rate)
sd.wait()

max_val_record_noise = np.max(np.abs(record_noise))
if max_val_record_noise > 0:
    record_noise_normalized = record_noise / max_val_record_noise
else:
    record_noise_normalized = record_noise

record_noise_int16 = np.int16(record_noise_normalized * 32767)
wavfile.write('record_noise.wav', sample_rate, record_noise_int16)

# Criando e utilizando o filtro
b, a = cheby2_filter(fs, f1, f2, delta_w, gstop)

analyze_iir_response(b, a, fs, f1, f2, gstop)

print("\nAplicando o filtro (filtfilt)...")
record_filtered = filtfilt(b, a, record_noise_normalized)
print("Filtragem concluída.")

print("\nReproduzindo áudio FILTRADO...")
sd.play(record_filtered, sample_rate)
sd.wait()

max_val_record_filtered = np.max(np.abs(record_filtered))
if max_val_record_filtered > 0:
    record_filtered_normalized = record_filtered / max_val_record_filtered
else:
    record_filtered_normalized = record_filtered

record_filtered_int16 = np.int16(record_filtered_normalized * 32767)
wavfile.write('record_filtered.wav', sample_rate, record_filtered_int16)

# Analisar os Resultados
print("\nPlotando sinal COM ruído...")
plot(record_noise, ts, f1, f2)

print("\nPlotando sinal FILTRADO...")
plot(record_filtered, ts, f1, f2)