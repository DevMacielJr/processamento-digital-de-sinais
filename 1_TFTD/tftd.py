"""

Aluno: Edson Maciel de Barros Junior - 20260073383
Transformada de Fourier de Tempo Discreto (TFTD) - Estimativa em Python
Disciplina: Processamento Digital de Sinais - UFRN
Sinal analisado: x[n] = (0.9 * exp(j*pi/3))^n , 0 <= n <= 10

    function [X] = dtft(x,n,k)
    % X = valores da TFTD calculados em M pontos de frequências
    % x = sequência de duração finita sobre n
    % n = vetor de índices de tempo
    % k = vetor de índices de frequência

"""

import numpy as np
import matplotlib.pyplot as plt

def dtft(x, n, k, M=None):

    n = np.array(n).reshape(-1, 1)
    k = np.array(k).reshape(1, -1)
    if M is None:
        M = k.shape[1]

    X = np.array(x) @ np.exp(-1j * np.pi / M * (n @ k))
    return X

# ---------------------------------------------------------------
# 1) Definimos o sinal de x[n] = (0.9*exp(j*pi/3))^n, 0 <= n <= 10
# ---------------------------------------------------------------
n = np.arange(0, 11)
x = (0.9 * np.exp(1j * np.pi / 3)) ** n

# ---------------------------------------------------------------
# 2) Cálculamos o TFTD entre 0 e pi
# ---------------------------------------------------------------
k = np.arange(0, 501)
w = np.pi * k / 500
X = dtft(x, n, k, M=500)

fig1, axs = plt.subplots(2, 1, figsize=(8, 6))

axs[0].plot(w / np.pi, np.abs(X))
axs[0].set_xlabel('frequência (× π rad)')
axs[0].set_ylabel('|X(e^{jω})|')
axs[0].set_title('Magnitude da TFTD (0 a π)')
axs[0].grid(True)

axs[1].plot(w / np.pi, np.angle(X))
axs[1].set_xlabel('frequência (× π rad)')
axs[1].set_ylabel('fase (rad)')
axs[1].set_title('Fase da TFTD (0 a π)')
axs[1].grid(True)

fig1.tight_layout()
fig1.savefig('tftd_magnitude_fase.png', dpi=150)

# ---------------------------------------------------------------
# 3) Por fim, investigamos a periodicidade
# ---------------------------------------------------------------
k2 = np.arange(-1000, 1001)
w2 = np.pi * k2 / 500
X2 = dtft(x, n, k2, M=500)  

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(w2 / np.pi, np.abs(X2))
ax2.set_xlabel('frequência (× π rad)')
ax2.set_ylabel('|X(e^{jω})|')
ax2.set_title('Verificação da periodicidade da TFTD (período 2π)')
ax2.grid(True)

fig2.tight_layout()
fig2.savefig('tftd_periodicidade.png', dpi=150)

print("Gráficos salvos com sucesso.")
print("Pico de magnitude esperado próximo de w/pi =", round(1/3, 3), "(ou seja, w = pi/3)")

plt.show()