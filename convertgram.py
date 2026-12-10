#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image
import librosa
import soundfile as sf

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# Nome e versão do programa
#==========================
nome_prog = "convertgram"
ver = "1.0"

# Configurações padrão de processamento
#======================================
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_FFT_SIZE = 1024
DEFAULT_HOP_DIVISOR = 4
DEFAULT_WINDOW = "hann"
DEFAULT_DB_MIN = -60.0
DEFAULT_DB_MAX = 0.0
DEFAULT_GRIFFINLIM_ITERS = 60
DEFAULT_NORMALIZE_LEVEL = 0.98

# Converte uma imagem em áudio por meio do algoritmo Griffin-Lim
#==============================================================
def image_to_audio(
    img_path: str,
    output_wav: Optional[str] = None,
    *,
    width: int = 800,
    fft_size: int = DEFAULT_FFT_SIZE,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    db_min: float = DEFAULT_DB_MIN,
    db_max: float = DEFAULT_DB_MAX,
    griffinlim_iters: int = DEFAULT_GRIFFINLIM_ITERS,
    window: str = DEFAULT_WINDOW,
    normalize_peak: float = DEFAULT_NORMALIZE_LEVEL,
    create_spectrogram: bool = False,
    spectrogram_path: Optional[str] = None,
) -> Union[str, Tuple[str, str]]:

    # Verifica a existência do arquivo de imagem
    #===========================================
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    # Prepara a imagem e converte os pixels em magnitudes de frequência
    #==================================================================
    hop_length = fft_size // DEFAULT_HOP_DIVISOR

    imagem = Image.open(img_path).convert("L")
    altura_alvo = fft_size // 2 + 1
    imagem = imagem.resize((width, altura_alvo), resample=Image.BICUBIC)
    dados_imagem = np.flipud(np.array(imagem).astype(np.float32))

    magnitude_db = db_min + (db_max - db_min) * (dados_imagem / 255.0)
    magnitude = 10 ** (magnitude_db / 20.0)

    # Reconstrói o sinal de áudio a partir das magnitudes
    #====================================================
    audio = librosa.griffinlim(
        S=magnitude,
        n_iter=griffinlim_iters,
        hop_length=hop_length,
        win_length=fft_size,
        window=window,
        center=True,
    )

    # Normaliza o pico do áudio antes de salvar o arquivo
    #====================================================
    pico = np.max(np.abs(audio))
    if pico > 0:
        audio = audio / pico * normalize_peak

    # Define o nome do arquivo WAV quando não informado
    #==================================================
    if output_wav is None:
        nome_base = os.path.splitext(os.path.basename(img_path))[0]
        output_wav = nome_base + ".wav"

    sf.write(output_wav, audio, sample_rate)

    espectrograma_saida = None

    # Gera uma representação visual das frequências utilizadas na conversão
    #======================================================================
    if create_spectrogram:
        if plt is None:
            raise RuntimeError("matplotlib is required for spectrogram generation")

        if spectrogram_path is None:
            nome_base = os.path.splitext(output_wav)[0]
            spectrogram_path = nome_base + "_spectrogram.png"

        duracao = magnitude.shape[1] * hop_length / sample_rate

        fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
        im = ax.imshow(
            magnitude_db,
            origin="lower",
            aspect="auto",
            cmap="magma",
            extent=(0, duracao, 0, sample_rate / 2),
            vmin=db_min,
            vmax=db_max,
        )
        ax.set_title("Spectrogram (dB)")
        cbar = fig.colorbar(im, ax=ax, pad=0.01)
        cbar.set_label("dB")
        fig.savefig(spectrogram_path, dpi=150)
        plt.close(fig)

        espectrograma_saida = spectrogram_path

    # Retorna os caminhos dos arquivos gerados
    #=========================================
    if create_spectrogram:
        return output_wav, espectrograma_saida

    return output_wav
    
# Executa a conversão e apresenta os arquivos gerados
#====================================================
def processar_imagem(entrada_imagem, saida_audio, gerar_espectrograma=False):
    if gerar_espectrograma:
        caminho_audio, caminho_espectrograma = image_to_audio(
            entrada_imagem,
            saida_audio,
            create_spectrogram=True
        )
        print(f"Audio saved to: {caminho_audio}")
        print(f"Spectrogram saved to: {caminho_espectrograma}\n")
    else:
        caminho_audio = image_to_audio(entrada_imagem, saida_audio)
        print(f"Audio saved to: {caminho_audio}\n")

# Menu interativo
#===========================
def main():
    while True:
        print("============================")
        print(f"{nome_prog} v{ver}           [Ctrl+C] Sair")
        print("============================")
        print("1 - Converter imagem em áudio")
        print("2 - Converter imagem em áudio + espectrograma")

        opcao = input("Opção: ").strip()

        if opcao not in ("1", "2"):
            print("Opção inválida.\n")
            continue

        # Solicita os arquivos necessários para a conversão
        #==================================================
        entrada_imagem = input("Imagem de entrada: ").strip()
        saida_audio = input("Arquivo WAV de saída: ").strip()

        if not saida_audio:
            saida_audio = None

        # Executa a conversão conforme a opção selecionada
        #=================================================
        processar_imagem(
            entrada_imagem,
            saida_audio,
            gerar_espectrograma=(opcao == "2")
        )

# Fluxo principal e execução por argumentos
#==========================================
if __name__ == "__main__":
    try:
        if len(sys.argv) >= 3:
            entrada_imagem = sys.argv[1]
            saida_audio = sys.argv[2]
            gerar_espectrograma = "--spectrogram" in sys.argv

            processar_imagem(entrada_imagem, saida_audio, gerar_espectrograma)

        elif len(sys.argv) == 1:
            main()

        else:
            print("Usage: python convertgram.py targetimg.png output.wav")
            sys.exit(1)

    # Trata o encerramento pelo teclado
    #==================================
    except KeyboardInterrupt:
        print(f"\nObrigado por usar o {nome_prog} v{ver}!")
