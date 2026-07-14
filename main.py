import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from skimage.metrics import structural_similarity as ssim

# funcao q calcula o ncc entre as duas imagens
def calcula_ncc(img1, img2):
    # converte pra float pra nao dar erro na conta
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    
    # pega as medias
    media1 = np.mean(img1)
    media2 = np.mean(img2)
    
    # faz a conta do ncc (parte de cima e de baixo da fracao)
    cima = np.sum((img1 - media1) * (img2 - media2))
    baixo = np.sqrt(np.sum((img1 - media1)**2) * np.sum((img2 - media2)**2))
    
    if baixo == 0:
        return 0.0
    return cima / baixo

def principal():
    pasta_entrada = 'input'
    pasta_saida = 'output'
    
    # cria a pasta de saida se nao existir
    if not os.path.exists(pasta_saida):
        os.makedirs(pasta_saida)
        
    # pega as imagens da pasta
    caminhos_imagens = glob.glob(os.path.join(pasta_entrada, '*.[jp][pn]*[g]')) 
    
    if len(caminhos_imagens) == 0:
        print("vish, nao achou nenhuma imagem na pasta input!")
        return

    # dicionario pra guardar os resultados q vao pro grafico
    resultados = {
        'Filtro Gaussiano': {'ssim': [], 'ncc': []},
        'Threshold Adaptativo': {'ssim': [], 'ncc': []},
        'Bordas de Canny': {'ssim': [], 'ncc': []},
        'Filtro Morfologico': {'ssim': [], 'ncc': []},
        'Filtro Sobel': {'ssim': [], 'ncc': []},
    }
    
    for caminho in caminhos_imagens:
        nome_arquivo = os.path.basename(caminho)
        nome, extensao = os.path.splitext(nome_arquivo)
        
        print(f"processando a imagem {nome_arquivo}...")
        
        # le a imagem em preto e branco (tons de cinza)
        img_pb = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
        if img_pb is None:
            print("erro ao ler a imagem!")
            continue
            
        # aplicando os filtros do artigo
        
        # 1) Gaussiano
        img_gaussiana = cv2.GaussianBlur(img_pb, (5, 5), 0)
        
        # 2) Threshold
        img_adapt = cv2.adaptiveThreshold(img_pb, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
                                             cv2.THRESH_BINARY, 11, 2)
                                             
        # 3) Canny
        img_canny = cv2.Canny(img_gaussiana, 100, 200) 
        
        # 4) Morfologia (alarga dps encolhe)
        kernelzinho = np.ones((3,3), np.uint8)
        img_dilatada = cv2.dilate(img_pb, kernelzinho, iterations=1)
        img_morf = cv2.erode(img_dilatada, kernelzinho, iterations=1) 
        
        # 5) Sobel (acha os contornos x e y)
        sobel_x = cv2.Sobel(img_pb, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(img_pb, cv2.CV_64F, 0, 1, ksize=3)
        img_sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        # arruma os valores pra 0-255 pra poder salvar certinho
        img_sobel = cv2.normalize(img_sobel, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # guarda tudo numa lista/dicionario pra facilitar
        filtros_aplicados = {
            'Filtro Gaussiano': img_gaussiana,
            'Threshold Adaptativo': img_adapt,
            'Bordas de Canny': img_canny,
            'Filtro Morfologico': img_morf,
            'Filtro Sobel': img_sobel
        }
        
        # salva as imagens e calcula ssim e ncc
        for nome_filtro, imagem_filtrada in filtros_aplicados.items():
            # salva a imagem
            nome_salvar = f"{nome}_{nome_filtro.replace(' ', '_').lower()}{extensao}"
            cv2.imwrite(os.path.join(pasta_saida, nome_salvar), imagem_filtrada)
            
            # calcula as metricas
            valor_ssim = ssim(img_pb, imagem_filtrada, data_range=255)
            valor_ncc = calcula_ncc(img_pb, imagem_filtrada)
            
            # guarda pro grafico
            resultados[nome_filtro]['ssim'].append(valor_ssim)
            resultados[nome_filtro]['ncc'].append(valor_ncc)
            
            print(f" -> {nome_filtro} gerado! SSIM: {valor_ssim:.4f} e NCC: {valor_ncc:.4f}")

    # Montar o grafico scatter no final
    print("\nmontando o grafico...")
    plt.figure(figsize=(10, 6))
    
    cores = ['blue', 'orange', 'green', 'red', 'purple']
    marcadores = ['o', 's', '^', 'D', 'v']
    
    for i, (nome_filtro, metricas) in enumerate(resultados.items()):
        if metricas['ssim'] and metricas['ncc']:
            plt.scatter(metricas['ssim'], metricas['ncc'], 
                        c=cores[i], marker=marcadores[i], label=nome_filtro, alpha=0.7)
            
    plt.xlabel('SSIM (Similaridade)')
    plt.ylabel('NCC (Correlacao Cruzada)')
    plt.title('Metricas SSIM x NCC dos Filtros (Trabalho IPI)')
    plt.legend()
    plt.grid(True)
    
    # salva o grafico
    caminho_grafico = os.path.join(pasta_saida, 'scatter_plot.png')
    plt.savefig(caminho_grafico)
    print(f"pronto! grafico salvo em {caminho_grafico}")

# roda o script
if __name__ == "__main__":
    principal()
