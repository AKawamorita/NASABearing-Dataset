# Gerenciamento de Arquivos

Gerencia a leitura dos arquivos brutos do dataset IMS.

🌐Dataset: (https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset).<br>

Os arquivos do dataset é um arquivo .zip, descompactar em data/raw a estrutura das pastas deve ficar desta maneira.<br>

## 🧾 Estrutura de pastas <br>
bearing-rul-project/<br>
├── data/
│   ├── raw/          # dataset original (não versionado)<br>
│   └── processed/    # dados tratados gerados localmente<br>
├── notebooks/<br>
├── src/<br>
<br>
data/<br>
├── raw/<br>
│   ├── 1st_test/    # dados do 1º sensor<br>
│   └── 2nd_test/    # dados do 2º sensor<br>
│   └── 4th_test/    # dados do 3º sensor<br>


As pastas definem o nome dos sensores, com excecao do 1º sensor (que tem 8 colunas) todos tem 4 colunas
Sao arquivos TXTs com a notacao de tempo descrita no arquivo (AAAA.MM.DD.hh.mm.ss), exemplo (2004.04.18.01.32.55)
A extracao leva em conta estas caracteristicas, criando novas colunas de dados (estatisticos, de tempo etc), necessário
para analise e criação do modelo.

---

## 📥 Gerenciamento de Arquivos
Gerencia a leitura dos arquivos brutos do dataset IMS.

::: src.loaders.text_loader.TextLoader