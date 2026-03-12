Previsão de Evasão Acadêmica
Este projeto utiliza Python e aprendizado de máquina para prever a probabilidade de evasão escolar com base em indicadores discentes.

Objetivo
O sistema foi desenvolvido para classificar alunos entre as categorias "Concluiu" ou "Evadiu", servindo como ferramenta de suporte analítico para instituições de ensino.

Dataset
Os dados compreendem 1000 registros com variáveis de natureza acadêmica (notas, bolsas), socioeconômica (renda, trabalho) e de infraestrutura (acesso a computador, distância do campus).

Modelo e Metodologia
A técnica utilizada foi o Random Forest Classifier integrado em um Pipeline do scikit-learn. Esta abordagem foi adotada por sua eficiência em lidar com dados heterogêneos e pela facilidade de deploy, mantendo o pré-processamento e a classificação em um único arquivo .joblib.

Avaliação
O modelo alcançou uma acurácia aproximada de 98% no conjunto de teste, apresentando precisão e recall equilibrados para ambas as classes de previsão.

Instalação e Execução
Dependências: Execute pip install -r requirements.txt.

Treinamento: Execute python scripts/treinar_modelo.py para gerar o arquivo do modelo.

Servidor: Inicie a aplicação com python app.py.

Uso
Acesse http://localhost:5000 via navegador, insira os dados solicitados no formulário e submeta para visualizar o veredito gerado pelo modelo.