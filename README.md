# Sistema de Análise de Risco de Crédito com Z3 e LLM

## Sobre o projeto

Este projeto desenvolve um sistema de análise de risco de crédito que combina **Árvore de Decisão, lógica formal com Z3 e um Modelo de Linguagem de Grande Escala (LLM)**.

A partir de dados de uma solicitação de empréstimo, uma árvore de decisão é treinada para identificar padrões associados ao risco de inadimplência. Suas regras são posteriormente convertidas em restrições lógicas, permitindo que o solver Z3 realize verificações e análises formais.

Uma LLM local é utilizada como interface de interação, interpretando solicitações em linguagem natural e acionando as funcionalidades do sistema. A decisão final é sempre baseada nas verificações realizadas pelo Z3.

## Funcionalidades

- **Classificação de risco:** identifica se uma solicitação apresenta baixo ou alto risco de inadimplência.
- **Análise de informações incompletas:** verifica quais classificações são possíveis com os dados fornecidos.
- **Geração de contrafactuais:** identifica alterações nos dados que podem levar a uma classificação de baixo risco.
- **Otimização:** calcula o maior valor de empréstimo possível, mantendo as demais informações fornecidas.

## Tecnologias utilizadas

- Python
- Scikit-learn
- Z3 Solver
- Ollama
- LLM local
- Pandas
- Jupyter Notebook

## Estrutura do projeto

```text
├── data/           # Datasets
├── notebooks/      # Análises e experimentos
├── models/         # Modelos treinados
├── results/        # Regras e resultados
├── src/
│   ├── classification/
│   ├── logic/
│   └── llm/
└── docs/           # Documentação
```

## Dataset

O projeto utiliza o **Credit Risk Dataset**, disponibilizado no Kaggle, contendo informações pessoais e financeiras de solicitantes de empréstimos, utilizadas para estudar padrões associados à inadimplência.

## Objetivo acadêmico

O projeto foi desenvolvido no contexto da disciplina de Lógica para Computação, com o objetivo de aplicar conceitos de lógica formal e satisfatibilidade de restrições (SMT) a um problema de classificação, integrando técnicas de aprendizado de máquina e modelos de linguagem.
