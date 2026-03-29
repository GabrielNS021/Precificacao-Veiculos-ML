import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Dataset bruto
df = pd.read_csv('dataset_corolla_sp_bruto.csv')
print(f"📊 Dataset Original carregado com: {df.shape[0]} anúncios e {df.shape[1]} colunas.\n")

# 2. Limpeza dos dados
df_limpo = df.copy()

# Limpar Preço
df_limpo['Preco_Limpo'] = df_limpo['Preco'].str.replace('R\\$', '', regex=True)
df_limpo['Preco_Limpo'] = df_limpo['Preco_Limpo'].str.replace(r'\s+', '', regex=True)
df_limpo['Preco_Limpo'] = df_limpo['Preco_Limpo'].str.replace('.', '', regex=False)
df_limpo['Preco_Limpo'] = pd.to_numeric(df_limpo['Preco_Limpo'], errors='coerce')

# Limpar quilometragem
df_limpo['KM_Limpo'] = df_limpo['Quilometragem'].str.replace(r'[Kk][Mm]', '', regex=True)
df_limpo['KM_Limpo'] = df_limpo['KM_Limpo'].str.replace(r'\s+', '', regex=True)
df_limpo['KM_Limpo'] = df_limpo['KM_Limpo'].str.replace('.', '', regex=False)
df_limpo['KM_Limpo'] = pd.to_numeric(df_limpo['KM_Limpo'], errors='coerce')

# Extrair o Ano do Modelo
df_limpo['Ano_Modelo'] = df_limpo['Ano'].astype(str).str.split('/').str[-1]
df_limpo['Ano_Modelo'] = pd.to_numeric(df_limpo['Ano_Modelo'], errors='coerce')

# Remover valores nulos ou inválidos
df_limpo = df_limpo.dropna(subset=['Preco_Limpo', 'KM_Limpo', 'Ano_Modelo'])

# Filtragem de Outliers
df_limpo = df_limpo[(df_limpo['Preco_Limpo'] > 20000) & (df_limpo['Preco_Limpo'] < 300000)]

print(f"✅ Limpeza Concluída! Ficaram {df_limpo.shape[0]} anúncios válidos para treinar a IA.\n")

# 3. Analise exploratoria
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Gráfico 1
sns.scatterplot(data=df_limpo, x='KM_Limpo', y='Preco_Limpo', alpha=0.6, color='#2c3e50', ax=axes[0])
axes[0].set_title('Desvalorização: Preço vs. Quilometragem', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Quilometragem Rodada (KM)', fontsize=12)
axes[0].set_ylabel('Preço de Anúncio (R$)', fontsize=12)
axes[0].ticklabel_format(style='plain', axis='both')

# Gráfico 2
sns.boxplot(data=df_limpo, x='Ano_Modelo', y='Preco_Limpo', palette='viridis', hue='Ano_Modelo', legend=False, ax=axes[1])
axes[1].set_title('Distribuição de Preço por Ano do Modelo', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Ano do Modelo', fontsize=12)
axes[1].set_ylabel('Preço (R$)', fontsize=12)
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

# 4. Salvar dataset limpo
df_limpo.to_csv('dataset_corolla_limpo_ML.csv', index=False, encoding='utf-8')
print("📁 Ficheiro 'dataset_corolla_limpo_ML.csv' guardado com sucesso!")