import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, cohen_kappa_score

def load_data(path: str):
    """Carrega e prepara o DataFrame selecionando colunas automaticamente."""
    df = pd.read_parquet(path)

    label_col = 'pseudosamples_rho2'
    feature_cols = [c for c in df.columns if c.endswith('_VV') or c.endswith('_VH')]

    df = df[feature_cols + [label_col]].copy()
    df = df.rename(columns={label_col: 'label'})
    # remove registros rotulados como 0 e faz mapeamento -1 -> 1, 1 -> 0
    df_1 = df[df['label'] != 0]
    df_1['label'] = df_1['label'].map({-1: 1, 1: 0})
    return df_1, df

def split_data(df: pd.DataFrame, test_size: float = 0.9, random_state: int = 42):
    """Divide df em treino e teste estratificados."""
    X = df.drop('label', axis=1)
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, X, y

def train_classifier(X_train, y_train):
    """Treina um classificador de Máxima Verossimilhança (Gaussian Naive Bayes)."""
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Avalia o modelo treinado."""
    y_pred = model.predict(X_test)
    print("Acurácia:", accuracy_score(y_test, y_pred))
    print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred))
    print("Kappa:", cohen_kappa_score(y_test, y_pred))
    print("Relatório de classificação:\n", classification_report(y_test, y_pred))
    

def predict_full_dataset(model, X) -> pd.DataFrame:
    """
    Usa o modelo para fazer predições em toda a base (X) e adiciona ao DataFrame original.
    Retorna o DataFrame com a coluna 'predicted_label'.
    """
    predictions = model.predict(X)
    df_with_predictions = X.copy()
    df_with_predictions['predicted_label'] = predictions
    return df_with_predictions

def main():
    path = 'df_pa.parquet'  # 🔁 Substitua pelo caminho real do seu arquivo

    print("📥 Carregando dados...")
    df, X = load_data(path)

    print("🔀 Dividindo dados em treino e teste...")
    X_train, X_test, y_train, y_test, _, _ = split_data(df)
    _, _, _, _, X, y = split_data(X)

    print("🧠 Treinando modelo de Máxima Verossimilhança...")
    model = train_classifier(X_train, y_train)

    print("📊 Avaliando modelo...")
    evaluate_model(model, X_test, y_test)

    print("🔎 Realizando predições em toda a base...")
    df_with_predictions = predict_full_dataset(model=model, X=X)
    df_with_predictions = df_with_predictions['predicted_label'].to_frame()
    df_with_predictions.to_parquet("dados_com_predicoes_pa.parquet")
    print("✅ Predições adicionadas ao DataFrame e salvas em 'dados_com_predicoes.parquet'.")
    
if __name__ == '__main__':
    main()
