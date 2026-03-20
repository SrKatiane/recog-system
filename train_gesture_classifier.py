import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

def train_model(csv_path='gesture_data.csv', model_name='gesture_model.pkl'):
    # Verificar se o arquivo existe
    if not os.path.exists(csv_path):
        print(f"Erro: O arquivo {csv_path} não foi encontrado.")
        return

    # 1. Carregar os dados
    print(f"Carregando dados de {csv_path}...")
    df = pd.read_csv(csv_path)

    if df.empty:
        print("Erro: O arquivo CSV está vazio.")
        return

    # 2. Separar features (X) e labels (y)
    X = df.drop('label', axis=1)
    y = df['label']

    print(f"Total de amostras: {len(df)}")
    print(f"Classes encontradas: {y.unique()}")

    # 3. Dividir em conjunto de treino e teste
    # Usamos um test_size pequeno se houver poucos dados, ou apenas treinamos com tudo se for muito pouco
    if len(df) < 10:
        print("Aviso: Poucos dados para divisão de treino/teste. Usando todos para treino.")
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Criar e treinar o modelo (Random Forest)
    print("Treinando o modelo RandomForest...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # 5. Avaliar o modelo
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Resultado do Treinamento ---")
    print(f"Acurácia: {accuracy * 100:.2f}%")
    print("\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred))

    # 6. Salvar o modelo treinado
    print(f"Salvando o modelo em {model_name}...")
    with open(model_name, 'wb') as f:
        pickle.dump(clf, f)
    
    print("Treinamento concluído com sucesso!")

if __name__ == "__main__":
    train_model()
