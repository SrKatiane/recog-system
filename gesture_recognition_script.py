import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import pickle
import pandas as pd
import os

# Configurações do Modelo
model_path = 'gesture_recognizer.task'
ml_model_path = 'gesture_model.pkl'

def main():
    # 1. Carregar o modelo personalizado treinado (.pkl)
    custom_model = None
    if os.path.exists(ml_model_path):
        print(f"Carregando modelo customizado: {ml_model_path}")
        with open(ml_model_path, 'rb') as f:
            custom_model = pickle.load(f)
    else:
        print(f"Aviso: Modelo {ml_model_path} não encontrado. Usando apenas o recognizer padrão.")

    # 2. Configurar as opções do Gesture Recognizer
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.GestureRecognizerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Colunas para o modelo customizado (ordem deve ser a mesma do treino)
    columns = []
    for i in range(21):
        columns.extend([f'x{i}', f'y{i}', f'z{i}'])
    
    # Criar o reconhecedor de gestos
    with vision.GestureRecognizer.create_from_options(options) as recognizer:
        
        # 3. Iniciar captura da Webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Erro: Não foi possível acessar a webcam.")
            return

        print("Webcam iniciada com sucesso! Pressione 'q' para sair.")
        
        prev_time = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignorando frame vazio da câmera.")
                continue

            # Inverter a imagem horizontalmente e converter para RGB
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Criar um objeto MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Timestamp em milissegundos (obrigatório para o modo VIDEO)
            timestamp_ms = int(time.time() * 1000)

            # 4. Realizar o reconhecimento de gestos
            recognition_result = recognizer.recognize_for_video(mp_image, timestamp_ms)

            # 5. Desenhar e Processar resultados
            # Desenhar Landmarks e Conexões
            if recognition_result.hand_landmarks:
                for i, hand_landmarks in enumerate(recognition_result.hand_landmarks):
                    # Desenhar as landmarks na tela
                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style())

                    # --- PREDICÃO COM MODELO CUSTOMIZADO (.pkl) ---
                    if custom_model:
                        # Extrair coordenadas 
                        features = []
                        for lm in hand_landmarks:
                            features.extend([lm.x, lm.y, lm.z])
                        
                        # Criar DataFrame para predição
                        df_features = pd.DataFrame([features], columns=columns)
                        
                        # Pegar Predição e Confiança
                        prediction = custom_model.predict(df_features)[0]
                        proba = custom_model.predict_proba(df_features).max()
                        
                        # Exibir apenas se a confiança for razoável (ex: > 60%)
                        if proba > 0.6:
                            text_custom = f"ML Custom: {prediction} ({proba:.2f})"
                            cv2.putText(frame, text_custom, (10, 50 + (i * 80)), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

            # Exibir Gesto Padrão do MediaPipe (Opcional)
            if recognition_result.gestures:
                for i, gesture in enumerate(recognition_result.gestures):
                    gesture_name = gesture[0].category_name
                    if gesture_name != "None":
                        text_mp = f"MediaPipe: {gesture_name}"
                        # Colocar abaixo do nosso modelo customizado
                        cv2.putText(frame, text_mp, (10, 85 + (i * 80)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

            # Cálculo de FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {int(fps)}", (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # 6. Exibir a Janela
            cv2.imshow('Custom Gesture Recognition', frame)

            # Sair com 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Programa encerrado.")

if __name__ == "__main__":
    main()
