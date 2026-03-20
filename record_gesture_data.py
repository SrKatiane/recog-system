import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import csv
import os

# Configurações do Modelo e CSV
model_path = 'gesture_recognizer.task'
csv_file = 'gesture_data.csv'

# Criar cabeçalho se o arquivo não existir
def initialize_csv():
    if not os.path.exists(csv_file):
        header = ['label']
        for i in range(21):
            header.extend([f'x{i}', f'y{i}', f'z{i}'])
        
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)

def main():
    initialize_csv()
    
    # Perguntar qual o gesto a ser gravado (Label)
    gesture_label = input("Digite o nome do gesto que será gravado (ex: Like, Joinha, Stop): ").strip()
    if not gesture_label:
        print("Erro: Label não pode ser vazia.")
        return

    # 1. Configurar as opções do Gesture Recognizer
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.GestureRecognizerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1, # Para dataset, gravamos uma mão por vez
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    with vision.GestureRecognizer.create_from_options(options) as recognizer:
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Erro: Não foi possível acessar a webcam.")
            return

        print(f"\nGravação iniciada para o gesto: '{gesture_label}'")
        print("Comandos:")
        print("  - Pressione 'S' ou 'ESPACO' para SALVAR um exemplo atual MANUALMENTE")
        print("  - Pressione 'R' para LIGAR/DESLIGAR gravação CONTINUA")
        print("  - Pressione 'Q' para SAIR")
        
        samples_count = 0
        recording_active = False

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)

            # 3. Realizar o reconhecimento
            recognition_result = recognizer.recognize_for_video(mp_image, timestamp_ms)

            current_landmarks = None
            
            # 4. Desenhar e extrair landmarks
            if recognition_result.hand_landmarks:
                # Pegamos a primeira mão detectada
                current_landmarks = recognition_result.hand_landmarks[0]
                
                # Desenhar para o usuário ver
                vision.drawing_utils.draw_landmarks(
                    frame,
                    current_landmarks,
                    vision.HandLandmarksConnections.HAND_CONNECTIONS,
                    vision.drawing_styles.get_default_hand_landmarks_style(),
                    vision.drawing_styles.get_default_hand_connections_style())

            # Informações na tela
            cv2.putText(frame, f"Gesto Target: {gesture_label}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Amostras Salvas: {samples_count}", (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Status da Gravação Contínua
            status_text = "GRAVACAO CONTINUA: LIGADA" if recording_active else "GRAVACAO CONTINUA: DESLIGADA (Pressione R)"
            status_color = (0, 0, 255) if recording_active else (255, 255, 255) # Vermelho se gravando
            cv2.putText(frame, status_text, (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            if current_landmarks:
                cv2.putText(frame, "MAO DETECTADA!", (10, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # SE A GRAVAÇÃO CONTÍNUA ESTIVER ATIVA, SALVAR AUTOMATICAMENTE
                if recording_active:
                    # Criar a linha para o CSV
                    row = [gesture_label]
                    for lm in current_landmarks:
                        row.extend([lm.x, lm.y, lm.z])
                    
                    with open(csv_file, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(row)
                    
                    samples_count += 1
            else:
                cv2.putText(frame, "MAO NAO DETECTADA", (10, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow('Gravador de Dataset de Gestos', frame)

            # Captura de teclas
            key = cv2.waitKey(1) & 0xFF
            
            # Pressione 'r' para alternar gravação contínua
            if key == ord('r'):
                recording_active = not recording_active
                print(f"Gravação contínua: {'LIGADA' if recording_active else 'DESLIGADA'}")

            # Pressione 's' ou 'espaco' para salvar manualmente
            elif (key == ord('s') or key == ord(' ')) and current_landmarks:
                row = [gesture_label]
                for lm in current_landmarks:
                    row.extend([lm.x, lm.y, lm.z])
                
                with open(csv_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(row)
                
                samples_count += 1
                print(f"[{samples_count}] Amostra salva manualmente: {gesture_label}")
                
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print(f"\nProcesso finalizado. {samples_count} amostras no total salvas em '{csv_file}'.")

if __name__ == "__main__":
    main()
