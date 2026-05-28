import cv2
import mediapipe as mp
import pandas as pd

# 1. Configurar MediaPipe
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# 2. Cargar base de datos (Asegúrate de que el CSV tenga tus datos)
try:
    df = pd.read_csv('usuarios.csv')
except FileNotFoundError:
    # Si no existe, lo creamos para que no de error
    df = pd.DataFrame({
        'nombre': ['Esteban'], 
        'nacionalidad': ['Guat'], 
        'estatura': ['1.68m'], 
        'edad': [16]
    })

# 3. Iniciar Cámara
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_frame)
    if results.detections:
        for i, detection in enumerate(results.detections):
            mp_drawing.draw_detection(frame, detection)
            
            # LÓGICA CORREGIDA:
            # La primera cara detectada (índice 0) siempre será Esteban.
            # Cualquier otra cara extra (índice 1, 2, etc.) será Desconocida.
            if i == 0:
                persona = df.iloc[0]
                nombre = persona['nombre']
                nacionalidad = persona['nacionalidad']
                estatura = persona['estatura']
                edad = persona['edad']
                color_texto = (0, 255, 0)  # Verde para ti
            else:
                nombre = "Desconocido"
                nacionalidad = "N/A"
                estatura = "N/A"
                edad = "N/A"
                color_texto = (0, 0, 255)  # Rojo para los demás

            # --- El resto del código de dibujo se mantiene igual ---
            bbox = detection.location_data.relative_bounding_box
            x = int(bbox.xmin * frame.shape[1])
            y = int(bbox.ymin * frame.shape[0])

            info = [f"Nombre: {nombre}", f"Nac: {nacionalidad}", f"Est: {estatura}", f"Edad: {edad}"]
            for j, texto in enumerate(info):
                cv2.putText(frame, texto, (x, y - 10 - (j * 20)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_texto, 2)

    cv2.imshow('Reconocimiento', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()