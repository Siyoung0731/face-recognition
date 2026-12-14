from pathlib import Path

import cv2
import numpy as np

# =====================================
# 1. 경로 설정
# =====================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

FACE_DATA_PATH = DATASET_DIR / "my_face.npy"

DATASET_DIR.mkdir(exist_ok=True)

# =====================================
# 2. 모델 파일 확인
# =====================================

if not YUNET_PATH.exists() or not SFACE_PATH.exists():
    raise FileNotFoundError("AI 모델 파일을 확인해 주세요.")

# =====================================
# 3. AI 모델 객체 생성
# =====================================

detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 240), 0.8, 0.3, 5000)

recognizer = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")

# =====================================
# 4. 등록된 얼굴 데이터 불러오기
# =====================================

registered_feature = None

if FACE_DATA_PATH.exists():
    registered_feature = np.load(FACE_DATA_PATH)
    print("등록된 얼굴 데이터를 불러왔습니다.")

# =====================================
# 5. 웹캠 연결
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없습니다.")

print("웹캠 실행 성공")
print("R: 얼굴 등록 | ESC: 종료")

# =====================================
# 6. 실시간 얼굴 인식
# =====================================

while True:
    ret, frame = cap.read()

    if not ret:
        print("프레임을 가져오지 못했습니다.")
        break

    height, width = frame.shape[:2]

    # 현재 프레임 크기에 맞게 탐지 모델 설정
    detector.setInputSize((width, height))

    # 얼굴 탐지
    _, faces = detector.detect(frame)

    status = "NOT REGISTERED"
    face_count = 0

    if faces is not None:
        face_count = len(faces)

        for face in faces:
            # 얼굴 좌표
            x, y, w, h = map(int, face[:4])

            # 얼굴 영역
            aligned_face = recognizer.alignCrop(frame, face)

            # 얼굴 특징 벡터 추출
            feature = recognizer.feature(aligned_face)

            confidence = 0.0

            if registered_feature is not None:
                # 등록된 얼굴과 현재 얼굴 비교
                confidence = recognizer.match(
                    registered_feature, feature, cv2.FaceRecognizerSF_FR_COSINE
                )

                if confidence >= 0.363:
                    status = "USER RECOGNIZED"
                    color = (0, 255, 0)
                else:
                    status = "UNKNOWN"
                    color = (0, 0, 255)

            else:
                status = "PRESS R TO REGISTER"
                color = (0, 255, 255)

            # 얼굴 영역 표시
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # 유사도 표시
            cv2.putText(
                frame,
                f"Similarity: {confidence:.3f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

    # =================================
    # 7. 화면 정보 출력
    # =================================

    cv2.putText(
        frame,
        f"Status: {status}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        frame,
        f"Face Count: {face_count}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        "R: Register | ESC: Exit",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    cv2.imshow("My Face Recognition", frame)

    # =================================
    # 8. 키보드 입력 처리
    # =================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r") or key == ord("R"):
        if faces is not None and len(faces) == 1:
            face = faces[0]

            aligned_face = recognizer.alignCrop(frame, face)
            registered_feature = recognizer.feature(aligned_face)

            np.save(FACE_DATA_PATH, registered_feature)

            print("얼굴 등록 완료!")

        else:
            print("얼굴이 정확히 한 명만 화면에 있어야 합니다.")

    elif key == 27:
        break

# =====================================
# 9. 자원 해제
# =====================================

cap.release()
cv2.destroyAllWindows()

print("프로그램 종료")
